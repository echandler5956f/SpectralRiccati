#pragma once

#include "sre/cpu/runtime/floating_point_scopes.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace sre::cpu
{
    // ThreadTeam distributes loop iterations across persistent workers and the calling thread. Deterministic static
    // partitions keep each view's working set warm in its owner's private cache, with lock-free ring stealing once a
    // worker drains its own block. Because SQP phases fire microseconds apart, workers spin while a Session is active
    // and linger briefly before sleeping.
    class ThreadTeam
    {
    public:
        static constexpr long kMaxItems = (1L << 24) - 1;
        // Lingering 2 ms across calls keeps worker threads spinning through consecutive ticks of a 1 kHz MPC loop.
        static constexpr std::chrono::milliseconds kLinger{2};

        explicit ThreadTeam(int threads) : blocks_(threads < 1 ? 0 : threads)
        {
            if (threads < 1) throw std::invalid_argument("a thread team needs at least the calling thread");
            for (int worker = 1; worker < threads; ++worker) threads_.emplace_back([this, worker] { work(worker); });
        }
        ThreadTeam(const ThreadTeam &) = delete;
        ThreadTeam &operator=(const ThreadTeam &) = delete;
        ~ThreadTeam()
        {
            stopping_.store(true, std::memory_order_relaxed);
            wake();
            for (std::thread &thread : threads_) thread.join();
        }

        int size() const { return int(blocks_.size()); }

        class Session
        {
        public:
            explicit Session(ThreadTeam &team) : team_(team) { team_.wake(); }
            Session(const Session &) = delete;
            Session &operator=(const Session &) = delete;
            ~Session() { team_.sessions_.fetch_sub(1, std::memory_order_release); }

        private:
            ThreadTeam &team_;
        };

        template <class Body>
        void run(long count, Body &&body)
        {
            if (threads_.empty() || count < 2 || serves_)
            {
                for (long item = 0; item < count; ++item) body(0, int(item));
                return;
            }
            if (count > kMaxItems) throw std::length_error("a thread team shares at most 2^24 - 1 items");
            using Callable = std::remove_reference_t<Body>;
            body_ = const_cast<std::remove_const_t<Callable> *>(std::addressof(body));
            call_ = [](void *callable, int worker, int item) { (*static_cast<Callable *>(callable))(worker, item); };
            finished_.store(0, std::memory_order_relaxed);
            ++loop_;
            const long threads = size();
            for (long block = threads - 1; block >= 0; --block)
                blocks_[block].tickets.store(
                    Ticket::issue(loop_, count * block / threads, count * (block + 1) / threads),
                    std::memory_order_release);
            while (takeItem(0))
            {
            }
            while (finished_.load(std::memory_order_acquire) < count) _mm_pause();
        }

        // A side task runs asynchronously on the first idle worker, or on the calling thread in finishSideTask if all
        // workers stayed busy.
        void startSideTask(std::function<void()> task)
        {
            side_task_ = std::move(task);
            side_task_done_.store(false, std::memory_order_relaxed);
            side_task_waiting_.store(true, std::memory_order_release);
        }
        void finishSideTask()
        {
            while (!side_task_done_.load(std::memory_order_acquire))
                if (!takeSideTask()) _mm_pause();
        }

    private:
        // Each 64-bit ticket packs the loop generation, block end, and next item so any successful CAS belongs to the
        // active dispatch and reads a valid body_ pointer.
        struct Ticket
        {
            static constexpr int kItemBits = 24;
            static constexpr std::uint64_t kItems = (std::uint64_t(1) << kItemBits) - 1;
            std::uint64_t word;

            static std::uint64_t issue(std::uint64_t loop, long begin, long end)
            {
                return loop << 2 * kItemBits | std::uint64_t(end) << kItemBits | std::uint64_t(begin);
            }
            int next() const { return int(word & kItems); }
            int end() const { return int(word >> kItemBits & kItems); }
        };

        struct alignas(64) Block
        {
            std::atomic<std::uint64_t> tickets{0};
        };

        bool takeItem(int worker)
        {
            for (int k = 0; k < size(); ++k)
            {
                std::atomic<std::uint64_t> &tickets = blocks_[(worker + k) % size()].tickets;
                Ticket ticket{tickets.load(std::memory_order_acquire)};
                while (ticket.next() < ticket.end())
                {
                    if (!tickets.compare_exchange_weak(ticket.word, ticket.word + 1, std::memory_order_acquire))
                        continue;
                    call_(body_, worker, ticket.next());
                    finished_.fetch_add(1, std::memory_order_release);
                    return true;
                }
            }
            return false;
        }

        bool takeSideTask()
        {
            if (!side_task_waiting_.load(std::memory_order_relaxed) ||
                !side_task_waiting_.exchange(false, std::memory_order_acquire))
                return false;
            side_task_();
            side_task_done_.store(true, std::memory_order_release);
            return true;
        }

        void wake()
        {
            sessions_.fetch_add(1, std::memory_order_release);
            sessions_.notify_all();
        }

        void work(int worker)
        {
            constexpr int kPollsPerCheck = 1024;
            const FlushSubnormals flush;
            serves_ = true;
            auto active = std::chrono::steady_clock::now();
            for (unsigned polls = 0;;)
            {
                if (takeItem(worker) || takeSideTask()) continue;
                _mm_pause();
                if (++polls % kPollsPerCheck != 0) continue;
                if (stopping_.load(std::memory_order_relaxed)) return;
                const auto now = std::chrono::steady_clock::now();
                if (sessions_.load(std::memory_order_acquire) > 0) active = now;
                else if (now - active > kLinger)
                {
                    sessions_.wait(0, std::memory_order_acquire);
                    active = std::chrono::steady_clock::now();
                }
            }
        }

        std::vector<Block> blocks_;
        std::vector<std::thread> threads_;
        void *body_ = nullptr;
        void (*call_)(void *, int, int) = nullptr;
        std::uint64_t loop_ = 0;
        alignas(64) std::atomic<long> finished_{0};
        alignas(64) std::atomic<int> sessions_{0};
        std::atomic<bool> stopping_{false};
        std::function<void()> side_task_;
        std::atomic<bool> side_task_waiting_{false}, side_task_done_{true};
        // Workers set serves_ so nested team.run calls inside a side task execute inline instead of re-entering the
        // pool.
        static inline thread_local bool serves_ = false;
    };
} // namespace sre::cpu
