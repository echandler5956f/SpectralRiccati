#pragma once

#include <algorithm>
#include <thread>
#include <vector>

namespace sre::legendre
{
    inline constexpr int SetupGrain = 64;
    inline constexpr int MaxSetupThreads = 8;

    template <class Body>
    void parallelFor(int count, Body body)
    {
        const int available = static_cast<int>(std::thread::hardware_concurrency());
        const int threads = std::clamp(std::min(count / SetupGrain, available), 1, MaxSetupThreads);
        std::vector<std::thread> pool;
        for (int first = 1; first < threads; ++first)
            pool.emplace_back(
                [=]
                {
                    for (int i = first; i < count; i += threads) body(i);
                });
        for (int i = 0; i < count; i += threads) body(i);
        for (std::thread &thread : pool) thread.join();
    }
} // namespace sre::legendre
