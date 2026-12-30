#pragma once

#include "sre/legendre/dense_product_tables.hpp"
#include "sre/mapping/control_kernels.cuh"
#include "sre/mapping/team_workspace.hpp"
#include "sre/recording/launch_record.hpp"
#include "sre/team/team_kernels.cuh"

#include <type_traits>

namespace sre
{
    // Without device RTTI, __PRETTY_FUNCTION__ recovers the concrete template argument F for NVRTC instantiation.
    template <class F>
    __device__ const char *typeSignature()
    {
        return __PRETTY_FUNCTION__;
    }

    // LaunchRecorder implements IsMapping on a single device thread, logging every phase and control scope into
    // LaunchRecord without launching work.
    class LaunchRecorder
    {
    public:
        struct Condition
        {
            int index;
        };
        struct Fork
        {
            int index;
        };

        __device__ LaunchRecorder(LaunchRecord *record, const DenseProductTables &tables)
            : record_(record), tables_(tables)
        {
            record->entry_count = record->type_count = 0;
            record->phase_bytes = 0;
            record->overflowed = false;
        }

        template <int W, class F>
        __device__ void items(long count, const F &f)
        {
            unsigned long wider_bytes = 0;
            if constexpr (WiderTeam<W> > 0) wider_bytes = teamBytes<WiderTeam<W>, F>();
            append(LaunchKind::Items).items = {store(f), count, W, WiderTeam<W>, teamBytes<W, F>(), wider_bytes};
        }
        template <int W, class F>
        __device__ void spreadItems(long count, const F &f)
        {
            items<W>(count, f);
        }
        template <int W, class F>
        __device__ void lightItems(long count, const F &f)
        {
            items<W>(count, f);
        }
        template <class F>
        __device__ void partItems(long count, int parts, const F &f)
        {
            append(LaunchKind::Parts).parts = {store(f), count, parts};
        }
        template <class F>
        __device__ void threads(long count, const F &f)
        {
            append(LaunchKind::Threads).threads = {store(f), count};
        }

        template <class F, class... Conditions>
        __device__ void control(const F &f, const Conditions &...conditions)
        {
            static_assert(sizeof...(Conditions) <= kMaxVotes);
            append(LaunchKind::Control).control = {store(f), int(sizeof...(Conditions)), {conditions.index...}};
        }
        template <class... Conditions>
        __device__ void vote(const Conditions &...conditions)
        {
            control(NoControl{}, conditions...);
        }

        __device__ Condition condition(const int *flags, int keep = 1)
        {
            append(LaunchKind::Condition).condition = {flags, keep};
            return {conditions_++};
        }
        template <class Body>
        __device__ void loop(const Condition &c, Body &&body)
        {
            append(LaunchKind::Loop).scope_condition = c.index;
            body();
            append(LaunchKind::End);
        }
        template <class Body>
        __device__ void branch(const Condition &c, Body &&body)
        {
            append(LaunchKind::Branch).scope_condition = c.index;
            body();
            append(LaunchKind::End);
        }
        template <class Body>
        __device__ void repeat(int count, const Condition &c, Body &&body)
        {
            for (int j = 0; j < count; ++j) branch(c, [&] { body(j); });
        }

        template <class Body>
        __device__ Fork fork(Body &&body)
        {
            append(LaunchKind::Fork);
            body();
            append(LaunchKind::End);
            return {forks_++};
        }
        __device__ void join(Fork fork) { append(LaunchKind::Join).fork = fork.index; }

        template <class Field>
        __device__ void transform(Product product, const Field *in, Field *out, int fields)
        {
            append(LaunchKind::Transform).transform = {product, std::is_same_v<Field, float>, in, out, fields};
        }

        template <class Program>
        __device__ void fuse(const Program &program)
        {
            append(LaunchKind::Fused).fused = {store(program), TeamLanesOf<Program>,
                                               fusedRequirements(program, tables_)};
        }
        template <class Program>
        __device__ void problems(const Program &program)
        {
            RecordedFused whole{};
            if constexpr (TeamLanesOf<Program> > 0)
                whole = {store(program), TeamLanesOf<Program>, fusedRequirements(program, tables_)};
            append(LaunchKind::Problems).fused = whole;
            program(*this);
            append(LaunchKind::End);
        }

    private:
        __device__ LaunchEntry &append(LaunchKind kind)
        {
            if (record_->entry_count == kMaxEntries)
            {
                record_->overflowed = true;
                --record_->entry_count;
            }
            LaunchEntry &entry = record_->entries[record_->entry_count++];
            entry.kind = kind;
            return entry;
        }

        template <class F>
        __device__ RecordedPhase store(const F &f)
        {
            const long offset = record_->phase_bytes,
                       end = offset + (long(sizeof(F)) + kPhaseAlignment - 1) / kPhaseAlignment * kPhaseAlignment;
            if (end > kPhaseBytes) record_->overflowed = true;
            else
            {
                *reinterpret_cast<F *>(record_->phases + offset) = f;
                record_->phase_bytes = end;
            }
            return {typeIndex(typeSignature<F>()), offset};
        }

        __device__ int typeIndex(const char *signature)
        {
            for (int t = 0; t < record_->type_count; ++t)
                if (record_->type_addresses[t] == signature) return t;
            if (record_->type_count == kMaxTypes)
            {
                record_->overflowed = true;
                return 0;
            }
            const int type = record_->type_count++;
            record_->type_addresses[type] = signature;
            int c = 0;
            for (; signature[c] != '\0' && c < kTypeNameBytes - 1; ++c) record_->type_names[type][c] = signature[c];
            if (signature[c] != '\0') record_->overflowed = true;
            record_->type_names[type][c] = '\0';
            return type;
        }

        LaunchRecord *record_;
        DenseProductTables tables_;
        int conditions_ = 0, forks_ = 0;
    };
} // namespace sre
