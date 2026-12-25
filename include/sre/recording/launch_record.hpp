#pragma once

#include "sre/legendre/dense_product_tables.hpp"
#include "sre/mapping/team_workspace.hpp"

namespace sre
{
    enum class LaunchKind : int
    {
        Items,
        Parts,
        Threads,
        Control,
        Fused,
        Problems,
        Transform,
        Condition,
        Loop,
        Branch,
        Fork,
        End,
        Join,
    };

    struct RecordedPhase
    {
        int type;
        long offset;
    };

    struct RecordedItems
    {
        RecordedPhase phase;
        long count;
        int width, wider_width;
        unsigned long bytes, wider_bytes;
    };

    struct RecordedParts
    {
        RecordedPhase phase;
        long count;
        int parts;
    };

    struct RecordedThreads
    {
        RecordedPhase phase;
        long count;
    };

    inline constexpr int kMaxVotes = 4;

    struct RecordedControl
    {
        RecordedPhase phase;
        int votes;
        int conditions[kMaxVotes];
    };

    struct RecordedFused
    {
        RecordedPhase phase;
        int lanes;
        FusedRequirements requirements;
    };

    struct RecordedTransform
    {
        Product product;
        bool single_precision;
        const void *in;
        void *out;
        int fields;
    };

    struct RecordedCondition
    {
        const int *flags;
        int keep;
    };

    struct LaunchEntry
    {
        LaunchKind kind;
        union
        {
            RecordedItems items;
            RecordedParts parts;
            RecordedThreads threads;
            RecordedControl control;
            RecordedFused fused;
            RecordedTransform transform;
            RecordedCondition condition;
            int scope_condition;
            int fork;
        };
    };

    // Unrolling 64 Arnoldi steps over the scans of a four-million-stage horizon takes about 6,000 entries.
    inline constexpr int kMaxEntries = 1 << 14;
    inline constexpr int kMaxTypes = 256;
    inline constexpr int kTypeNameBytes = 512;
    inline constexpr long kPhaseBytes = 1L << 23;
    inline constexpr long kPhaseAlignment = 16;

    // Because state and control dimensions are compile-time constants only inside NVRTC device code, LaunchRecord
    // exports the full sequence of kernel signatures, launch counts, and phase payloads to the host.
    struct LaunchRecord
    {
        int entry_count, type_count;
        long phase_bytes;
        bool overflowed;
        LaunchEntry entries[kMaxEntries];
        const char *type_addresses[kMaxTypes];
        char type_names[kMaxTypes][kTypeNameBytes];
        alignas(kPhaseAlignment) char phases[kPhaseBytes];
    };
} // namespace sre
