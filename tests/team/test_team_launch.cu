#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        template <int Count>
        struct FillAndCount
        {
            int per_problem;
            float *out;

            template <int W>
            struct Work
            {
                TeamArray<float, Count, W> values;
                SRE_HD explicit Work(TeamArena<W> &arena) : values(arena) {}
            };

            template <int W>
            __device__ void operator()(const Team<W> &team, int b, int i, Work<W> &w) const
            {
                const long item = long(b) * per_problem + i;
                float *values = w.values.data();
                team.template forEach<Count>([&](int e) { values[e] = float(item); });
                team.sync();
                if (team.lane == 0)
                {
                    int filled = 0;
                    for (int e = 0; e < Count; ++e) filled += values[e] == float(item);
                    out[item] = float(filled);
                }
            }
        };

        template <int W, int Count, bool Slots>
        void expectEveryKeptItem()
        {
            using Fill = FillAndCount<Count>;
            constexpr int PerProblem = 7;
            const long items = (kTeamItemsPerSlot + 2) * teamSlots<W, Fill>() + 5,
                       problems = (items + PerProblem - 1) / PerProblem;
            if constexpr (!Team<W>::Block)
            {
                EXPECT_EQ((sharedArenas<W, Fill>(items)), !Slots);
                EXPECT_TRUE((sharedArenas<W, Fill>(1)));
            }
            std::vector<int> keep(problems);
            for (long p = 0; p < problems; ++p) keep[p] = p % 2;
            DeviceBuffer<int> flags(problems);
            flags.upload(keep);
            DeviceBuffer<float> out(items);
            out.upload(std::vector<float>(items, -1.0f));
            DeviceBuffer<char> workspace(teamWorkspace<W, Fill>());
            launchTeams<W>(BatchItems{items, PerProblem, BatchMask{flags.data()}}, Fill{PerProblem, out.data()},
                           workspace.data(), nullptr);
            const std::vector<float> sums = out.download();
            for (long item = 0; item < items; ++item)
                EXPECT_EQ(sums[item], keep[item / PerProblem] ? float(Count) : -1.0f) << "item " << item << " W " << W;
        }

        constexpr int kSmallArena = 1024, kLargeArena = 16384, kSegmentArena = 4096;

        TEST(TeamLaunch, BlockTeamsCoverEveryKeptItem) { expectEveryKeptItem<kBlockTeamLanes, kSmallArena, true>(); }
        TEST(TeamLaunch, ClusterTeamsCoverEveryKeptItem)
        {
            if (!deviceHasClusters()) GTEST_SKIP() << "this GPU has no thread-block clusters";
            expectEveryKeptItem<4 * kBlockTeamLanes, kSmallArena, true>();
        }
        TEST(TeamLaunch, SharedWarpTeamsCoverEveryKeptItem) { expectEveryKeptItem<kWarpLanes, kSmallArena, false>(); }
        TEST(TeamLaunch, SlotWarpTeamsCoverEveryKeptItem) { expectEveryKeptItem<kWarpLanes, kLargeArena, true>(); }
        TEST(TeamLaunch, SlotWarpSegmentsCoverEveryKeptItem) { expectEveryKeptItem<8, kSegmentArena, true>(); }
    } // namespace
} // namespace sre
