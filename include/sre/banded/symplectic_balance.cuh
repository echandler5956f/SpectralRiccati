#pragma once

#include "sre/team/team_norms.cuh"

#include <type_traits>

namespace sre
{
    inline constexpr int kBalanceSweeps = 8, kBalanceSteps = 3;
    inline constexpr float kSmallestSum = 1e-30f, kLargestRatio = 400.0f;

    template <int N, int W>
    struct BalanceWork
    {
        // Store the diagonal symplectic frame T = diag(f, 1 / f) alongside the squared conjugate weights
        // (1 / f^2, f^2).
        TeamMatrix<float, 2 * N, 1, W> frame, conjugate, sums;
        TeamMatrix<float, N, 1, W> state_cross, costate_cross, ratio;

        SRE_HD explicit BalanceWork(TeamArena<W> &arena)
            : frame(arena), conjugate(arena), sums(arena), state_cross(arena), costate_cross(arena), ratio(arena)
        {
        }
    };

    // Diagonal symplectic balancing minimizes ||T^{-1} B T||_F for Hamiltonian B. Because T^{-1} B T remains
    // Hamiltonian, each row's squared norm equals the conjugate component's column norm, reducing all row and column
    // sums to a single matrix-vector product.
    template <class Matrix, int N, int W>
    SRE_DEVICE void symplecticBalance(const Team<W> &team, Matrix b, Matrix squares, BalanceWork<N, W> &work)
    {
        const TeamTile<float, 2 * N, 1, W> conjugate = work.conjugate.tile(), sums = work.sums.tile();
        const TeamTile<float, N, 1, W> state_cross = work.state_cross.tile(), costate_cross = work.costate_cross.tile(),
                                       ratio = work.ratio.tile();
        const auto inverse = conjugate.template rows<N>(0), square = conjugate.template rows<N>(N);
        teamForEntriesInPass(team, [](auto &y, const auto &x) { y = x * x; }, squares, b);
        teamForEntriesInPass(team, [](auto &x) { x = std::remove_reference_t<decltype(x)>{} + 1.0f; }, conjugate);
        team.sync();
        // Diagonal entries of A and -A^T are invariant under T, while diagonal entries of N and Q scale as f^{+/- 4}
        // and are separated from the quadratic off-diagonal sums.
        team.template forEach<N>(
            [&](int i)
            {
                state_cross[i] = squares(N + i, i);
                costate_cross[i] = squares(i, N + i);
                squares(i, i) = squares(N + i, N + i) = squares(N + i, i) = squares(i, N + i) = 0.0f;
            });
        team.sync();
        for (int sweep = 0; sweep < kBalanceSweeps && !(sweep > 0 && teamConverged(team, ratio)); ++sweep)
        {
            teamAssign(team, sums, transpose(squares) * conjugate);
            // Each coordinate minimizes 2 up g + 2 down / g + up2 g^2 + down2 / g^2 at the fixed point
            // g^2 = (down + down2 / g) / (up + up2 g). Damping updates by sqrt(g) preserves monotone descent when all
            // coordinates step together.
            teamForEntries(
                team,
                [&](auto &square, auto &inverse, auto &ratio, const auto &state_sum, const auto &costate_sum,
                    const auto &state_cross, const auto &costate_cross)
                {
                    using Entry = std::remove_reference_t<decltype(square)>;
                    const Entry up = square * state_sum + kSmallestSum, down = inverse * costate_sum + kSmallestSum,
                                up2 = square * square * state_cross, down2 = inverse * inverse * costate_cross;
                    Entry g = Entry{} + 1.0f;
                    for (int step = 0; step < kBalanceSteps; ++step)
                        g = teamRoot(team, g * teamRoot(team, (down + down2 / g) / (up + up2 * g)));
                    g = g > kLargestRatio ? Entry{} + kLargestRatio : g;
                    g = g < 1 / kLargestRatio ? Entry{} + 1 / kLargestRatio : g;
                    ratio = teamRoot(team, g);
                    square *= ratio;
                    inverse = 1.0f / square;
                },
                square, inverse, ratio, sums.template rows<N>(0), sums.template rows<N>(N), state_cross, costate_cross);
        }
        const auto frame = work.frame.tile();
        teamForEntries(
            team, [&](auto &f, auto &inverse, const auto &square) { f = teamRoot(team, square), inverse = 1.0f / f; },
            frame.template rows<N>(0), frame.template rows<N>(N), square);
    }

    template <class Matrix, int N, int W>
    SRE_DEVICE void scaleByFrame(const Team<W> &team, Matrix b, BalanceWork<N, W> &work)
    {
        const TeamTile<float, 2 * N, 1, W> frame = work.frame.tile();
        for (int half = 0; half < 2; ++half)
            teamForEntriesInPass(
                team, [](auto &x, const auto &column, const auto &row) { x = x * column * row; },
                b.template rows<N>(half * N), repeatedRow<N>(frame),
                repeatedColumn<2 * N>(frame.template rows<N>((1 - half) * N)));
        team.sync();
    }
} // namespace sre
