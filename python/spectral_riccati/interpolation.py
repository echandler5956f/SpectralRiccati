"""Barycentric Lagrange interpolation on Gauss-Legendre nodes."""

import numpy as np

# Chunking query times bounds temporary cardinal-matrix memory to BLOCK_ENTRIES doubles on million-stage grids.
BLOCK_ENTRIES = 1 << 22


class GaussInterpolation:
    """Evaluate degree-(s - 1) nodal polynomials or degree-s trajectories anchored at c = 0 on [0, 1]."""

    def __init__(self, nodes, quadrature_weights):
        signs = np.where(np.arange(nodes.size) % 2, -1.0, 1.0)
        self.nodes = nodes
        self.barycentric = signs * np.sqrt(nodes * (1 - nodes) * quadrature_weights)
        # Barycentric weights on two or more nodes sum to zero, fixing the endpoint weight at c = 0 directly.
        with_start = self.barycentric / nodes
        self.nodes_with_start = np.concatenate([[0.0], nodes])
        self.barycentric_with_start = np.concatenate([[-with_start.sum()], with_start])

    def evaluate(self, values, c, with_start=False):
        """Evaluate nodal arrays (with stages along the trailing axis) at normalized times c."""
        times = np.atleast_1d(np.asarray(c, float))
        block = max(1, BLOCK_ENTRIES // self.nodes.size)
        result = np.concatenate([values @ self.matrix(times[first:first + block], with_start).T
                                 for first in range(0, times.size, block)], axis=-1)
        return result[..., 0] if np.ndim(c) == 0 else result

    def matrix(self, c, with_start=False):
        nodes, weights = ((self.nodes_with_start, self.barycentric_with_start) if with_start else
                          (self.nodes, self.barycentric))
        distance = np.asarray(c, float)[..., None] - nodes
        hits = distance == 0
        distance[hits] = 1.0
        terms = weights / distance
        cardinals = terms / terms.sum(axis=-1, keepdims=True)
        on_node = hits.any(axis=-1)
        cardinals[on_node] = hits[on_node]
        return cardinals
