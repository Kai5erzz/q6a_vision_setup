"""Geometry helpers for E2025 quad ordering and alignment.

Extracted from e2025_raw.py for modularity.
"""

import numpy as np


def order_quad_points(pts):
    """Order 4 points into [top_left, top_right, bottom_right, bottom_left].

    Strategy:
      1. Sort by y to find top two and bottom two.
      2. Within each pair, sort by x to get left/right.
    """
    pts = np.array(pts, dtype=np.float32)
    idx = np.argsort(pts[:, 1])  # sort by y ascending
    top_two = pts[idx[:2]]
    bot_two = pts[idx[2:]]
    top_sorted = top_two[np.argsort(top_two[:, 0])]
    bot_sorted = bot_two[np.argsort(bot_two[:, 0])]
    return [top_sorted[0].tolist(), top_sorted[1].tolist(),
            bot_sorted[1].tolist(), bot_sorted[0].tolist()]


def align_quad_to_previous(curr_quad, prev_quad):
    """Align curr_quad point ordering to prev_quad.

    Tries 4 forward rotations + 4 reversed rotations of curr_quad,
    picks the permutation that minimises sum of squared distances
    to prev_quad.

    Returns:
        (aligned_quad, alignment_cost)
    """
    curr = order_quad_points(curr_quad)
    prev = np.array(prev_quad, dtype=np.float32)

    best = None
    best_cost = float('inf')
    for flip in (False, True):
        seq = list(reversed(curr)) if flip else list(curr)
        for rot in range(4):
            candidate = seq[rot:] + seq[:rot]
            cost = float(np.sum((np.array(candidate) - prev) ** 2))
            if cost < best_cost:
                best_cost = cost
                best = candidate

    return best, best_cost

