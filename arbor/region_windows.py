"""Sampling windows for one continuous H3 repair track."""

import math


def window_spans(length: int, limit: int, overlap: int = 0, *, reserve: int = 0) -> list[tuple[int, int, int]]:
    """Return (start, frame count, held tail) on the original timeline.

    With no explicit overlap, keep every window start and replace some of H3's
    repeated end frames with real frames from the next window. The first
    window may also need up to `reserve` source frames before the track.
    """
    if limit < 1 or length < 0 or reserve < 0:
        raise ValueError("Invalid region length, window limit or anchor reserve.")
    if length <= limit:
        return [(0, length, 0)] if length else []

    overlap = min(max(overlap, 0), limit // 3)
    if overlap:
        total = length - overlap
        count = math.ceil(total / (limit - overlap))
        bounds = [i * total // count for i in range(count + 1)]
        return [(start, stop - start + overlap, overlap if stop < total else 0)
                for start, stop in zip(bounds, bounds[1:])]

    step = math.ceil(length / math.ceil(length / limit))
    # An isolated video ends on 17k + 5. A member of a shared reel occupies
    # 17k slots with at least one held frame. Neither budget may grow.
    padding = 0
    if limit >= 17 + 5:
        padding = min((5 - step) % 17, (-1 - step) % 17, limit - step)
    spans = []
    for start in range(0, length, step):
        size = min(step, length - start)
        room = padding - (reserve if start == 0 else 0)
        # Leave at least one exclusive frame in the next window. A short,
        # even blend avoids an exact 50/50 double exposure at the midpoint.
        hold = max(0, min(4, room, length - start - size - 1))
        hold -= hold % 2
        spans.append((start, size + hold, hold))
    return spans
