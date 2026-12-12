"""H3 window planning, without model weights or a running ComfyUI."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__" and len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.argv.pop(1)

from arbor.region_windows import window_spans


class RegionWindows(unittest.TestCase):
    def test_short_tracks_and_explicit_overlap(self):
        self.assertEqual(window_spans(0, 362), [])
        for n in (1, 5, 17, 294, 362):
            self.assertEqual(window_spans(n, 362, 8), [(0, n, 0)])
        self.assertEqual(window_spans(20, 8), [(0, 7, 0), (7, 7, 0), (14, 6, 0)])
        self.assertEqual(window_spans(26, 17, 5), [(0, 15, 5), (10, 16, 0)])
        self.assertEqual(window_spans(370, 362, 8), [(0, 189, 8), (181, 189, 0)])

    def test_use_real_frames_only_when_there_is_room(self):
        self.assertEqual(window_spans(363, 362), [(0, 186, 4), (182, 181, 0)])
        self.assertEqual(window_spans(1440, 362),
                         [(0, 362, 2), (360, 362, 2), (720, 362, 2), (1080, 360, 0)])
        # Already full, or only one spare slot in a shared reel.
        self.assertEqual(window_spans(724, 362), [(0, 362, 0), (362, 362, 0)])
        self.assertEqual(window_spans(370, 362), [(0, 185, 0), (185, 185, 0)])

    def test_first_window_keeps_its_anchor_budget(self):
        # 188 frames plus four anchors already fill the 192-frame aligned window.
        self.assertEqual(window_spans(376, 362)[0], (0, 192, 4))
        self.assertEqual(window_spans(376, 362, reserve=4)[0], (0, 188, 0))
        # Only the first window can borrow frames before the track.
        self.assertEqual(window_spans(1440, 362, reserve=4),
                         [(0, 360, 0), (360, 362, 2), (720, 362, 2), (1080, 360, 0)])

    def test_no_extra_windows_padded_frames_or_audio_steps(self):
        def cost(n):
            single = 5 + 17 * math.ceil((n - 5) / 17)
            grouped = 17 * math.ceil((n + 1) / 17)
            return single, grouped, round(single * 40 / 24)

        for length in range(363, 3001):
            count = math.ceil(length / 362)
            step = math.ceil(length / count)
            for reserve in (0, 4):
                spans = window_spans(length, 362, reserve=reserve)
                self.assertEqual(len(spans), count)
                committed = tail = 0
                for start, n, hold in spans:
                    self.assertEqual(start, committed)
                    self.assertEqual(n - hold, min(step, length - start))
                    self.assertGreater(n, tail + hold)
                    self.assertIn(hold, (0, 2, 4))
                    self.assertLessEqual(start + n, length)
                    self.assertLessEqual(n, 362)
                    anchors = min(reserve, 362 - (n - hold)) if start == 0 else 0
                    for anchor in range(anchors + 1):
                        self.assertLessEqual(n + anchor, 362)
                        self.assertEqual(cost(n + anchor), cost(n - hold + anchor))
                    committed += n - hold
                    tail = hold
                self.assertEqual((committed, tail), (length, 0))


if __name__ == "__main__":
    unittest.main()
