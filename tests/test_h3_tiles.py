"""CPU regressions for H3 spatial tiling. Pass the ComfyUI directory as the first argument."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True
    torch.set_num_threads(2)

from arbor import nodes_sampling as sampling
from comfy.utils import pack_latents, unpack_latents


class H3Tiles(unittest.TestCase):
    def test_attention_statistics_follow_the_same_tile_over_steps(self):
        import uuid
        from types import SimpleNamespace

        branch = uuid.uuid4()
        options = {"uuids": [branch]}
        x, shapes = pack_latents([torch.ones(1, 24, 2, 20, 40), torch.zeros(1, 32, 2, 8)])
        cache, previous = {}, []
        wrapper = sampling.make_wrapper(2, 2, 4, 4)

        def attention(z, t, transformer_options, **kw):
            tile_id, = transformer_options["uuids"]
            self.assertIsInstance(tile_id, uuid.UUID)
            key = (z.shape, tile_id)
            previous.append(cache.get(key))
            cache[key] = len(previous)
            transformer_options["minimax_h3_layout"] = object()
            return z

        for start in (0, 0, 5):
            opts = dict(options, context_window=SimpleNamespace(index_list=[start]))
            wrapper(attention, {"input": x, "timestep": None, "c": {"latent_shapes": shapes, "transformer_options": opts}})
            self.assertNotIn("minimax_h3_layout", opts)
        self.assertEqual(options, {"uuids": [branch]})
        self.assertEqual(previous, [None] * 4 + [1, 2, 3, 4] + [None] * 4)

    def run_tiles(self, h, w, ty, tx, overlap, predict):
        boxes = sampling.plan_tiles(h, w, ty, tx, overlap)
        coverage = torch.zeros(h, w, dtype=torch.int32)
        for y0, y1, x0, x1 in boxes:
            for lo, hi, size in ((y0, y1, h), (x0, x1, w)):
                self.assertTrue(0 <= lo < hi <= size + size % 2)
                self.assertEqual(lo % 2, 0)
                self.assertTrue(hi == size or hi % 2 == 0)
            coverage[y0:y1, x0:x1] += 1
        self.assertTrue(coverage.all(), "Missing latent cells at a tile border")
        self.assertEqual(len(boxes), len(set(boxes)))

        rng = torch.Generator().manual_seed(7)
        video = torch.randn(1, 24, 2, h, w, generator=rng)
        audio = torch.randn(1, 32, 2, 8, generator=rng)
        x, shapes = pack_latents([video, audio])
        before = x.clone()
        calls = []

        def model(z, t, latent_shapes, **kwargs):
            v, a = unpack_latents(z, latent_shapes)
            self.assertTrue(torch.equal(a, audio), "A tile changed the shared audio input")
            box = boxes[len(calls)]
            calls.append(box)
            return pack_latents(predict(v, a, box))[0]

        wrapper = sampling.make_wrapper(ty, tx, overlap, overlap)
        result = wrapper(model, {"input": x, "timestep": torch.tensor([.5]), "c": {"latent_shapes": shapes}})
        self.assertEqual(calls, boxes)
        self.assertTrue(torch.equal(x, before))
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all())
        v, a = unpack_latents(result, shapes)
        return video, audio, v, a

    def test_pixelwise_model_matches_full_frame(self):
        for case in (
            (135, 240, 0, 0, 8),  # 3840 x 2160, odd latent height
            (135, 239, 0, 0, 8),
            (68, 120, 0, 0, 8),
            (90, 160, 2, 2, 8),
            (43, 67, 3, 4, 0),
            (48, 96, 2, 3, 0),
            (64, 66, 4, 4, 44),  # several tiles can contribute at the same location
            (20, 38, 2, 3, 64),  # overlap exceeds the canvas
            (48, 84, 1, 1, 8),
        ):
            with self.subTest(case=case):
                video, audio, v, a = self.run_tiles(*case, lambda x, y, box: (x * .75 + .125, y * .5))
                torch.testing.assert_close(v, video * .75 + .125)
                torch.testing.assert_close(a, audio * .5)

    def test_actual_overlap_has_complementary_smooth_weights(self):
        # A 128 px request yields 10 vertical and 8 horizontal cells after patch rounding.
        def predict(v, a, box):
            y0, _, x0, _ = box
            out = torch.ones_like(v)
            out[:, 0].fill_(float(x0 > 0))
            out[:, 1].fill_(float(y0 > 0))
            return out, a + float(x0 > 0)

        _, audio, v, a = self.run_tiles(90, 160, 2, 2, 8, predict)
        torch.testing.assert_close(a, audio + .5)
        torch.testing.assert_close(v[:, 2], torch.ones_like(v[:, 2]))
        for axis, field, lo, hi in (("x", v[0, 0, 0], 76, 84), ("y", v[0, 1, 0].T, 40, 50)):
            with self.subTest(axis=axis):
                line = field[0]
                torch.testing.assert_close(field, line.expand_as(field))
                self.assertTrue((line[:lo] == 0).all())
                torch.testing.assert_close(line[hi:], torch.ones_like(line[hi:]))
                ramp = line[lo:hi]
                self.assertTrue(0 <= ramp[0] < .05)
                self.assertTrue((ramp.diff() >= 0).all())
                self.assertLess(float(ramp.diff().max()), .35)
                torch.testing.assert_close(ramp + ramp.flip(0), torch.ones_like(ramp))

    def test_invalid_predictions_use_valid_neighbour_or_input(self):
        # Two tiles cover [0,24) and [16,40). Only the first frame is damaged.
        def predict(v, a, box):
            x0 = box[2]
            out = torch.full_like(v, .5 if x0 else -.25)
            damage = {0: float("-inf"), 17: float("nan"), 20: float("inf")} if not x0 else {
                18: float("inf"), 20: float("nan"), 39: float("-inf")}
            for x, value in damage.items():
                out[:, :, 0, 3, x - x0] = value
            return out, a

        video, audio, v, a = self.run_tiles(12, 40, 1, 2, 8, predict)
        torch.testing.assert_close(a, audio)
        for x, value in ((17, .5), (18, -.25)):
            actual = v[:, :, 0, 3, x]
            torch.testing.assert_close(actual, torch.full_like(actual, value))
        for x in (0, 20, 39):
            self.assertTrue(torch.equal(v[:, :, 0, 3, x], video[:, :, 0, 3, x]))
        torch.testing.assert_close(v[:, :, 1, 3], v[:, :, 1, 4])
        torch.testing.assert_close(v[:, :, 0, 4], v[:, :, 1, 4])


if __name__ == "__main__":
    unittest.main()
