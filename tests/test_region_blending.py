"""CPU paste regressions. Run with the embedded Python and the ComfyUI directory."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True

from arbor import nodes_region as region


def weights(bits, box, grow, width, mode="mask", keep=None, sampling=0.):
    n, h, w = bits.shape
    frames = list(range(n))
    run = region.Run(dict.fromkeys(frames, box), dict.fromkeys(frames, [1]), labels=bits)
    return region.paste_mask.__wrapped__([run], frames, dict.fromkeys(frames, (0, 0, w, h)),
                                         h, w, mode, grow, sampling, keep, image_feather=width, device="cpu")


class RegionBlending(unittest.TestCase):
    def test_cached_composite_matches_full_redraw(self):
        from arbor.region_spill import RegionSpill

        torch.set_num_threads(2)
        clip = SimpleNamespace(tokenize=str, encode_from_tokens_scheduled=lambda text: [text])
        for mode, grow, feather, group, n in (("mask", 0., .1, 0, 9), ("mask", .15, .1, 128, 9),
                                             ("bbox", .15, 0., 128, 9), ("mask", .15, 0., 0, 363)):
            images = torch.full((n, 64, 96, 3), .25)
            masks = torch.zeros(n, 64, 96)
            masks[:, 14:32, 16:32] = 1
            subjects = None
            if n == 9:
                masks[:, 28:42, 44:56] = 1
                subject = torch.zeros_like(masks)
                subject[:, 26:44, 29:41] = 1
                subjects = {"subject_1": subject}
            inputs = dict(model=object(), vae=object(), clip=clip, images=images, masks=masks, sampler=None,
                          sigmas=torch.tensor([1., 0.]), denoise=1., seed=1, prompt="test", refine_size=64,
                          context=2., max_size=480, group_size=group, paste=mode, grow=grow, feather=feather,
                          subject_masks=subjects)
            calls = []

            def sample(model, vae, clips, *args, **kwargs):
                result = []
                for item in clips:
                    calls.append(item.seed)
                    result.append((item.pixels + item.area[..., None] * (.125 * len(calls))).half())
                return result

            with self.subTest(mode=mode, grow=grow, frames=n), patch.object(region, "redraw_batch", sample):
                _, bundle = region.H3RegionRun.execute(**inputs, _defer_paste=True).result
                ready, _, _, raw = region.H3RegionClips.execute(bundle).result
                self.assertIsInstance(ready, region.PastePlan)
                if n == 363:
                    self.assertEqual(len(ready.tails), 1)
                saved = [t.clone() for t in raw]
                for width in (.05, 0., .18, .05):
                    calls.clear()
                    actual, = region.H3RegionVideo.execute(images, ready, width).result
                    self.assertFalse(calls)
                    expected, *_ = region.H3RegionRedraw.execute(**inputs, image_feather=width).result
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertTrue(all(torch.equal(t, u) for t, u in zip(raw, saved)))
                    self.assertTrue((images == .25).all())
                if n == 363:
                    with TemporaryDirectory() as folder, patch.object(
                            RegionSpill, "for_images", return_value=RegionSpill(folder, 0)) as budget:
                        disk_result = ready.render(images, .05)
                        self.assertGreaterEqual(budget.call_args.args[1], sum(t.nbytes for t in raw) * 2)
                        self.assertTrue(torch.equal(disk_result, expected))
                        del disk_result

    def test_speaking_does_not_move_the_whole_face(self):
        y, x = torch.meshgrid(torch.arange(192), torch.arange(192), indexing="ij")

        def spot(cx, cy, w, h):
            return torch.exp(-((x - cx) / w).square() - ((y - cy) / h).square())

        face = .48 + .0008 * (x - 96) + .1 * spot(96, 96, 60, 74)
        face -= .14 * (spot(70, 80, 10, 5) + spot(122, 80, 10, 5)) + .065 * spot(96, 105, 6, 9)
        dx = torch.sin(torch.arange(18) * 2.45)[:, None, None] * 7
        still = (face - .11 * spot(96, 116, 16, 3))[None, None].expand(18, 1, 192, 192)
        speech = (face - .11 * spot(96 + dx, 116, 16, 3))[:, None]
        mask = ((x - 96).square() + (y - 96).square() < 68 ** 2)[None].expand(18, 192, 192)
        for move in (0., 1.5):
            shifted = region._warped(speech, torch.tensor([[0., move, 0.]]).expand(18, 3),
                                     torch.full((18, 2), 96.), "bicubic")
            p, *_ = region._fit_alignment(region._alignment_detail(still), region._alignment_detail(shifted), mask)
            self.assertLess(float((p[:, 1] + move).abs().max()), .25)

    def test_alignment_separates_lighting_from_motion_in_one_window(self):
        y, x = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")

        def spot(cx, cy, w, h):
            return torch.exp(-((x - cx) / w).square() - ((y - cy) / h).square())

        texture = .5 + .003 * (x - 48) - .13 * (spot(34, 40, 6, 3) + spot(62, 40, 6, 3))
        texture -= .085 * spot(48, 58, 9, 2)
        source = texture[None, None].expand(8, 1, 96, 96).contiguous()
        light = torch.sin(torch.arange(8) * torch.pi / 4)[:, None, None, None]
        decoded = source * (1 + .01 * light) + .012 * light * spot(40, 50, 70, 70)
        # Only the last frame moves. A whole-window structure gate alone cannot protect the still frames.
        decoded[-1:] = region._warped(source[-1:], torch.tensor([[0., 3.05, 0.]]),
                                      torch.full((1, 2), 48.), "bicubic")
        mask = torch.zeros((8, 96, 96), dtype=torch.bool)
        mask[:, 16:80, 16:80] = True
        before, after = (v.movedim(1, -1) for v in (source, decoded))
        output, moved = region.align.__wrapped__(before, after, [mask], device="cpu")
        self.assertLess(float((output[:-1] - after[:-1]).abs().max()), 1 / 255)
        self.assertAlmostEqual(moved, 3.05, delta=.15)
        self.assertLess(float((output[-1] - before[-1])[mask[-1]].abs().mean()), .001)

    def test_many_face_clips_influence_memory_budget(self):
        import folder_paths
        from comfy import model_management as mm
        from arbor.region_spill import GIB, RegionSpill

        images = torch.zeros(1, 16, 16, 3)
        with TemporaryDirectory() as folder, patch.object(folder_paths, "get_temp_directory", return_value=folder), \
                patch.object(mm, "get_free_memory", return_value=2 * GIB):
            self.assertIsNone(RegionSpill.for_images(images))
            self.assertIsNotNone(RegionSpill.for_images(images, clip_bytes=2 * GIB))
            with patch.object(mm, "get_free_memory", return_value=5 * GIB):
                self.assertIsNone(RegionSpill.for_images(images, clip_bytes=2 * GIB))

    def test_repeated_contours_still_respect_per_frame_protection(self):
        labels = torch.zeros(6, 48, 48)
        labels[:, 11:37, 11:37] = 1
        labels[4:, 8:12, 16:32] = 1
        keep = torch.zeros_like(labels)
        keep[2, 24, 24] = 1
        frames = list(range(len(labels)))
        run = region.Run(dict.fromkeys(frames, (11, 11, 37, 37)), dict.fromkeys(frames, [1]), labels=labels)
        pos = dict.fromkeys(frames, (0, 0, 48, 48))
        args = ([run], frames, pos, 48, 48, "mask", .15, 0., keep)
        with patch.object(region, "_grow_outline", wraps=region._grow_outline) as grow:
            packed = region.paste_mask.__wrapped__(*args, compress=True, image_feather=.05, device="cpu")
            self.assertEqual(grow.call_count, 2)
        with patch.object(region, "at_once", return_value=1):
            reference = region.paste_mask.__wrapped__(*args, quantized=True, image_feather=.05, device="cpu")
        for result, expected in zip(packed, reference):
            self.assertTrue(torch.equal(result[:], expected))
            self.assertIs(result.frames[0], result.frames[1])
            self.assertEqual(expected[2, 24, 24], 0)
            self.assertEqual(expected[3, 24, 24], 255)

    def test_block_drift_matches_whole_clip(self):
        source = torch.rand(11, 33, 47, 3, dtype=torch.float16)
        generated = source.roll(2, 1)
        for bits in (source[..., 0] > .4, torch.ones_like(source[..., 0], dtype=torch.bool)):
            packed = region.PackedMask.empty(bits.shape)
            packed.write(0, bits)
            rest = ~bits[:, ::4, ::4]
            delta = source[:, ::4, ::4].float() - generated[:, ::4, ::4].float()
            expected = (delta[rest].double().sum(0) / max(int(rest.sum()), 1)).float()
            with patch.object(region, "at_once", return_value=3):
                for area in (packed, bits):
                    self.assertTrue(torch.equal(region.drift(source, generated, area), expected))

    def test_fractional_growth_is_continuous(self):
        bits = torch.zeros(1, 64, 64)
        bits[:, 18:46, 18:46] = 1
        for mode in ("mask", "bbox"):
            for width in (.05, .2):
                samples = [weights(bits, (18, 18, 46, 46), r / 28, width, mode)
                           for r in (2.99, 3., 3.01)]
                for (hard, a), (_, b) in zip(samples, samples[1:]):
                    self.assertLess(float((a - b).abs().max()), .01)
                    self.assertTrue(torch.all(a <= hard))
                    self.assertEqual(a[0, 32, 32], 1)

    def test_arc_is_smooth_and_strand_remains_visible(self):
        y, x = torch.meshgrid(torch.arange(128) - 64, torch.arange(128) - 64, indexing="ij")
        bits = (x.square() + y.square() <= 40**2)[None].float()
        bits[:, 32:96, 22] = 1
        bits[:, 60:69, 60:69] = 0
        sampling, alpha = weights(bits, (22, 24, 105, 105), 0., .05, sampling=.05)
        self.assertTrue(torch.all(alpha[~bits.bool()] == 0))
        self.assertTrue(torch.all(torch.diff(alpha[0, 24:38, 64]) >= 0))
        self.assertLess(alpha[0, 24, 64], .03)
        self.assertGreater(alpha[0, 64, 22], .7)
        self.assertTrue(torch.equal(sampling, weights(bits, (22, 24, 105, 105), 0., 0., sampling=.05)[0]))

    def test_protected_subject_is_soft_only_on_the_editable_side(self):
        bits = torch.zeros(7, 64, 64)
        bits[:, 5:59, 5:59] = 1
        keep = torch.zeros_like(bits)
        keep[3, 32, 32] = 1
        for mode in ("mask", "bbox"):
            def sample(width):
                return weights(bits, (5, 5, 59, 59), 0., width, mode, keep)
            hard, hard_rgb = sample(0.)
            sampling, rgb = sample(.08)
            with patch.object(region, "at_once", return_value=2):
                self.assertTrue(torch.equal(sample(.08)[1], rgb))
            self.assertTrue(torch.equal(hard, hard_rgb))
            self.assertTrue(torch.equal(hard, sampling))
            self.assertEqual(hard[3, 32, 37], 1)
            self.assertTrue(torch.all(rgb[3, 28:37, 28:37] == 0))
            self.assertTrue(0 < rgb[3, 32, 37] < .05)
            self.assertTrue(torch.all(torch.diff(rgb[3, 32, 36:48]) >= 0))
            self.assertEqual(rgb[2, 32, 32], 1)

    def test_nearby_strip_and_closed_hole(self):
        bits = torch.zeros(1, 64, 92)
        bits[:, 4:60, 8:68] = 1
        bits[:, 29:36, 30:37] = 0
        bits[:, 4:60, 72:77] = 1
        box = (8, 4, 77, 60)
        for sigma in (4., 4.00001, 12.):
            _, edge = weights(bits, box, 0., sigma / 69)
            self.assertAlmostEqual(float(edge[0, 32, 73]), .648, places=4)
            self.assertEqual(edge[0, 32, 74], 1)
            self.assertEqual(edge[0, 32, 33], 0)
        _, filled = weights(bits, box, 4 / 69, 4 / 69)
        self.assertEqual(filled[0, 32, 33], 1)

    def test_unrelated_face_keeps_its_edge_during_a_group_fade(self):
        frames = [0, 1]
        labels = torch.zeros(2, 128, 160)
        labels[:, 50:70, 24:44] = 1
        labels[:, 30:90, 80:140] = 2
        small = region.Run(dict.fromkeys(frames, (24, 50, 44, 70)), dict.fromkeys(frames, [1]), labels=labels)
        large = region.Run(dict.fromkeys(frames, (80, 30, 140, 90)), dict.fromkeys(frames, [2]),
                           labels=labels, blend=[1., .5])
        for mode in ("mask", "bbox"):
            crop = region.Crop([small, large], frames, dict.fromkeys(frames, (0, 0, 160, 128)), (128, 160))
            region.cut(torch.zeros(2, 128, 160, 3), crop, 0, 2, mode, .15, 0., None, image_feather=.05)
            a, b = crop.paste_weights[:]
            self.assertTrue(torch.equal(a[:, :60], b[:, :60]))
            self.assertTrue(0 < b[60, 16] < 255)
            self.assertEqual(b[60, 110], 128)

    def test_colour_ramp_has_no_secondary_ring(self):
        alpha = torch.linspace(0, 1, 257)[None, None, :, None].expand(1, 32, 257, 1)
        src = torch.full((1, 32, 257, 3), .4)
        diff = torch.tensor([9., -7., 4.]) / 255
        new = src + diff
        for temporal in (1., .4, 0.):
            w = alpha * temporal
            result = torch.lerp(src, new, w)
            unchanged = result[:, :, [0, -1]].clone()
            region._match_edge_colour(result, src, new, w, alpha)
            self.assertTrue(torch.equal(unchanged, result[:, :, [0, -1]]))
            step = torch.diff(result, dim=2) / diff
            self.assertGreaterEqual(float(step.min()), -2e-6)
            self.assertLess(float(step.max()), 2 / 256)
            if not temporal:
                self.assertTrue(torch.equal(src, result))

    def test_exact_grid_preserves_source_and_cached_clip(self):
        original = torch.rand(2, 48, 96, 3)
        decoded = torch.rand_like(original)
        saved = decoded.clone()
        mask = torch.zeros(2, 48, 96, dtype=torch.uint8)
        mask[:, 6:42, 17:79] = 255
        shift = torch.tensor([.01, -.02, .03])
        result = region._blend.__wrapped__(original, decoded, mask, shift, (20., 0., 96., 48.),
                                           (20, 0, 116, 48), device="cpu")
        self.assertTrue(torch.equal(result[mask == 0], original[mask == 0]))
        self.assertTrue(torch.equal(result[mask == 255], (decoded + shift).clamp(0, 1)[mask == 255]))
        self.assertTrue(torch.equal(decoded, saved))


if __name__ == "__main__":
    unittest.main()
