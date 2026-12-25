"""Run with ComfyUI's embedded Python and the ComfyUI folder as argument."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True
    torch.set_num_threads(2)

import folder_paths
from arbor.nodes_mask_preview import MaskPreview, _framing, region


class MaskPreviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for kind in ("temp", "output"):
            directory = self.root / kind
            directory.mkdir()
            redirect = patch.object(folder_paths, f"get_{kind}_directory", return_value=str(directory))
            redirect.start()
            self.addCleanup(redirect.stop)

    def render(self, images, mask, **options):
        original, selection = images.clone(), mask.clone()
        output = MaskPreview.execute(images=images, mask=mask, **options)
        self.assertTrue(torch.equal(images, original))
        self.assertTrue(torch.equal(mask, selection))
        result, clip = output.result
        ui = output.ui if isinstance(output.ui, dict) else output.ui.as_dict()
        self.assertTrue(ui["animated"][0])
        ref, = ui["images"]
        self.assertEqual(ref["type"], "temp")
        path = self.root / "temp" / ref["subfolder"] / ref["filename"]
        self.assertTrue(path.resolve().is_relative_to(self.root / "temp"))
        self.assertEqual(Path(clip.get_stream_source()), path)
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            self.assertEqual(clip.get_dimensions(), (stream.width, stream.height))
            self.assertFalse(video.streams.audio)
            self.assertAlmostEqual(float(stream.average_rate), options.get("fps", 24), places=3)
            frames = np.stack([f.to_ndarray(format="rgb24") for f in video.decode(stream)])
        self.assertEqual(len(frames), len(result))
        self.assertEqual(len(result), len(images))
        return result, frames

    def test_white_overlay_broadcasts_without_changing_odd_source_dimensions(self):
        images = torch.full((3, 43, 65, 3), .25)
        mask = torch.zeros(1, 43, 65)
        mask[:, 8:32, 12:44] = 1
        result, frames = self.render(images, mask, expand=0.)
        torch.testing.assert_close(result, images + (1 - images) * .5 * mask[..., None])
        self.assertEqual(frames.shape, (3, 44, 66, 3))
        np.testing.assert_allclose(frames[:, 16, 24], 159, atol=6)
        np.testing.assert_allclose(frames[:, 16, 56], 64, atol=6)
        self.assertFalse(any((self.root / "output").rglob("*.mp4")))

    def test_only_three_controls_and_no_persistent_video_for_legacy_inputs(self):
        schema = MaskPreview.define_schema()
        controls = [i.id for i in schema.inputs]
        self.assertEqual(controls, ["images", "mask", "opacity", "fps", "expand"])
        self.assertEqual([(o.display_name, o.get_io_type()) for o in schema.outputs],
                         [("images", "IMAGE"), ("video", "VIDEO")])
        images = torch.zeros(4, 48, 96, 3)
        mask = torch.zeros(4, 48, 96)
        mask[:, :, :32] = 1
        mask[:, :, 32:64] = .5
        result, frames = self.render(images, mask, color="#ff0000", opacity=.8, fps=23.976,
                                     save_preview=True)
        torch.testing.assert_close(result, (mask[..., None] * .8).expand_as(images))
        self.assertFalse(any((self.root / "output").rglob("*.mp4")))
        # Sample well inside each band to avoid chroma subsampling at its edge.
        np.testing.assert_allclose(frames[0, 24, [16, 48, 80]], [[204]*3, [102]*3, [0]*3], atol=8)

    def test_expansion_frames_a_lower_resolution_mask_without_growing_its_outline(self):
        images = torch.linspace(0, .3, 80).view(1, 1, 80, 1).expand(4, 80, 80, 3)
        mask = torch.zeros(1, 40, 40)
        mask[:, 10:30, 15:25] = 1
        result, frames = self.render(images, mask, expand=.1, opacity=1.)
        # The source box is 20 x 40. Only the crop gains 2 px per side and 4 px above and below.
        clean, unmasked = self.render(images, mask, expand=.1, opacity=0.)
        torch.testing.assert_close(clean, images[:, 16:64, 28:52], rtol=0, atol=1e-5)
        self.assertEqual(result.shape, clean.shape)
        torch.testing.assert_close(result[:, 8:40, 6:18], torch.ones_like(result[:, 8:40, 6:18]))
        torch.testing.assert_close(result[:, 1], clean[:, 1])
        self.assertEqual(frames.shape, (4, 48, 24, 3))
        np.testing.assert_allclose(frames[:, 24, 12], 255, atol=8)
        np.testing.assert_allclose(unmasked[:, 24, 12], float(images[0, 40, 40, 0]) * 255, atol=8)
        np.testing.assert_allclose(frames[:, 1, 12], float(images[0, 17, 40, 0]) * 255, atol=8)

    def test_disconnected_regions_and_occlusion_keep_all_frames(self):
        images = torch.zeros(7, 80, 120, 3)
        images[..., 2] = torch.arange(7)[:, None, None] / 10
        mask = torch.zeros(7, 80, 120)
        for t in (1, 2, 4, 5):
            x = 14 + 4 * t
            mask[t, 30:50, x:x + 12] = images[t, 30:50, x:x + 12, 0] = 1
            mask[t, 30:50, x + 48:x + 60] = images[t, 30:50, x + 48:x + 60, 1] = 1
        clean, frames = self.render(images, mask, expand=.1, opacity=0.)
        self.assertLess(clean.shape[1], images.shape[1])
        for t, frame in enumerate(clean):
            torch.testing.assert_close(frame[..., 2], torch.full_like(frame[..., 2], t / 10))
            if t in (0, 3, 6):
                self.assertLess(int(frames[t, ..., :2].max()), 12)
            else:
                # Both the red and green objects must survive, even after the missed detection.
                self.assertTrue((frame[..., :2].amax((0, 1)) > .95).all())

    def test_scene_changes_do_not_reset_the_crop_during_a_gap(self):
        images = torch.zeros(20, 80, 160, 3)
        images[..., 0] = torch.linspace(0, 1, 160)
        images[6:13, ..., 1:] = 1 - images[6:13, ..., :1]
        mask = torch.zeros(20, 80, 160)
        mask[1:6, 20:60, 10:30] = 1
        mask[13:19, 20:60, 10:30] = 1
        # Both cuts would normally reset tracking, centering the crop for the entire gap.
        self.assertEqual(region.shot_starts(images), [0, 6, 13])
        with patch.object(region, "shot_starts", side_effect=AssertionError("unexpected shot detection")):
            clean, frames = self.render(images, mask, expand=.1, opacity=0.)
        torch.testing.assert_close(clean, images[:, 16:64, 8:32], rtol=0, atol=1e-5)
        self.assertEqual(frames.shape, (20, 48, 24, 3))

    def test_portrait_crop_ignores_sam_speckles_and_recenters_on_fast_motion(self):
        images = torch.zeros(24, 180, 320, 3)
        mask = torch.zeros_like(images[..., 0])
        for i in range(len(images)):
            x = 165 if 8 <= i < 16 else 50
            mask[i, 20:160, x:x + 70] = 1
        mask[8:16, 80:82, 10:13] = 1
        mask[8:16, 78:84, 9] = .15
        result, frames = self.render(images, mask, opacity=1., expand=.1)
        self.assertEqual(result.shape, (24, 168, 84, 3))
        self.assertEqual(frames.shape, result.shape)
        for frame in result:
            rows, cols = torch.where(frame[..., 0] > .5)
            self.assertGreaterEqual(int(cols.min()), 5)
            self.assertLessEqual(int(cols.max()), 78)
            self.assertEqual(int(rows.min()), 14)
            self.assertEqual(int(rows.max()), 153)
        # Large expansion must stop at the source height without widening the crop.
        shape, positions = _framing(images, mask, 1., lambda: None)
        self.assertEqual(shape, (180, 90))
        for x, y, w, h in positions:
            self.assertEqual((y, w, h), (0, 90, 180))

    def test_scattered_noise_during_a_gap_does_not_widen_the_crop(self):
        images = torch.zeros(5, 90, 190, 3)
        mask = torch.zeros_like(images[..., 0])
        mask[(0, 4), 20:60, 20:40] = 1
        mask[1:4, 20, 1] = mask[1:4, 30, 170] = 1
        shape, positions = _framing(images, mask, .1, lambda: None)
        self.assertEqual(shape, (48, 24))
        self.assertEqual(positions, [(18., 16., 24., 48.)] * 5)
        # An intentionally tiny mask on its own is still a valid input.
        mask.zero_()
        mask[:, 20:24, 20:22] = 1
        shape, _ = _framing(images, mask, .5, lambda: None)
        self.assertEqual(shape, (8, 4))

    def test_aspect_is_typical_and_real_wider_selections_stay_in_view(self):
        images = torch.zeros(7, 240, 320, 3)
        mask = torch.zeros_like(images[..., 0])
        mask[:, 50:130, 100:140] = 1
        mask[3, 50:130, 180:200] = 1
        shape, positions = _framing(images, mask, .1, lambda: None)
        self.assertEqual(shape, (240, 120))
        x, y, w, h = positions[3]
        self.assertLessEqual(x, 100)
        self.assertGreaterEqual(x + w, 200)
        self.assertLessEqual(y, 50)
        self.assertGreaterEqual(y + h, 130)

    def test_odd_soft_selection_at_source_edge_has_video_safe_even_dimensions(self):
        images = torch.zeros(2, 91, 191, 3)
        mask = torch.zeros(1, 91, 191)
        mask[:, 0:53, -25:] = .25
        output, frames = self.render(images, mask, opacity=1., expand=.1)
        self.assertEqual(output.shape, (2, 64, 30, 3))
        self.assertEqual(frames.shape, output.shape)
        self.assertAlmostEqual(float(output[0, 0, -1, 0]), .25, places=5)
        self.assertEqual(float(output[0, -1, 0, 0]), 0.)

    def test_empty_selection_falls_back_to_full_view(self):
        images = torch.full((2, 48, 64, 3), .25)
        result, frames = self.render(images, torch.zeros(2, 48, 64), expand=.25)
        self.assertTrue(torch.equal(result, images))
        np.testing.assert_allclose(frames, 64, atol=6)


if __name__ == "__main__":
    unittest.main()
