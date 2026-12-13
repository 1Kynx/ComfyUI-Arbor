"""CPU regressions for large media batches. Pass the ComfyUI directory as the first argument."""

import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True
    torch.set_num_threads(2)

import folder_paths
from arbor import grid, load_media, media, nodes_files, nodes_image
from arbor.tree import DataTree


class MediaBatches(unittest.TestCase):
    def test_resize_matches_native_lanczos_and_shares_an_expanded_mask(self):
        import comfy.utils

        image = torch.rand(5, 800, 1024, 3)
        mask = torch.rand(1, 800, 1024).expand(5, -1, -1)
        expected = comfy.utils.common_upscale(image.movedim(-1, 1), 128, 128, "lanczos", "center").movedim(1, -1)
        result, resized, *_ = nodes_image.SmartResize.execute(
            image, {"mode": "fill & crop", "width": 128, "height": 128}, "1", "lanczos", True, mask).result
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertEqual(resized.shape, (5, 128, 128))
        self.assertEqual(resized.stride(0), 0)
        gray, *_ = nodes_image.SmartResize.execute(
            image[:1, :32, :32, :1], {"mode": "scale", "factor": .5}, "1", "lanczos", True).result
        self.assertEqual(gray.shape, (1, 16, 16, 1))

    def test_audio_mix_and_clip_layout(self):
        mono = torch.full((1, 32), .5)
        stereo = torch.stack([torch.ones(32), torch.zeros(32)])
        mixed = media.mix([(mono, 24000), (stereo, 48000)])
        self.assertEqual(mixed.shape, (2, 64))
        torch.testing.assert_close(mixed[0, :32], torch.ones(32))
        torch.testing.assert_close(mixed[1], torch.full((64,), 1 / 3))
        clips = nodes_files.media_files([{"waveform": stereo, "sample_rate": 48000}])
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0][1][0].shape, (2, 32))

    def test_grid_converts_only_after_layout(self):
        red = torch.tensor([1., 0., 0., 0.]).expand(2, 4, 6, 4)
        gray = torch.full((1, 4, 6, 1), .5)
        items = DataTree({(0,): [red, None, gray]})
        layout = grid.layout_sheet

        def place(*args, **kwargs):
            convert.assert_not_called()
            return layout(*args, **kwargs)

        with patch.object(grid, "to_pil", wraps=grid.to_pil) as convert, patch.object(grid, "layout_sheet", place):
            sheet = grid.build_grid(items, columns=2, gap=0)
        self.assertEqual(convert.call_count, 3)
        self.assertEqual(sheet.size, (12, 8))
        self.assertEqual([sheet.getpixel(p) for p in [(0, 0), (6, 0), (0, 4), (6, 4)]],
                         [(255, 0, 0), (255, 0, 0), (255, 255, 255), (128, 128, 128)])

    def test_directory_order_and_orientation(self):
        with tempfile.TemporaryDirectory() as d, patch.object(folder_paths, "get_input_directory", return_value=d):
            folder = Path(d) / "take 1"
            folder.mkdir()
            exif = Image.Exif()
            exif[274] = 6  # clockwise
            image = Image.new("RGBA", (12, 8))
            image.putpixel((0, 0), (255, 0, 0, 127))
            path = folder / "frame10.PNG"
            image.save(path, exif=exif)
            (folder / "frame2.mp4").touch()
            (folder / "frame1.txt").touch()
            with patch.object(load_media, "short_path", wraps=nodes_files.short_path) as shorten:
                groups = load_media.tree_of(d)
                self.assertEqual(shorten.call_count, 1)
            self.assertEqual(groups, [{"name": "take 1", "files": ["take 1/frame2.mp4", "take 1/frame10.PNG"]}])
            loaded = nodes_files.load_image(str(path))
            self.assertEqual(loaded.shape, (1, 12, 8, 3))
            self.assertEqual(loaded[0, 0, -1].tolist(), [1., 0., 0.])
            with Image.open(io.BytesIO(load_media.thumbnail(str(path), 32))) as thumb:
                self.assertEqual(thumb.size, (8, 12))

    def test_unsigned_pcm_preserves_stereo_and_silence(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "stereo.wav")
            with wave.open(path, "wb") as stream:
                stream.setparams((2, 1, 8000, 3, "NONE", "NONE"))
                stream.writeframes(bytes([0, 255, 128, 128, 255, 0]))
            audio = nodes_files.load_audio(path)
        self.assertEqual(audio["sample_rate"], 8000)
        self.assertEqual(audio["waveform"].tolist(), [[[-1., 0., 127 / 128], [127 / 128, 0., -1.]]])

    def test_repeated_names_keep_existing_files_and_png_metadata(self):
        meta = {"prompt": {"1": {"class_type": "Test"}}, "workflow": {"nodes": []}}
        with tempfile.TemporaryDirectory() as d, patch.object(folder_paths, "get_output_directory", return_value=d):
            folder = Path(d) / "out"
            folder.mkdir()
            (folder / "same.png").write_bytes(b"existing")
            (folder / "same_4.png").touch()
            with patch.object(nodes_files, "_metadata", return_value=meta), \
                    patch.object(nodes_files, "_png_info", wraps=nodes_files._png_info) as info:
                saved = nodes_files.SaveByPath.execute(
                    tree=[torch.rand(5, 6, 6, 3)], filename_prefix=["out"], layout=["subfolders"],
                    names=["same", "same_3", "same", "same", "same_2"])
            info.assert_called_once_with(meta)
            files = [Path(p) for p in saved.result[0].flat()]
            self.assertEqual([p.stem for p in files], ["same_2", "same_3", "same_5", "same_6", "same_2_2"])
            self.assertEqual((folder / "same.png").read_bytes(), b"existing")
            for path in files:
                with Image.open(path) as image:
                    self.assertEqual({k: json.loads(image.info[k]) for k in meta}, meta)


if __name__ == "__main__":
    unittest.main()
