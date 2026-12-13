"""Compare viewer and file frame selection. Run with the ComfyUI folder as argument."""

import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True
    torch.set_num_threads(2)

import folder_paths
from comfy_api.latest import InputImpl, Types

from arbor import media, nodes_image
from arbor.tree import DataTree


def slides(**sockets):
    return nodes_image.ImageSlider.execute(images=sockets).ui["arbor_slider"][0]["slides"]


class Compare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = patch.object(folder_paths, "get_temp_directory", return_value=tmp.name)
        folder.start()
        self.addCleanup(folder.stop)

    def test_limit_counts_frames_without_materializing_the_rest(self):
        batch = torch.ones(1, 2, 4, 3).expand(100000, -1, -1, -1)
        with patch.object(nodes_image, "_slide", wraps=nodes_image._slide) as encode:
            pages = slides(first=batch, unused=[torch.zeros(2, 4, 4, 3)])
        self.assertEqual(len(pages), 64)
        self.assertEqual(pages[-1]["label"], "first · 64/100000")
        self.assertEqual(encode.call_count, 1)

    def test_duplicate_references_do_not_merge_labels_or_cache_across_runs(self):
        image = torch.rand(2, 8, 8, 3)
        clip = InputImpl.VideoFromComponents(Types.VideoComponents(images=image, frame_rate=Fraction(24)))
        tree = DataTree({(0,): [image, clip], (1,): [image, clip]}, {(0,): "A", (1,): "B"})
        pages = slides(inputs=[tree])
        self.assertEqual([p["group"] for p in pages], ["A"] * 3 + ["B"] * 3)
        files = [p["filename"] for p in pages]
        self.assertEqual(files[:3], files[3:])
        self.assertEqual(len(set(files)), 3)
        self.assertNotEqual(slides(inputs=image)[0]["filename"], files[0])

    def test_audio_bins_and_streamed_flac(self):
        samples = torch.linspace(-.9, .8, 140093)
        audio = torch.stack((samples, samples.flip(0)))
        mono = audio.abs().amax(0)
        edges = torch.linspace(0, len(samples), 481).long().tolist()
        peaks = [float(mono[a:b].max()) for a, b in zip(edges, edges[1:])]
        self.assertEqual(media.peaks(audio), [round(p / max(peaks), 3) for p in peaks])
        self.assertEqual(media.peaks(torch.zeros(2, 5)), [0.] * 5)
        self.assertEqual(media.peaks(torch.empty(1, 0)), [])
        page, = slides(sound={"waveform": audio, "sample_rate": 44100})
        with av.open(str(self.root / page["subfolder"] / page["filename"])) as f:
            decoded = torch.cat([torch.from_numpy(a.to_ndarray()).reshape(-1, 2).T for a in f.decode(audio=0)], 1)
        torch.testing.assert_close(decoded.float() / 32768, audio, atol=1/32768, rtol=0)

    def test_preview_and_grid_audio_cross_chunk_boundaries(self):
        samples = torch.sin(torch.arange(48000 * 4) * .02).repeat(1, 2, 1)
        audio = {"waveform": samples, "sample_rate": 48000}
        frames = torch.rand(72, 32, 32, 3)
        clip = InputImpl.VideoFromComponents(Types.VideoComponents(
            images=frames, audio=audio, frame_rate=Fraction(24)))
        page, = slides(clip=clip)
        grid, = nodes_image.VideoGrid.execute([clip], "fit", 32, 0, 8, "dark", False, 24, "mix").result
        for path in (str(self.root / page["subfolder"] / page["filename"]), grid.get_stream_source()):
            with av.open(path) as f:
                self.assertEqual(f.streams.video[0].frames, 72)
                self.assertAlmostEqual(float(f.streams.audio[0].time_base * f.streams.audio[0].duration), 3., places=2)
                decoded = torch.cat([torch.from_numpy(a.to_ndarray()) for a in f.decode(audio=0)], 1)
                self.assertGreaterEqual(decoded.shape[1], 3 * 48000)
                for boundary in (65536, 131072):
                    self.assertGreater(float(decoded[:, boundary - 64:boundary + 64].abs().mean()), .05)

    def test_file_info_and_sparse_pick(self):
        path = str(self.root / "odd_alignment.mp4")
        clip = InputImpl.VideoFromComponents(Types.VideoComponents(
            images=torch.rand(13, 30, 50, 3), frame_rate=Fraction(24)))
        media.write_view_mp4(clip, path)
        video = InputImpl.VideoFromFile(path)
        with patch.object(av, "open", wraps=av.open) as op:
            data = media.video_info(video)
        self.assertEqual(op.call_count, 1)
        self.assertEqual((data["w"], data["h"], data["frames"], data["fps"]), (50, 30, 13, 24))
        expected = video.get_components().images
        for spec in ("0", "2, 0, 2", "0, -1", "::-3", "2-4"):
            chosen = nodes_image.parse_indices(spec, len(expected))
            actual, count = nodes_image.BatchPick.execute(video, spec).result
            self.assertEqual(count, len(chosen))
            torch.testing.assert_close(actual, expected[chosen], rtol=0, atol=0)
            self.assertEqual(actual.untyped_storage().nbytes(), actual.nbytes)
        with self.assertRaises(IndexError):
            nodes_image.BatchPick.execute(video, "100")

        # Verify the iterator actually stops, independently of wall-clock speed.
        decode = getattr(video, "_decode_frames", None)
        if decode is not None:
            def counted(*args, **kwargs):
                for frame in decode(*args, **kwargs):
                    seen.append(1)
                    yield frame

            with patch.object(video, "_decode_frames", counted):
                for spec, reads in (("0-2", 3), ("2-0", 3), ("0:3", 3), ("2, 0, 2", 3),
                                    ("0; -2", 13), ("-3:", 13), ("::3", 13)):
                    seen = []
                    selected = nodes_image._pick_file(video, spec)
                    self.assertEqual(len(seen), reads, spec)
                    torch.testing.assert_close(selected, expected[nodes_image.parse_indices(spec, 13)], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
