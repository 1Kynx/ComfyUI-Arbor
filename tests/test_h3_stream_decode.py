r"""CPU tests for H3 streaming decode, using only small synthetic grayscale frames.

    python_embeded\python.exe tests\test_h3_stream_decode.py <path-to-ComfyUI>
"""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__" and len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, sys.argv.pop(1))

from comfy.cli_args import args
args.cpu = True

import av
import folder_paths
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from comfy.model_management import InterruptProcessingException
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import InputImpl, Types
from comfy_extras.nodes_minimax_h3 import temporal_shape
from comfy_extras.nodes_video import CreateVideo

from arbor.media import h3_frame_start
from arbor.nodes_h3_decode import HAS_CHROMA, H3StreamDecode, _mt_blocks, _native_mt


def latent(length, joint=False):
    frames, t, a = temporal_shape(length)
    assert frames == length
    video = torch.arange(t, dtype=torch.float32).view(1, 1, t, 1, 1).expand(1, 24, t, 2, 2)
    if joint:
        # A silent, synthetic latent exercises AV unpacking without an audio decoder.
        return {"samples": NestedTensor((video, torch.zeros(1, 32, 2, a)))}
    return {"samples": video}


class RampVAE:
    """Make every overlapping frame agree, and catch pixels kept alive through a view."""

    def __init__(self, fail_on_second=None):
        self.windows = []
        self.previous = None
        self.fail_on_second = fail_on_second

    def check_released(self):
        if self.previous is not None:
            tensor, storage = self.previous
            if tensor() is not None or not storage.expired():
                raise AssertionError("Previous decoded window is still resident")

    def decode(self, video):
        self.check_released()
        if self.windows and self.fail_on_second:
            raise self.fail_on_second("simulated VAE interruption")
        b, c, t, h, w = video.shape
        first = int(video[0, 0, 0, 0, 0])
        assert (b, c) == (1, 24) and t % 5 == 2 and first % 5 == 0
        start, length = h3_frame_start(first), h3_frame_start(t)
        self.windows.append((start, length))
        ramp = ((torch.arange(start, start + length) % 16) * 12 + 30).float() / 255
        # Match the planar layout of the native H3 VAE before moving channels to the end.
        planes = ramp.view(1, 1, length, 1, 1).expand(1, 3, length, h * 16, w * 16).clone()
        pixels = planes.movedim(1, -1)
        self.previous = weakref.ref(pixels), StorageWeakRef(pixels.untyped_storage())
        return pixels


def execute(samples, vae, window=39):
    video, = H3StreamDecode.execute(samples=samples, vae=[vae],
                                   decode_frames=[window], crf=[18]).result
    return video


class StreamDecodeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        directory = patch.object(folder_paths, "get_temp_directory", return_value=temp.name)
        directory.start()
        self.addCleanup(directory.stop)

    def check_file(self, path, length):
        count = 0
        with av.open(str(path)) as container:
            self.assertEqual(len(container.streams.video), 1)
            self.assertEqual(len(container.streams.audio), 0)
            stream = container.streams.video[0]
            self.assertEqual(stream.average_rate, 24)
            for i, frame in enumerate(container.decode(stream)):
                self.assertEqual(frame.pts * frame.time_base * 24, i)
                # A dropped or repeated frame produces a jump larger than H.264 rounding.
                value = frame.to_ndarray(format="rgb24").mean()
                self.assertAlmostEqual(value, (i % 16) * 12 + 30, delta=5, msg=f"frame {i}")
                count += 1
        self.assertEqual(count, length)

    @torch.inference_mode()
    def test_long_av_bounded_decode_and_file_save(self):
        vae = RampVAE()
        video = execute([latent(1450, joint=True)], vae)
        vae.check_released()
        self.assertIsInstance(video, InputImpl.VideoFromFile)
        self.assertEqual(video.get_dimensions(), (32, 32))
        self.assertEqual(vae.windows, [(34 * i, 39) for i in range(42)] + [(1428, 22)])
        temp = Path(video.get_stream_source())
        self.assertTrue(temp.is_relative_to(self.root))
        self.check_file(temp, 1450)
        saved = self.root / "saved.mp4"
        # Native SaveVideo uses these arguments. Never materialize the clip as IMAGE.
        with patch.object(video, "get_components", side_effect=AssertionError("full video decoded")):
            video.save_to(str(saved), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
        self.check_file(saved, 1450)

    def test_video_only_and_short_windows(self):
        for length, window, expected in ((5, 39, [(0, 5)]), (22, 39, [(0, 22)]),
                                         (39, 39, [(0, 39)]), (56, 39, [(0, 39), (34, 22)]),
                                         (56, 22, [(0, 22), (17, 22), (34, 22)])):
            with self.subTest(length=length, window=window):
                vae = RampVAE()
                video = execute([latent(length)], vae, window)
                vae.check_released()
                self.assertEqual(vae.windows, expected)
                self.check_file(video.get_stream_source(), length)

    def test_expanded_decoder_views_are_not_modified(self):
        class SharedVAE:
            def decode(self, video):
                length = h3_frame_start(video.shape[2])
                return torch.full((1, 1, 1, 1, 1), 0.5).expand(1, length, 32, 32, 3)

        clip = execute([latent(90)], SharedVAE())
        with av.open(clip.get_stream_source()) as container:
            self.assertEqual(container.streams.video[0].frames, 90)

    def test_native_path_respects_patched_decoders(self):
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from comfy.sd import VAE

        vae = VAE.__new__(VAE)
        vae.first_stage_model = MiniMaxH3VideoVAE(encoder=False, decoder=False)
        vae.process_output = lambda image: image
        self.assertTrue(_native_mt(vae))
        for obj, attr in ((vae, "decode"), (vae.first_stage_model, "decode"),
                          (vae.first_stage_model, "decode_temporal"), (vae, "process_output")):
            with self.subTest(attr=attr), patch.object(obj, attr, lambda image: image + 1):
                self.assertFalse(_native_mt(vae))

    @torch.inference_mode()
    def test_mt_blends_before_clipping_across_block_boundaries(self):
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

        model = MiniMaxH3VideoVAE(encoder=False, decoder=False)
        # Use the real temporal planner, blend and normalization. Only replace
        # the expensive transformer with deliberately different overlap pixels.
        model._adaptive_decode = lambda z: z[:, :3].repeat_interleave(4, dim=2) * 0.1 + torch.linspace(
            -6, 6, 28).view(1, 1, 28, 1, 1)
        video = latent(90)["samples"]
        expected = model.decode(video, output_buffer=torch.empty(1, 3, 90, 2, 2))[0].movedim(0, -1)
        vae = SimpleNamespace(first_stage_model=model, device=torch.device("cpu"), vae_dtype=torch.float32,
                              patcher=None, disable_offload=False, throw_exception_if_invalid=lambda: None,
                              memory_used_decode=lambda *args: 0, vae_output_dtype=lambda: torch.float32)
        with patch("comfy.model_management.load_models_gpu"):
            for stride in (5, 10, 15, 35):
                with self.subTest(stride=stride):
                    actual = torch.cat(list(_mt_blocks(video, vae, stride)))
                    self.assertTrue(torch.equal(actual, expected))

    def test_native_video_settings_and_playback_rate(self):
        widgets = [i for i in H3StreamDecode.define_schema().inputs if i.id not in ("samples", "vae", "audio")]
        self.assertEqual([i.id for i in widgets if not i.advanced], ["decode_frames", "fps"])
        self.assertEqual([i.id for i in widgets if i.advanced],
                         ["bit_depth", "color_space", "chroma_subsampling", "codec", "crf"])
        source = latent(56)
        # A non-integral frame rate must change timestamps without duplicating frames.
        for depth, color, chroma, fmt in (("auto", "sRGB", "auto", "yuv420p"),
                                          (10, "sRGB", "444", "yuv444p10le"),
                                          ("auto", "HDR PQ", "420", "yuv420p10le")):
            if not HAS_CHROMA and chroma == "444":
                continue
            with self.subTest(depth=depth, color=color):
                settings = dict(fps=23.976, bit_depth=depth, color_space=color, chroma_subsampling=chroma)
                streamed, = H3StreamDecode.execute(samples=[source], vae=[RampVAE()],
                    **{k: [v] for k, v in settings.items()}).result
                if not HAS_CHROMA:
                    settings.pop("chroma_subsampling")
                native, = CreateVideo.execute(images=RampVAE().decode(source["samples"])[0], **settings).result
                saved = self.root / "native.mp4"
                native.save_to(str(saved), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)

                def packets(path):
                    with av.open(str(path)) as container:
                        stream = container.streams.video[0]
                        self.assertEqual(stream.average_rate, Fraction(23976, 1000))
                        self.assertEqual(stream.frames, 56)
                        self.assertEqual(stream.pix_fmt, fmt)
                        return [(packet.pts, bytes(packet)) for packet in container.demux(stream) if packet.size]

                self.assertEqual(packets(saved), packets(streamed.get_stream_source()))

    def test_silent_audio_track_survives_native_save(self):
        for channels in (1, 2):
            with self.subTest(channels=channels):
                track = {"waveform": torch.zeros(1, channels, 48000), "sample_rate": 48000}
                clip, = H3StreamDecode.execute(samples=[latent(22, joint=True)], vae=[RampVAE()],
                                                audio=[track]).result
                saved = self.root / "track.mp4"
                clip.save_to(str(saved), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
                with av.open(str(saved)) as container:
                    self.assertEqual(container.streams.video[0].frames, 22)
                    audio, = container.streams.audio
                    self.assertEqual(audio.channels, channels)
                    self.assertEqual(audio.sample_rate, 48000)
                    self.assertAlmostEqual(float(audio.duration * audio.time_base), 22 / 24, delta=1024 / 48000)

    def test_bad_audio_fails_before_decode(self):
        for samples, rate in ((0, 48000), (100, 0)):
            vae = RampVAE()
            track = {"waveform": torch.zeros(1, 2, samples), "sample_rate": rate}
            with self.assertRaises(ValueError):
                H3StreamDecode.execute(samples=[latent(22)], vae=[vae], audio=[track])
            self.assertEqual(vae.windows, [])

    def test_invalid_fps_or_crf_does_not_start_decode(self):
        for settings in (dict(fps=[0]), dict(fps=[float("nan")]), dict(fps=[121]), dict(crf=[52])):
            vae = RampVAE()
            with self.assertRaises(ValueError):
                H3StreamDecode.execute(samples=[latent(39)], vae=[vae], **settings)
            self.assertEqual(vae.windows, [])

    def test_failure_and_cancellation_remove_temporary_file(self):
        for error in (RuntimeError, InterruptProcessingException):
            with self.subTest(error=error):
                vae = RampVAE(fail_on_second=error)
                with self.assertRaises(error):
                    execute([latent(124)], vae)
                self.assertEqual(vae.windows, [(0, 39)])
                self.assertFalse(any(p.is_file() for p in self.root.rglob("*")))

    def test_reject_unmerged_or_invalid_input_before_decode(self):
        good = latent(39)
        for samples in ([good, good], [{"samples": torch.zeros(1, 4, 2, 2)}],
                        [{"samples": torch.zeros(2, 24, 12, 2, 2)}],
                        [{"samples": torch.zeros(1, 24, 11, 2, 2)}],
                        [{"samples": torch.zeros(1, 16, 12, 2, 2)}]):
            with self.subTest(count=len(samples), shape=samples[0]["samples"].shape):
                vae = RampVAE()
                with self.assertRaises(ValueError):
                    execute(samples, vae)
                self.assertEqual(vae.windows, [])
                self.assertFalse(any(p.is_file() for p in self.root.rglob("*")))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
