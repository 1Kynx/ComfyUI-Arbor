"""CPU tests for Region Redraw audio routing. Pass the ComfyUI directory to its embedded Python."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()

from arbor import nodes_region as region
from comfy.nested_tensor import NestedTensor


class RegionAudioTest(unittest.TestCase):
    def setUp(self):
        # A second of video and stereo audio. Mark the source frame / audio step so
        # every window can be checked against the original clock, including borrowed frames.
        self.images = (torch.arange(24) / 32).view(24, 1, 1, 1).expand(24, 48, 48, 3).clone()
        self.masks = torch.zeros(self.images.shape[:3])
        self.masks[4:, 16:32, 16:32] = 1
        self.latent = torch.arange(40, dtype=torch.float32).view(1, 1, 1, 40).expand(1, 32, 2, 40).clone()
        self.latent[:, :, 1] += 100
        self.audio = {"waveform": torch.linspace(-1., 1., 64000).reshape(1, 2, 32000), "sample_rate": 32000}
        self.audio_vae = SimpleNamespace(audio_sample_rate=32000, encode=Mock(return_value=self.latent))
        self.clips = []

    def render(self, node=region.H3RegionRedraw, **inputs):
        coder = SimpleNamespace(clip_length=17, vae_ratio_t=4, tokens_chunk_size=5, frame_pre_padding=3)
        clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
        params = dict(images=self.images, masks=self.masks, vae=SimpleNamespace(first_stage_model=coder),
                      model=None, clip=clip, sampler=None, sigmas=torch.tensor([1., 0.]), denoise=1.,
                      prompt="Repair the face.", seed=0, refine_size=64, context=2., max_size=48,
                      group_size=0, paste="mask", grow=0., feather=0., temporal_blend=0)

        def capture(model, vae, clips, *args, **kwargs):
            self.clips.extend(clips)
            return [item.pixels.clone() for item in clips]

        with patch.object(region, "redraw_batch", capture):
            return node.execute(**(params | inputs)).result

    def check_window(self, item, start, stop):
        frames = (item.pixels[:, 24, 24, 0].float() * 32).round().long()
        self.assertTrue(torch.equal(frames, torch.arange(start, stop)))
        first = round(start * 40 / 24)
        count = (stop - start) * 40 / 24
        # Rounding both absolute edges or rounding the duration can differ by one
        # step. The first step must never depend on the preceding window's length.
        self.assertLess(abs(item.audio.shape[-1] - count), 1)
        self.assertTrue(torch.equal(item.audio, self.latent[..., first:first + item.audio.shape[-1]]))

    def test_audio_controls_are_optional_on_both_nodes(self):
        for node in (region.H3RegionRedraw, region.H3RegionRun):
            widgets = {w.id: w for w in node.define_schema().inputs}
            start = list(widgets).index("subject_references") + 1
            self.assertEqual(list(widgets)[start:start + 2], ["audio", "audio_vae"])
            for name in ("audio", "audio_vae"):
                self.assertTrue(widgets[name].optional)

    def test_waveform_encoded_once_across_windows(self):
        with patch.object(region, "MAX_FRAMES", 8), patch.object(region, "CHUNK", 1):
            self.render(audio=self.audio, audio_vae=self.audio_vae)
        self.audio_vae.encode.assert_called_once()
        self.assertTrue(torch.equal(self.audio_vae.encode.call_args.args[0], self.audio["waveform"].movedim(1, -1)))
        self.assertEqual(len(self.clips), 3)
        for item, (start, stop) in zip(self.clips, [(4, 11), (11, 18), (18, 24)]):
            self.check_window(item, start, stop)

    def test_audio_and_av_latents_in_public_and_execution_nodes(self):
        video = torch.zeros(1, 24, 12, 4, 4)
        original = self.latent.clone()
        for node, source in ((region.H3RegionRedraw, self.latent),
                             (region.H3RegionRun, NestedTensor((video, self.latent)))):
            self.clips.clear()
            self.render(node, audio={"samples": source})
            self.assertEqual(len(self.clips), 1)
            self.check_window(self.clips[0], 4, 24)
            self.assertTrue(torch.equal(original, self.latent))

    def test_size_transition_uses_audio_of_locked_neighbours(self):
        self.masks.zero_()
        self.masks[:, 12:36, 12:36] = 1
        self.masks[8:16] = 0
        self.masks[8:16, 16:32, 16:32] = 1
        self.render(max_size=16, temporal_blend=2, audio={"samples": self.latent})
        # Frames 8..15 qualify. Two graded frames plus two locked neighbours
        # on each side must all hear the corresponding original audio.
        self.assertEqual(len(self.clips), 1)
        self.check_window(self.clips[0], 4, 20)

    def test_subjects_and_ordinary_tracks_share_the_source_audio(self):
        # Distinct start times identify each crop regardless of processing order.
        first, second, other = (torch.zeros_like(self.masks) for _ in range(3))
        first[4:, 3:19, 3:19] = 1
        second[2:, 4:16, 29:41] = 1
        other[7:, 29:43, 16:30] = 1
        self.render(masks=other, subject_masks={"subject_mask_2": second, "subject_mask_1": first},
                    audio=self.audio, audio_vae=self.audio_vae, group_size=64)
        self.audio_vae.encode.assert_called_once()
        self.assertEqual(len(self.clips), 3)
        by_start = {round(float(item.pixels[0, 24, 24, 0]) * 32): item for item in self.clips}
        for start in (2, 4, 7):
            self.check_window(by_start[start], start, 24)

    def test_ordinary_tracks_separate_and_grouped(self):
        # Two faces appear two frames apart. A shared crop starts on the
        # earlier face and must carry the original track only once.
        self.masks.zero_()
        self.masks[4:, 16:28, 8:20] = 1
        self.masks[6:, 16:28, 26:38] = 1
        self.render(audio={"samples": self.latent}, group_size=0, context=3.)
        self.assertEqual(len(self.clips), 2)
        for item, start in zip(sorted(self.clips, key=lambda clip: -len(clip.pixels)), (4, 6)):
            self.check_window(item, start, 24)
        self.clips.clear()
        self.render(audio={"samples": self.latent}, group_size=64, context=3.)
        self.assertEqual(len(self.clips), 1)
        self.check_window(self.clips[0], 4, 24)

    def test_unconnected_audio_and_skipped_redraw(self):
        self.render()
        self.assertEqual(len(self.clips), 1)
        self.assertIsNone(self.clips[0].audio)
        self.clips.clear()
        self.render(audio=self.audio, audio_vae=self.audio_vae, denoise=0.)
        self.audio_vae.encode.assert_not_called()
        self.assertFalse(self.clips)

    def test_rejects_missing_encoder_and_non_h3_audio_before_sampling(self):
        for source in (self.audio, {"samples": torch.zeros(1, 24, 7, 4, 4)},
                       {"samples": torch.zeros(1, 16, 2, 40)}, {"samples": torch.zeros(1, 32, 2, 0)}):
            with self.subTest(keys=list(source)), self.assertRaises(ValueError):
                self.render(audio=source)
        self.assertFalse(self.clips)

    def test_long_track_chunks_are_aligned_once_in_source_time(self):
        # Encode a 60-second ruler. Every 800 input samples identify their own H3 step.
        steps = torch.arange(2400, dtype=torch.float32)
        wave = steps.repeat_interleave(800).view(1, 1, -1)
        def encode(w):
            self.assertEqual(w.shape[2], 2)
            self.assertLessEqual(w.shape[1], 14 * 32000)
            return w[:, ::800].movedim(1, 2)[:, None].expand(-1, 32, -1, -1)
        vae = SimpleNamespace(encode=Mock(side_effect=encode), audio_sample_rate=32000)
        z, _ = region.prepare_dialogue({"waveform": wave, "sample_rate": 32000}, vae, 1440)
        self.assertEqual(vae.encode.call_count, 5)
        self.assertTrue(torch.equal(z[0, 0, 0], steps))
        for start in range(0, 1316, 119):
            block = region.dialogue_window(z, start, 124)
            self.assertTrue(torch.equal(block[0, 0, 1], steps[round(start*40/24):round((start+124)*40/24)]))

    def test_sampler_receives_clean_matching_audio_and_silent_padding(self):
        from comfy_extras import nodes_custom_sampler
        coder = SimpleNamespace(clip_length=17, vae_ratio_t=4, tokens_chunk_size=5, frame_pre_padding=3)
        vae = SimpleNamespace(first_stage_model=coder, encode=lambda x: torch.zeros(1, 24, 2, 2, 2),
                              decode=lambda z: torch.zeros(5, 32, 32, 3))
        cond = []
        clips = [region.Clip(torch.zeros(5, 32, 32, 3), torch.ones(5, 32, 32, dtype=torch.bool),
                             cond, 9, audio=a) for a in (self.latent[..., :9], self.latent[..., 20:24], None)]
        captured = []
        def sample(noise, latent, sampler, sigmas, **kwargs):
            video_mask, audio_mask = kwargs["denoise_mask"].unbind()
            self.assertEqual(audio_mask.count_nonzero(), 0)
            self.assertTrue(video_mask.any())
            captured.append(latent.unbind()[1])
            return latent
        guider = SimpleNamespace(set_conds=lambda _: None, sample=sample)
        with patch.object(nodes_custom_sampler, "Guider_Basic", return_value=guider):
            region.redraw_batch(None, vae, clips, None, torch.tensor([1., 0.]))
        self.assertEqual(len(captured), 3)
        self.assertTrue(torch.equal(captured[0], self.latent[..., :8]))
        self.assertTrue(torch.equal(captured[1][..., :4], self.latent[..., 20:24]))
        self.assertFalse(captured[1][..., 4:].any())
        self.assertFalse(captured[2].any())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(argv=[sys.argv[0]])
