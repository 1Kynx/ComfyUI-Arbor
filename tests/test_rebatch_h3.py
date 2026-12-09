r"""CPU regression tests for H3 Rebatch. No model weights needed.

    python_embeded\python.exe tests\test_rebatch_h3.py <path-to-ComfyUI>
"""

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__" and len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, sys.argv.pop(1))

from comfy.cli_args import args
args.cpu = True

import torch
import execution
from comfy.context_windows import create_weights_pyramid
from comfy.model_base import MiniMaxH3
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import _io
from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, temporal_shape, video_latent_t

from arbor.nodes_rebatch import Rebatch


def split(value, size=124, overlap=39):
    parts, = Rebatch.execute(media=[value], context_length=[size], context_overlap=[overlap]).result
    return parts


def join(edited, size=124, overlap=39, blend=True):
    batches, = Rebatch.execute(media=edited, context_length=[size],
                               context_overlap=[overlap], blend=[blend]).result
    merged, = batches
    return merged


def execute(node, inputs):
    """Run Comfy's actual list mapping and dynamic input handling."""
    _, _, data = _io.get_finalized_class_inputs(node.INPUT_TYPES(), inputs)
    data["hidden_inputs"] = {}
    outputs, _, _, _ = asyncio.run(execution.get_output_data("test", "1", node, inputs, v3_data=data))
    return outputs


def images(length):
    return torch.arange(length, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)


def av(length):
    _, v, a = temporal_shape(length)
    video = torch.arange(v, dtype=torch.float32).view(1, 1, v, 1, 1).expand(2, 24, v, 2, 2)
    audio = torch.arange(a, dtype=torch.float32).view(1, 1, 1, a).expand(2, 32, 2, a)
    masks = NestedTensor((video[:, :1, :, :1, :1] / v, audio[:, :1, :1] / a))
    return dict(samples=NestedTensor((video, audio)), noise_mask=masks, batch_index=[3, 9])


def native_windows(length, size, overlap):
    """Use native H3 parameter conversion and absolute audio mapping, with a short tail."""
    _, v, a = temporal_shape(length)
    patcher = SimpleNamespace(clone=lambda: SimpleNamespace(model_options={}, add_wrapper_with_key=lambda *a: None))
    patched, = MiniMaxH3ContextWindowsNode.execute(patcher, size, overlap, "pyramid", False).result
    handler = patched.model_options["context_handler"]
    model = MiniMaxH3.__new__(MiniMaxH3)
    starts = model._latent_pixel_starts(v)
    stride = handler.context_length - handler.context_overlap
    for start in range(0, v, stride):
        indices = list(range(start, min(start + handler.context_length, v)))
        _, audio = model.map_context_window_to_modalities(indices, [(2, 24, v, 2, 2), (2, 32, 2, a)], 2)
        # IMAGE uses the original frame count, including an unaligned last frame.
        yield (slice(starts[indices[0]], min(length, starts[indices[-1] + 1])),
               slice(indices[0], indices[-1] + 1), slice(audio[0], audio[-1] + 1))
        if indices[-1] == v - 1:
            break


def expected_offsets(spans, blend):
    """Every processed window adds its one-based index. Calculate the resulting
    offsets with one global weighted sum or an earliest-wins argmax."""
    weights = torch.zeros(len(spans), spans[-1].stop, dtype=torch.float64)
    for row, span in zip(weights, spans, strict=True):
        row[span] = torch.tensor(create_weights_pyramid(span.stop - span.start))
    if not blend:
        return (weights.argmax(0) + 1).float()
    offsets = torch.arange(1, len(spans) + 1, dtype=weights.dtype)
    return (offsets @ weights / weights.sum(0)).float()


class H3RebatchTests(unittest.TestCase):
    def test_one_split_feeds_both_sampler_paths(self):
        # A long AV latent paired with short references would be sampled in full
        # once per reference. Check the actual sampler inputs after list mapping.
        import nodes
        from comfy_extras import nodes_custom_sampler as sampler
        from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
        from arbor.nodes_sampling import framed_like

        calls = []

        def sample(guider, noise, latent, *args, **kwargs):
            ref, = guider.original_conds["positive"][0]["minimax_refs"]
            video, _ = latent.unbind()
            calls.append((ref["latent_t"], video.shape[2], framed_like(ref, *video.shape[2:])))
            return latent

        def decode(video):
            length = MiniMaxH3._latent_pixel_starts(video.shape[2])[-1]
            return torch.zeros(1, length, 2, 2, 3)

        vae = SimpleNamespace(decode=decode, encode=lambda x: torch.zeros(1, 24, video_latent_t(len(x)), 2, 2))
        clip = SimpleNamespace(tokenize=lambda *a, **k: None,
                               encode_from_tokens_scheduled=lambda _: [[torch.zeros(1), {}]])
        model = SimpleNamespace(model_options={}, is_dynamic=lambda: False)
        noise = SimpleNamespace(seed=1, generate_noise=lambda _: None)
        for n, expected in ((124, [37]), (141, [37, 7]), (243, [37, 37]), (362, [37, 37, 37])):
            with self.subTest(frames=n):
                calls.clear()
                source = EmptyMiniMaxH3LatentAV.execute(32, 32, n).result[0]
                parts, = execute(Rebatch, {"media": [source], "context_length": [124], "context_overlap": [5]})
                refs, = execute(nodes.VAEDecode(), {"samples": parts, "vae": [vae]})
                conditions, _ = execute(MiniMaxH3ReferenceToVideo, {
                    "clip": [clip], "vae": [vae], "prompt": ["<Video 1>"], "width": [32], "height": [32],
                    "ref_image_size": ["match"], "ref_videos.ref_video_0": refs, "length": [124],
                })
                guiders, = execute(sampler.BasicGuider, {"model": [model], "conditioning": conditions})
                with patch.object(sampler.Guider_Basic, "sample", sample), \
                        patch.object(sampler.latent_preview, "prepare_callback", return_value=None):
                    outputs, _ = execute(sampler.SamplerCustomAdvanced, {
                        "guider": guiders, "latent_image": parts, "noise": [noise],
                        "sampler": [object()], "sigmas": [torch.tensor([1., 0.])],
                    })
                self.assertEqual(calls, [(t, t, True) for t in expected])
                decoded, = execute(nodes.VAEDecode(), {"samples": outputs, "vae": [vae]})
                merged, = execute(Rebatch, {"media": decoded, "context_length": [124],
                                            "context_overlap": [5], "blend": [True]})[0]
                self.assertEqual(len(merged), n)

    def test_image_short_tail_and_multi_window_fusion(self):
        for length, size, overlap in ((1, 124, 39), (5, 124, 39), (124, 124, 39), (125, 124, 5),
                                      (141, 124, 5), (243, 124, 39),
                                      (362, 124, 5), (310, 124, 107), (243, 120, 35), (243, 124, 141),
                                      (1440, 260, 22), (1450, 260, 22)):
            with self.subTest(length=length, size=size, overlap=overlap):
                source = images(length)
                parts = split(source, size, overlap)
                spans = [f for f, _, _ in native_windows(length, size, overlap)]
                if length == 1440:
                    self.assertEqual(list(map(len, parts)), [260] * 5 + [250])
                    torch.testing.assert_close(join([p.clone() for p in parts], size, overlap), source)
                for part, span in zip(parts, spans, strict=True):
                    self.assertTrue(torch.equal(part, source[span]))
                # Produce fresh tensors. No metadata can survive on this branch.
                edited = [part + i for i, part in enumerate(parts, 1)]
                for blend in (True, False):
                    offsets = expected_offsets(spans, blend)[:length]
                    expected = source + offsets[:, None, None, None]
                    torch.testing.assert_close(join(edited, size, overlap, blend), expected)
                self.assertTrue(torch.equal(source, images(length)))
                for i, (part, span) in enumerate(zip(edited, spans, strict=True), 1):
                    self.assertTrue(torch.equal(part, source[span] + i))

    def test_av_global_edges_masks_and_decoded_images(self):
        for length, size, overlap in ((124, 124, 39), (141, 124, 5), (243, 124, 39), (362, 124, 107),
                                      (1450, 124, 39), (1450, 260, 22)):
            with self.subTest(length=length, size=size, overlap=overlap):
                source = av(length)
                parts = split(source, size, overlap)
                windows = list(native_windows(length, size, overlap))
                for part, (_, v, a) in zip(parts, windows, strict=True):
                    self.assertEqual(part["batch_index"], [3, 9])
                    for key in ("samples", "noise_mask"):
                        video, audio = source[key].unbind()
                        x, y = part[key].unbind()
                        self.assertTrue(torch.equal(x, video[:, :, v]))
                        self.assertTrue(torch.equal(y, audio[..., a]))

                edited = [dict(samples=p["samples"] + i, noise_mask=p["noise_mask"], batch_index=[3, 9])
                          for i, p in enumerate(parts, 1)]
                for blend in (True, False):
                    merged = join(edited, size, overlap, blend)
                    self.assertEqual(merged["batch_index"], [3, 9])
                    video, audio = source["samples"].unbind()
                    x, y = merged["samples"].unbind()
                    offsets_v = expected_offsets([v for _, v, _ in windows], blend)
                    offsets_a = expected_offsets([a for _, _, a in windows], blend)
                    torch.testing.assert_close(x, video + offsets_v[None, None, :, None, None])
                    torch.testing.assert_close(y, audio + offsets_a)
                    for actual, expected in zip(merged["noise_mask"].unbind(), source["noise_mask"].unbind(), strict=True):
                        torch.testing.assert_close(actual, expected)

                decoded = images(length)
                torch.testing.assert_close(join([decoded[f].clone() for f, _, _ in windows], size, overlap), decoded)

    def test_shared_masks(self):
        source = av(243)
        masks = (torch.zeros(1, 1, 1, 2, 2), torch.ones(1, 1, 2, 1))
        source["noise_mask"] = NestedTensor(masks)
        parts = split(source)
        for item in [*parts, join(parts)]:
            for actual, expected in zip(item["noise_mask"].unbind(), masks, strict=True):
                self.assertTrue(torch.equal(actual, expected))

    def test_independent_first_audio_span_rounds_in_either_direction(self):
        # The first standalone encode can differ by one step from its global
        # extent. Check total duration and both ends, independent of seam policy.
        for length, size, delta in ((158, 124, 1), (277, 260, -1)):
            with self.subTest(length=length, size=size):
                originals = split(images(length), size, 5)
                parts = [av(len(piece)) for piece in originals]
                first, last = parts
                first_end = next(native_windows(length, size, 5))[2].stop
                self.assertEqual(first["samples"].unbind()[1].shape[-1], first_end + delta)
                merged = join(parts, size, 5)
                for key in ("samples", "noise_mask"):
                    head, tail = first[key].unbind()[1], last[key].unbind()[1]
                    output = merged[key].unbind()[1]
                    self.assertEqual(output.shape[-1], temporal_shape(length)[2])
                    torch.testing.assert_close(output[..., :5], head[..., :5])
                    torch.testing.assert_close(output[..., -5:], tail[..., -5:])

    def test_comfy_reference_to_video_list_mapping(self):
        # Feed the actual H3 node with lightweight encoder stand-ins. It trims
        # references, prepares tokenizer frames, builds conditioning and allocates AV.
        seen = []

        def tokenize(prompt, minimax_ref_items):
            video, = minimax_ref_items
            seen.append(video["data"][:, 0, 0, 0])
            return prompt

        clip = SimpleNamespace(tokenize=tokenize, encode_from_tokens_scheduled=lambda _: [[torch.zeros(1), {}]])
        vae = SimpleNamespace(encode=lambda frames: torch.zeros(1, 24, video_latent_t(len(frames)), 2, 2))
        source = images(1450).remainder(251) / 255
        parts, = execute(Rebatch, {"media": [source], "context_length": [260], "context_overlap": [22]})
        self.assertEqual(list(map(len, parts)), [260] * 6)
        torch.testing.assert_close(join([part.clone() for part in parts], 260, 22), source)
        conditions, latents = execute(MiniMaxH3ReferenceToVideo, {
            "clip": [clip], "vae": [vae], "prompt": ["<Video 1>"], "width": [32], "height": [32],
            "ref_image_size": ["match"], "ref_videos.ref_video_1": parts, "length": [260],
        })
        self.assertEqual(len(latents), 6)
        for i, (frames, part, latent) in enumerate(zip(seen, parts, latents, strict=True)):
            # Comfy's Lanczos resize passes through an 8-bit image.
            torch.testing.assert_close(frames, part[::12, 0, 0, 0], atol=1 / 255, rtol=0)
            video, audio = latent["samples"].unbind()
            self.assertEqual((video.shape[2], audio.shape[-1]), temporal_shape(len(part))[1:])
            ref, = conditions[i][0][1]["minimax_refs"]
            self.assertEqual(ref["latent_t"], video.shape[2])
            video.fill_(i + 1)
            audio.copy_(torch.arange(audio.shape[-1]) + 1000 * (i + 1))
        merged, = execute(Rebatch, {"media": latents, "context_length": [260],
                                    "context_overlap": [22], "blend": [True]})[0]
        video, audio = merged["samples"].unbind()
        self.assertEqual((video.shape[2], audio.shape[-1]), temporal_shape(len(source))[1:])
        self.assertEqual(video[0, 0, 0, 0, 0].item(), 1)
        self.assertEqual(video[0, 0, -1, 0, 0].item(), 6)
        # Native generation creates 433 audio steps for each 260-frame window.
        # The global timeline can assign 434. No rounding drift at the end.
        torch.testing.assert_close(audio[..., -20:], latents[-1]["samples"].unbind()[1][..., -20:])

    def test_invalid_chunk_lengths(self):
        for lengths in ((123, 124), (125, 124), (124, 22, 124), (124, 5), (124, 0), (124, 125)):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                join([images(n) for n in lengths], 124, 5)
        parts = split(av(243), 124, 5)
        video, audio = parts[1]["samples"].unbind()
        for streams in ((video[:, :, :-1], audio), (video, audio[..., :-10])):
            broken = dict(samples=NestedTensor(streams), batch_index=[3, 9])
            with self.assertRaises(ValueError):
                join([parts[0], broken], 124, 5)

    @torch.inference_mode()
    def test_merge_fresh_windows_without_split_metadata(self):
        source = images(240)
        # Reconstruct a processed list from a workflow saved with 124 / 39.
        processed = [source[:124] + 1, source[85:209] + 1, source[170:] + 1]
        torch.testing.assert_close(join(processed, 124, 39), source + 1)
        for n in (1, 5, 19, 122, 124):
            short, = split(source[:n])
            self.assertTrue(torch.equal(short, source[:n]))
            torch.testing.assert_close(join([short.clone()]), source[:n])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
