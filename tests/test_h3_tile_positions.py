"""Check tile coordinates with ComfyUI's H3 layout on CPU, without model weights.

Run with the embedded Python and the ComfyUI directory as the sole argument.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))

from comfy.cli_args import args
args.cpu = True

from arbor import nodes_sampling as tiles
from comfy.ldm.minimax.model import PackedLayout
from comfy.utils import pack_latents, unpack_latents


def collect(wrapper, video, audio, text, payload):
    """Identify each tile from its source pixels, independently of the order of model calls."""
    x, shapes = pack_latents([video, audio])
    original = x.clone()
    result = {}

    def apply(z, timestep, *, latent_shapes, c_crossattn, minimax_payload, **kwargs):
        v, a = unpack_latents(z, latent_shapes)
        y, x = divmod(int(v[0, 0, 0, 0, 0]), video.shape[-1])
        box = (y, y + v.shape[-2], x, x + v.shape[-1])
        if v.shape[-2:] != video.shape[-2:]:
            # A model wrapper can use these bounds to crop a full-frame HD prefix.
            torch.testing.assert_close(kwargs["transformer_options"]["arbor_h3_tile"], box)
        torch.testing.assert_close(a, audio)
        result[box] = (c_crossattn, minimax_payload)
        return z

    conds = {"latent_shapes": shapes, "c_crossattn": text, "minimax_payload": payload}
    out = wrapper(apply, {"input": x, "timestep": torch.tensor([.5]), "c": conds})
    torch.testing.assert_close(out, original)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    return result


def pixels(t, h, w):
    return torch.arange(h * w, dtype=torch.float32).view(1, 1, 1, h, w).expand(1, 24, t, h, w).clone()


def picture(h, w):
    return {"kind": "image", "latent": pixels(1, h, w), "latent_h": h, "latent_w": w}


class TileCoordinates(unittest.TestCase):
    def test_upscaled_av_keeps_whole_pictures_and_prompt_in_every_tile(self):
        t, h, w = 7, 16, 24
        video, audio = pixels(t, h, w), torch.ones(1, 32, 2, 37)
        # A picture the size of the target is still an independent reference.
        refs = [picture(8, 12), picture(h, w)]
        tags = torch.tensor([1] * 3 + [0] * 26 + [1] * 2 + [0] * 98 + [1] * 5)
        text = torch.arange(len(tags), dtype=torch.float32).view(1, -1, 1)
        full = PackedLayout(len(tags), t, h, w, 37, refs=refs)
        payload = {"refs": refs, "text_token_tags": tags, "layout": full,
                   "cond_video_latents": [r["latent"] for r in refs]}
        wrapper = tiles.make_wrapper(2, 2, 4, 4, sparse_auto=True)
        got = collect(wrapper, video, audio, text, payload)
        self.assertEqual(len(got), 4)
        for (y, bottom, x, right), (embeds, tile) in got.items():
            self.assertIs(embeds, text)
            self.assertIs(tile["text_token_tags"], tags)
            for ref, latent in zip(refs, tile["cond_video_latents"], strict=True):
                self.assertIs(latent, ref["latent"])
            layout = tile["layout"]
            for (a, b, kind), (i, j, name) in zip(full.segments, layout.segments, strict=True):
                self.assertEqual(kind, name)
                expected = full.position_ids[a:b]
                if kind == "video":
                    expected = expected.view(t, h//2, w//2, 3)[:, y//2:bottom//2, x//2:right//2]
                torch.testing.assert_close(layout.position_ids[i:j], expected.reshape(-1, 3))

    def test_auto_grid_counts_static_pictures_in_full_and_uses_window_audio(self):
        h, w = 90, 160
        refs = [picture(48, 84)]
        text = torch.zeros(1, 2064, 1)
        for t, audio_t, expected in ((12, 65, 1), (37, 207, 3), (107, 603, 4)):
            layout = PackedLayout(text.shape[1], t, h, w, audio_t, refs=refs)
            payload = {"refs": refs, "layout": layout, "cond_video_latents": [refs[0]["latent"]]}
            video = pixels(1, h, w)[:, :1].expand(1, 1, t, h, w)
            audio = torch.zeros(1, 32, 2, audio_t)
            auto = tiles.make_wrapper(0, 0, 8, 8, sparse_auto=True)
            got = collect(auto, video, audio, text, payload)
            self.assertEqual(len(got), expected)
            for _, tile in got.values():
                self.assertIs(tile["cond_video_latents"][0], refs[0]["latent"])
            if t == 37:
                plain = tiles.make_wrapper(0, 0, 8, 8)
                self.assertEqual(len(collect(plain, video, audio, text, payload)), 4)
                self.assertIsNone(tiles._sparse_grid(dict(payload, keyframes=[{}]), (t, h, w), audio_t, 8))

        # Core keeps the 124-frame layout for picture-only conditioning.
        # A 39-frame window with both pictures exactly fills the larger-tile budget.
        refs = [picture(128, 224), picture(128, 224)]
        n = 65536 - 12 * h * w // 4 - 2 * 65 - 2 * 128 * 224 // 4
        payload = {"refs": refs, "layout": PackedLayout(n, 37, h, w, 207, refs=refs)}
        self.assertEqual(tiles._sparse_grid(payload, (12, h, w), 65, 8), (1, 1))
        self.assertEqual(tiles._sparse_grid(payload, (12, h, w), 66, 8), (1, 2))
        self.assertIsNone(tiles._sparse_grid(payload, (12, h, w + 2), 65, 8))

    def test_whole_frame_windows_share_geometry_but_not_attention_statistics(self):
        h, w = 90, 160
        ref = picture(48, 84)
        full = PackedLayout(128, 37, h, w, 207, refs=[ref])
        payload = {"refs": [ref], "layout": full, "cond_video_latents": [ref["latent"]]}
        x, shapes = pack_latents([torch.zeros(1, 1, 12, h, w), torch.zeros(1, 32, 2, 65)])
        auto = tiles.make_wrapper(0, 0, 8, 8, sparse_auto=True)
        layouts, ids = [], []

        def predict(z, t, minimax_payload, transformer_options, **kw):
            self.assertEqual(transformer_options["arbor_h3_tile"], (0, h, 0, w))
            layouts.append(minimax_payload["layout"])
            ids.append(transformer_options["uuids"][0])
            return z

        for start in (0, 10, 0):
            opts = {"uuids": ["branch"], "context_window": SimpleNamespace(index_list=[start])}
            c = {"latent_shapes": shapes, "c_crossattn": torch.ones(1, 128, 1),
                 "minimax_payload": payload, "transformer_options": opts}
            auto(predict, {"input": x, "timestep": None, "c": c})
            self.assertNotIn("arbor_h3_tile", opts)
        self.assertEqual(len(layouts), 3)
        self.assertEqual(layouts[0].signature, (128, 12, h, w, 65))
        self.assertTrue(all(layout is layouts[0] for layout in layouts))
        self.assertIs(payload["layout"], full)
        self.assertNotEqual(ids[0], ids[1])
        self.assertEqual(ids[0], ids[2])

    def test_portrait_refinement_keeps_all_reference_times_aligned(self):
        # 362 frames at 1536 x 2688, a half-size video reference, 128 px overlap.
        # Qwen samples 31 frames. Its last block holds the unpaired final frame.
        t, h, w = 107, 168, 96
        video = torch.arange(h * w, dtype=torch.float32).view(1, 1, 1, h, w).expand(1, 1, t, h, w)
        audio = torch.zeros(1, 32, 2, 604)
        ref = video[..., ::2, ::2]
        refs = [{"kind": "video", "latent": ref, "latent_h": 84, "latent_w": 48,
                 "latent_t": t, "ref_audio_t": 0}]
        tags = torch.tensor(([1] * 3 + [0] * (42 * 24 + 2)) * 16 + [1] * 2200)
        text = torch.arange(len(tags), dtype=torch.float32).view(1, -1, 1)
        payload = {"refs": refs, "text_token_tags": tags, "cond_video_latents": [ref]}
        wrapper = tiles.make_wrapper(2, 2, 8, 8)
        got = collect(wrapper, video, audio, text, payload)
        self.assertEqual(len(got), 4)
        # All four layouts together exceed the cache. Avoid evicting the
        # very next tile in a repeated, row-major pass.
        again = collect(wrapper, video, audio, text, payload)
        reused = [box for box in got if got[box][1]["layout"] is again[box][1]["layout"]]
        self.assertGreaterEqual(len(reused), 3)
        for (y, bottom, x, right), (embeds, tile) in got.items():
            self.assertEqual((bottom - y, right - x), (88, 52))
            y0, x0 = y // 4, x // 4
            blocks = embeds[0, :-2200, 0].view(16, 3 + 2 + 22 * 13)
            source = text[0, :-2200, 0].view(16, 3 + 2 + 42 * 24)
            expected = source[:, 4:-1].view(16, 42, 24)[:, y0:y0 + 22, x0:x0 + 13]
            torch.testing.assert_close(blocks[:, 4:-1].reshape(16, 22, 13), expected)
            torch.testing.assert_close(embeds[:, -2200:], text[:, -2200:])
            torch.testing.assert_close(tile["refs"][0]["latent"], ref[..., y//2:bottom//2, x//2:right//2])
            layout = tile["layout"]
            positions = {kind: layout.position_ids[a:b] for a, b, kind in layout.segments}
            target = positions["video"].view(t, 44, 26, 3)
            anchor = positions["ref_img"].view(t, 22, 13, 3)
            torch.testing.assert_close(target[:, ::2, ::2, 1:], anchor[..., 1:])

    def test_auto_grid_uses_reference_length_and_retries_only_on_oom(self):
        from comfy import model_management as mm

        h, w = 96, 168
        def case(t, n):
            latent = torch.zeros(1, 1, t, h // 2, w // 2)
            ref = {"kind": "video", "latent": latent, "latent_h": h // 2,
                   "latent_w": w // 2, "latent_t": t, "ref_audio_t": 0}
            layout = PackedLayout(n, t, h, w, 65, refs=[ref])
            return {"refs": [ref], "layout": layout, "cond_video_latents": [latent]}

        short = case(12, 2064)
        self.assertEqual(tiles._sparse_grid(short, (12, h, w), 65, 8), (1, 1))
        self.assertEqual(tiles._sparse_grid(case(37, 6100), (37, h, w), 65, 8), (2, 2))
        self.assertIsNone(tiles._sparse_grid(case(107, 16000), (107, h, w), 65, 8))
        self.assertIsNone(tiles._sparse_grid({}, (12, h, w), 65, 8))

        x, shapes = pack_latents([torch.ones(1, 1, 12, h, w), torch.ones(1, 32, 2, 65)])
        args = {"input": x, "timestep": None, "c": {"latent_shapes": shapes, "minimax_payload": short}}
        calls = []

        def predict(z, t, latent_shapes, **kw):
            calls.append(tuple(latent_shapes[0][-2:]))
            if calls[-1] == (h, w):
                raise torch.cuda.OutOfMemoryError("synthetic")
            return z

        manual = tiles.make_wrapper(2, 2, 8, 8, sparse_auto=True)
        torch.testing.assert_close(manual(predict, args), x)
        self.assertEqual(len(calls), 4)
        calls.clear()
        auto = tiles.make_wrapper(0, 0, 8, 8, sparse_auto=True)
        with patch.object(mm, "soft_empty_cache") as release:
            for step in (0, 1):
                torch.testing.assert_close(auto(predict, args), x)
            release.assert_called_once()
        self.assertEqual(calls.count((h, w)), 1)
        self.assertEqual(len(calls), 1 + 2 * len(tiles.plan_tiles(h, w, 0, 0, 8)))

        def unrelated(*args, **kw):
            raise RuntimeError("downstream error")
        with self.assertRaisesRegex(RuntimeError, "downstream error"):
            tiles.make_wrapper(0, 0, 8, 8, sparse_auto=True)(unrelated, args)

    def test_layout_cache_reuses_only_geometry(self):
        wrapper = tiles.make_wrapper(1, 2, 4, 4)
        video, audio = pixels(7, 16, 24), torch.ones(1, 32, 2, 37)
        ref = pixels(7, 8, 12)
        text = torch.ones(1, 34, 8)

        def step(value, first, frame):
            payload = {"refs": [{"kind": "video", "latent": ref + value, "latent_t": 7,
                                  "latent_h": 8, "latent_w": 12, "ref_audio_t": 0}],
                       "keyframes": [{"resolved_frame_index": frame, "latent": video[:, :, :1]}],
                       "text_token_tags": torch.tensor([1] * first + [0] * 26 + [1] * (8 - first))}
            return collect(wrapper, video, audio, text * value, payload)

        a = step(1., 3, 0)
        b = step(2., 3, 0)
        c = step(2., 4, 0)
        d = step(2., 4, 3)
        for box in a:
            self.assertIs(a[box][1]["layout"], b[box][1]["layout"])
            self.assertIsNot(b[box][1]["layout"], c[box][1]["layout"])
            self.assertIsNot(c[box][1]["layout"], d[box][1]["layout"])
            torch.testing.assert_close(b[box][0], 2 * a[box][0])
            torch.testing.assert_close(b[box][1]["refs"][0]["latent"], a[box][1]["refs"][0]["latent"] + 1.)

    def test_reference_follows_the_window_but_text_still_covers_the_source(self):
        from comfy.context_windows import IndexListCallbacks
        from comfy import patcher_extension

        # A 56-frame reference has 3 Qwen blocks, even when sampling a 22-frame window.
        original = {"kind": "video", "latent_t": 17, "ref_audio_t": 0, "latent_h": 8, "latent_w": 12,
                    "latent": pixels(17, 8, 12)}
        motion = {**original, "latent_t": 7, "latent": pixels(7, 8, 12)}
        refs = [original, motion]
        source = SimpleNamespace(cond={"refs": refs})
        sliced = dict(original, latent_t=7, latent=original["latent"][:, :, 5:12])
        def resize(*args, **kwargs):
            return SimpleNamespace(cond={"refs": [sliced, motion]}, _copy_with=lambda d: d)
        model = SimpleNamespace(model=SimpleNamespace(resize_cond_for_context_window=resize))
        window = SimpleNamespace(index_list=list(range(5, 12)), total_frames=17)
        handler = SimpleNamespace(sequential_steps=0, callbacks={}, cond_retain_index_list=[])
        def run(model, model_options):
            local = model_options["context_handler"]
            callback, = patcher_extension.get_all_callbacks(IndexListCallbacks.RESIZE_COND_ITEM, local.callbacks)
            return callback("minimax_payload", source, window, None, "cpu", None)
        data = tiles._prepare_guide_windows(run, model, model_options={"context_handler": handler})
        self.assertEqual(handler.callbacks, {})
        self.assertEqual(data["arbor_guide_frame_offset"], 17)
        a, b = data["refs"]
        self.assertTrue(tiles.framed_like(a, 7, 16, 24))
        self.assertFalse(tiles.framed_like(b, 7, 16, 24))
        self.assertNotIn("arbor_text_t", original)
        self.assertNotIn("arbor_text_t", motion)
        tags = torch.tensor(([1] * 2 + [0] * 26) * 4 + [1])
        keep = tiles.text_keep(tags, data["refs"], (0, 8, 0, 12), (7, 16, 24))
        self.assertEqual(int((~keep).sum()), 3 * (24 - 6))
        self.assertTrue(keep[-29:].all())
        # Core returns None for a lone independent motion reference.
        source = SimpleNamespace(cond={"refs": [motion]}, _copy_with=lambda d: d)
        model.model.resize_cond_for_context_window = lambda *a, **k: None
        data = tiles._prepare_guide_windows(run, model, model_options={"context_handler": handler})
        self.assertFalse(tiles.framed_like(data["refs"][0], 7, 16, 24))
        self.assertNotIn("arbor_follows_window", motion)

    def test_odd_canvas_with_a_guide_keeps_the_last_partial_patch(self):
        from comfy.ldm.minimax.model import patchify_video
        video, audio = pixels(2, 15, 23), torch.ones(1, 32, 2, 8)
        guide = video[:, :, :1]
        source = {"keyframes": [{"resolved_frame_index": 0, "latent": guide}], "cond_video_latents": [guide]}
        got = collect(tiles.make_wrapper(2, 2, 4, 4), video, audio, torch.ones(1, 4, 8), source)
        whole = collect(tiles.make_wrapper(1, 1, 4, 4), video, audio, torch.ones(1, 4, 8), source)
        self.assertEqual(whole[(0, 15, 0, 23)][1]["cond_video_latents"][0].shape[-2:], (16, 24))
        for (y, bottom, x, right), (_, tile) in got.items():
            cropped, = tile["cond_video_latents"]
            layout = tile["layout"]
            self.assertEqual(layout.signature[2:4], cropped.shape[-2:])
            self.assertEqual(patchify_video(cropped).shape[0], int((~layout.img_update).sum()))
            torch.testing.assert_close(cropped[..., :bottom-y, :right-x], guide[..., y:bottom, x:right])

    def test_positions_match_full_frame_after_reference_and_text_crop(self):
        # 22 pixel frames. Qwen's two sampled frames share one 4 x 6 vision block.
        t, h, w = 7, 16, 24
        video, audio = pixels(t, h, w), torch.ones(1, 32, 2, 37)
        guide, ref = pixels(1, h, w), pixels(t, h // 2, w // 2)
        keyframes = [{"resolved_frame_index": 2, "latent": guide, "audio_latent": audio[..., :4]}]
        refs = [{"kind": "video_audio", "latent": ref, "latent_h": 8, "latent_w": 12,
                 "latent_t": t, "audio_latent": audio, "ref_audio_t": 37}]
        tags = torch.tensor([1] * 3 + [0] * 26 + [1] * 5)
        text = torch.arange(len(tags), dtype=torch.float32).view(1, -1, 1)
        full = PackedLayout(len(tags), t, h, w, 37, keyframes=keyframes, refs=refs)
        before = full.position_ids.clone()
        payload = {"keyframes": keyframes, "refs": refs, "text_token_tags": tags,
                   "cond_video_latents": [guide, ref], "cond_audio_latents": [audio[..., :4], audio]}

        # Native context windows omit the prebuilt layout.
        for prebuilt in (True, False):
            with self.subTest(prebuilt=prebuilt):
                source = dict(payload, layout=full) if prebuilt else payload.copy()
                got = collect(tiles.make_wrapper(2, 2, 4, 4), video, audio, text, source)
                self.assertEqual(len(got), 4)
                for (y, bottom, x, right), (embeds, tile) in got.items():
                    # Reference patches span 4 x 4 target latents. Include partly covered patches.
                    ry, rh = y // 4, (bottom + 3) // 4
                    rx, rw = x // 4, (right + 3) // 4
                    keep = torch.ones_like(tags, dtype=torch.bool)
                    block = keep[4:28].view(4, 6)
                    block.zero_()
                    block[ry:rh, rx:rw] = True
                    torch.testing.assert_close(embeds, text[:, keep])
                    torch.testing.assert_close(tile["text_token_tags"], tags[keep])
                    torch.testing.assert_close(tile["cond_video_latents"][0], guide[..., y:bottom, x:right])
                    torch.testing.assert_close(tile["cond_video_latents"][1], ref[..., 2*ry:2*rh, 2*rx:2*rw])
                    layout = tile["layout"]
                    self.assertEqual(layout.signature, (embeds.shape[1], t, bottom - y, right - x, 37))
                    for (a, b, kind), (i, j, name) in zip(full.segments, layout.segments, strict=True):
                        self.assertEqual(kind, name)
                        expected = before[a:b]
                        if kind == "text":
                            expected = expected[keep]
                        elif kind in ("video", "cond"):
                            expected = expected.view(-1, h // 2, w // 2, 3)[:, y//2:bottom//2, x//2:right//2]
                        elif kind == "ref_img":
                            expected = expected.view(t, 4, 6, 3)[:, ry:rh, rx:rw]
                        # The complete stereo streams keep their original time and channel positions.
                        torch.testing.assert_close(layout.position_ids[i:j], expected.reshape(-1, 3),
                                                   msg=f"wrong {kind} positions in tile at {(y, x)}")
                torch.testing.assert_close(full.position_ids, before, rtol=0, atol=0)
                self.assertIs(source.get("layout"), full if prebuilt else None)
                self.assertIs(source["refs"][0]["latent"], ref)
                self.assertIs(source["keyframes"][0]["latent"], guide)
                self.assertEqual(tags.tolist(), [1] * 3 + [0] * 26 + [1] * 5)

    def test_guide_margin_crosses_tile_edge(self):
        video, audio = pixels(2, 8, 12), torch.ones(1, 32, 2, 8)
        guide = video[:, :, :1]
        keyframes = [{"resolved_frame_index": 3, "latent": guide}]
        source = {"keyframes": keyframes, "cond_video_latents": [guide]}
        mask = torch.zeros(5, 8, 12)
        mask[3, 2, 8] = 1  # Just outside the left tile. Its one-token margin reaches both tiles.
        original = mask.clone()
        expected = tiles.guide_keep(tiles.mask_grid(mask, 8, 12), guide, 3, (0, 8, 0, 12)).view(4, 6)
        self.assertTrue(expected[1, 3])
        got = collect(tiles.make_wrapper(1, 2, 4, 4, guide_mask=mask), video, audio, torch.ones(1, 3, 8), source)
        self.assertEqual(set(got), {(0, 8, 0, 8), (0, 8, 4, 12)})
        for (_, _, x, right), (_, tile) in got.items():
            kept = expected[:, x//2:right//2]
            self.assertIn(tiles.KEEP, tile)
            torch.testing.assert_close(tile[tiles.KEEP].view_as(kept), kept)
        self.assertNotIn(tiles.KEEP, source)
        self.assertIs(source["keyframes"][0]["latent"], guide)
        torch.testing.assert_close(mask, original)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
