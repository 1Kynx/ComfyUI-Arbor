"""Verify the H3 crop grid and OOM fallback without loading any weights."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True

from arbor import region_vae as codec
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE


class ReferenceSize(unittest.TestCase):
    def test_automatic_reference_size(self):
        from arbor import nodes_region as region
        from comfy.utils import common_upscale
        for node in (region.H3RegionRedraw, region.H3RegionRun):
            self.assertNotIn("reference_size", [w.id for w in node.define_schema().inputs])
        image = torch.rand(2, 649, 362, 4)
        actual = region._prepare_reference(image, 1024)
        expected = common_upscale(image[:1, ..., :3].movedim(-1, 1), 1024, 1824, "lanczos", "disabled")
        self.assertTrue(torch.equal(actual, expected.movedim(1, -1)))
        self.assertIs(region._prepare_reference(actual, 1024), actual)
        self.assertIs(region._prepare_reference(actual, 480), actual)
        self.assertEqual(region._prepare_reference(image.transpose(1, 2), 480).shape, (1, 480, 864, 3))
        self.assertEqual(region._prepare_reference(torch.rand(1, 32, 512, 3), 1024).shape, (1, 128, 2048, 3))


class RegionVAE(unittest.TestCase):
    def setUp(self):
        coder = MiniMaxH3VideoVAE.__new__(MiniMaxH3VideoVAE)
        torch.nn.Module.__init__(coder)
        coder.tile_size, coder.tile_overlap_min, coder.vae_ratio = 256, 64, 16
        coder.tiling, coder.noncausal = True, False
        coder.encoder = torch.nn.Identity()
        self.vae = SimpleNamespace(first_stage_model=coder, patcher=SimpleNamespace(),
                                   device=torch.device("cuda"), vae_dtype=torch.float16, handles_tiling=True,
                                   memory_used_encode=lambda *_: 65536, memory_used_decode=lambda *_: 65536,
                                   encode=Mock(), decode=Mock())

    def test_work_matches_native_grid(self):
        coder = self.vae.first_stage_model
        for size in (256, 272):
            coder.tile_size = size
            for h in range(192, 1537, 32):
                for w in (224, 448, 480, 672, 960):
                    work = sum(coder.split_tiles(h)[1]) * sum(coder.split_tiles(w)[1])
                    self.assertEqual(codec._tile_work((h, w), size, 64), work)

    def test_local_grid_preserves_size_overlap_and_shared_weights(self):
        vae = self.vae
        fast = codec.crop_tiles(vae, (480, 480))
        original, local = vae.first_stage_model, fast.first_stage_model
        self.assertEqual(original.tile_size, 256)
        self.assertEqual(len(original.split_tiles(480)[0]), 3)
        self.assertEqual(local.split_tiles(480), ([0, 208], [272, 272], [64]))
        self.assertIs(fast.patcher, vae.patcher)
        self.assertIs(local.encoder, original.encoder)
        self.assertEqual(fast.memory_used_encode(None, None), 272 ** 2)
        self.assertEqual(fast.memory_used_decode(None, None), 272 ** 2)
        for hw in ((384, 384), (448, 448), (512, 512), (768, 768)):
            self.assertIs(codec.crop_tiles(vae, hw), vae)

    def test_cpu_custom_and_noncausal_codecs_remain_unchanged(self):
        vae = self.vae
        for obj, change in ((vae, {"device": torch.device("cpu")}),
                            (vae, {"vae_dtype": torch.float32}),
                            (vae.first_stage_model, {"noncausal": True}),
                            (vae.first_stage_model, {"tile_size": 288}),
                            (vae.first_stage_model, {"tiling": False}),
                            (vae.patcher, {"object_patches": {"encoder": object()}})):
            with patch.dict(vars(obj), change):
                self.assertIs(codec.crop_tiles(vae, (480, 480)), vae)

    def test_retry_uses_the_prepared_original_codec_and_channel_order(self):
        vae = self.vae
        fast = codec.crop_tiles(vae, (480, 480))
        pixels = torch.rand(5, 32, 32, 3).half().mul_(2).sub_(1)
        latent = torch.rand(1, 24, 2, 2, 2)
        vae.encode.return_value = latent
        vae.decode.return_value = pixels[None]
        channels_first = pixels[None].movedim(-1, 1)
        self.assertIs(fast._encode_tiled_owned(channels_first, tile_x=256), latent)
        self.assertTrue(torch.equal(vae.encode.call_args.args[0], pixels))
        self.assertTrue(torch.equal(fast._decode_tiled_owned(latent, tile_x=16), channels_first))
        self.assertEqual(vae.first_stage_model.tile_size, 256)


if __name__ == "__main__":
    unittest.main()
