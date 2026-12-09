r"""CPU-only round trips with ComfyUI's real NestedTensor and node schema.

    python_embeded\python.exe tests\test_rebatch.py <path-to-ComfyUI>
"""

import asyncio
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __name__ == "__main__" and len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, sys.argv.pop(1))

from comfy.cli_args import args
args.cpu = True

import torch
from comfy.nested_tensor import NestedTensor

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("arbor_pkg", ROOT / "__init__.py")
pkg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pkg
spec.loader.exec_module(pkg)

from arbor_pkg.arbor import nodes_rebatch
from arbor_pkg.arbor.nodes_rebatch import Rebatch


def ramp(*shape):
    return torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)


def rebatch(items, size=124, overlap=39, blend=True):
    return Rebatch.execute(media=items, context_length=[size], context_overlap=[overlap],
                           blend=[blend]).result[0]


class RebatchTests(unittest.TestCase):
    def test_registration(self):
        from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode
        self.assertIn(Rebatch, pkg.NODES)
        schema = Rebatch.define_schema()
        schema.finalize()
        schema.validate()
        self.assertEqual(schema.category, "Arbor/Sampling")
        self.assertTrue(schema.is_input_list and schema.outputs[0].is_output_list)
        self.assertEqual(len(schema.outputs), 1)
        self.assertEqual([x.id for x in schema.inputs],
                         ["media", "context_length", "context_overlap", "blend"])
        self.assertTrue(schema.inputs[-1].advanced)
        native = MiniMaxH3ContextWindowsNode.define_schema()
        self.assertEqual(schema.inputs[1].default, native.inputs[1].default)
        self.assertEqual(schema.inputs[2].default, 5)
        for ours, original in zip(schema.inputs[1:3], native.inputs[1:3]):
            for key in ("min", "max", "step"):
                self.assertEqual(getattr(ours, key), getattr(original, key))

    def test_default_overlap(self):
        source = ramp(243, 1, 1, 3)
        parts, = Rebatch.execute(media=[source]).result
        self.assertEqual([len(x) for x in parts], [124, 124])
        self.assertTrue(torch.equal(parts[0][-5:], parts[1][:5]))
        merged, = Rebatch.execute(media=[part.clone() for part in parts]).result
        self.assertTrue(torch.equal(merged[0], source))

    def test_images(self):
        images = ramp(1440, 3, 4, 3)
        for n in (1, 4, 5, 6, 11, 123, 124):
            batch = images[:n]
            self.assertIs(rebatch([batch])[0], batch)
        for n in (125, 141, 208, 209, 210, 243, 244, 1440):
            parts = rebatch([images[:n]])
            self.assertEqual([len(x) for x in parts], [min(124, n-i) for i in range(0, n-39, 85)])
            merged, = rebatch([part.clone() for part in parts])
            self.assertTrue(torch.equal(merged, images[:n]))

    def test_window_snap_and_overlap_cap(self):
        source = ramp(243, 1, 1, 3)
        for length, overlap, expected in ((124, 39, [0, 85, 170]), (133, 45, [0, 85, 170]),
                                          (124, 124, list(range(0, 120, 17)))):
            pieces = rebatch([source], length, overlap)
            self.assertEqual([int(x[0, 0, 0, 0]) // 3 for x in pieces], expected)
            self.assertTrue(torch.equal(rebatch(pieces, length, overlap)[0], source))

    def test_comfy_execution(self):
        import execution
        import nodes
        from comfy_api.latest import _io

        def execute(node, inputs):
            _, _, data = _io.get_finalized_class_inputs(node.INPUT_TYPES(), inputs)
            data["hidden_inputs"] = {}
            outputs, _, _, _ = asyncio.run(execution.get_output_data("test", "1", node, inputs, v3_data=data))
            return outputs

        frames = ramp(240, 4, 4, 3) / (240 * 48)
        parts, = execute(Rebatch, {"media": [frames], "context_length": [124], "context_overlap": [5]})
        self.assertEqual([len(x) for x in parts], [124, 121])
        processed, = execute(nodes.ImageInvert(), {"image": parts})
        self.assertEqual(len(processed), 2)
        merged, = execute(Rebatch, {"media": processed, "context_length": [124], "context_overlap": [5],
                                    "blend": [True]})
        self.assertTrue(torch.equal(merged[0], 1 - frames))

    def test_latent_batch(self):
        samples, mask = ramp(45, 4, 2, 3), ramp(45, 16, 24)
        indices = list(reversed(range(45)))
        latent = dict(samples=samples, noise_mask=mask, batch_index=indices, downscale_ratio_spacial=8)
        parts = rebatch([latent], 22)
        self.assertEqual([x["batch_index"] for x in parts], [indices[:22], indices[22:44], indices[44:]])
        merged, = rebatch(parts)
        self.assertTrue(torch.equal(merged["samples"], samples))
        self.assertTrue(torch.equal(merged["noise_mask"], mask))
        self.assertEqual(merged["batch_index"], indices)
        self.assertEqual(merged["downscale_ratio_spacial"], 8)

    def test_video(self):
        latent = dict(samples=ramp(2, 24, 72, 3, 4), noise_mask=ramp(2, 1, 72, 1, 1), batch_index=[3, 7])
        parts = rebatch([latent], overlap=5)
        self.assertEqual([x["samples"].shape[2] for x in parts], [37, 37])
        for part in parts:
            self.assertEqual(part["batch_index"], [3, 7])
            self.assertEqual(part["samples"].untyped_storage().data_ptr(),
                             latent["samples"].untyped_storage().data_ptr())
        merged, = rebatch(parts, overlap=5)
        self.assertTrue(torch.equal(merged["noise_mask"], latent["noise_mask"]))
        self.assertTrue(torch.equal(merged["samples"], latent["samples"]))

    def test_av_merge_without_original(self):
        video, audio = ramp(2, 24, 72, 2, 2), ramp(2, 32, 2, 405)
        parts = [dict(samples=NestedTensor((video[:, :, :37], audio[..., :207]))),
                 dict(samples=NestedTensor((video[:, :, 35:], audio[..., 198:])))]
        merged, = rebatch(parts, overlap=5)
        for actual, expected in zip(merged["samples"].unbind(), (video, audio)):
            self.assertTrue(torch.equal(actual, expected))

    def test_planar_images_and_unchanged_views(self):
        source = ramp(3, 380, 3, 4).movedim(0, -1)[7:369]
        parts = rebatch([source], overlap=5)
        restored, = rebatch(parts, overlap=5)
        self.assertEqual(restored.data_ptr(), source.data_ptr())
        self.assertTrue(torch.equal(restored, source))
        # A same-size edit in the same storage must still be honored.
        misplaced = [parts[0], parts[0], parts[2]]
        merged, = rebatch(misplaced, overlap=5)
        self.assertNotEqual(merged.data_ptr(), source.data_ptr())
        self.assertEqual(merged.stride(2), 1)
        self.assertTrue(torch.equal(merged[150], source[31]))
        self.assertTrue(torch.equal(merged[-1], source[-1]))

    def test_mapped_and_ram_fusion_match(self):
        import folder_paths
        from comfy import model_management as mm

        source = ramp(3, 362, 3, 4).movedim(0, -1)
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(folder_paths, "get_temp_directory", return_value=temp), \
                patch.object(mm, "get_free_memory", return_value=0):
            for overlap in (5, 39, 107):
                parts = [x + i for i, x in enumerate(rebatch([source], overlap=overlap))]
                starts = [i * (124 - overlap) for i in range(len(parts))]
                ends = [i + len(x) for i, x in zip(starts, parts)]
                for blend in (True, False):
                    expected, = rebatch(parts, overlap=overlap, blend=blend)
                    mapped = nodes_rebatch._mapped_images(parts, source.shape, starts, ends, blend)
                    self.assertIsNotNone(mapped)
                    torch.testing.assert_close(mapped, expected)
                    del mapped
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_incompatible_inputs(self):
        image = ramp(2, 3, 4, 3)
        for items in ([image, {"samples": ramp(2, 4, 3, 4)}], [image, ramp(1, 6, 4, 3)], [{}]):
            with self.assertRaises(ValueError):
                rebatch(items)

    def test_shared_and_missing_masks(self):
        shared = torch.zeros(1, 1, 1, 2, 2)
        video = ramp(1, 24, 72, 2, 2)
        parts = rebatch([dict(samples=video, noise_mask=shared)], overlap=5)
        restored, = rebatch(parts, overlap=5)
        self.assertIs(restored["noise_mask"], shared)
        del parts[1]["noise_mask"]
        merged, = rebatch(parts, overlap=5)
        mask = merged["noise_mask"][0, 0, :, 0, 0]
        torch.testing.assert_close(mask, torch.tensor([0.] * 35 + [1/3, 2/3] + [1.] * 35))

    def test_reject_invalid_split(self):
        for items in ([], [ramp(0, 2, 2, 3)], [dict(samples=ramp(1, 24, 36, 1, 1))],
                      [dict(samples=ramp(1, 128, 37, 1, 1))]):
            with self.assertRaises(ValueError):
                rebatch(items)
        parts = rebatch([ramp(243, 2, 2, 3)])
        for wrong in (parts[::-1], [parts[0], parts[1][:39]], [parts[0], torch.cat(parts)]):
            with self.assertRaises(ValueError):
                rebatch(wrong)
        with self.assertRaises(ValueError):
            rebatch(parts, size=260)

    def test_blend_dtype_and_source_unchanged(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            source = torch.zeros(243, 1, 1, 3, dtype=dtype)
            with torch.inference_mode():
                parts = rebatch([source], overlap=5)
                edited = [parts[0], parts[1] + 1]
                smooth, = rebatch(edited, overlap=5)
                cut, = rebatch(edited, overlap=5, blend=False)
            self.assertEqual(smooth.dtype, dtype)
            self.assertEqual(smooth[121, 0, 0, 0].item(), .5)
            self.assertEqual(cut[:, 0, 0, 0].tolist(), [0.] * 122 + [1.] * 121)
            self.assertFalse(source.any())


if __name__ == "__main__":
    unittest.main()
