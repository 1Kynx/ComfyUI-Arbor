"""CPU canvas and spill regressions. Run with embedded Python and the ComfyUI directory."""

import gc
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))
    from comfy.cli_args import args
    args.cpu = True

from comfy import memory_management, model_management as mm
from arbor import nodes_region as region, region_frame_storage as storage, region_spill


class CanvasTests(unittest.TestCase):
    def test_existing_clips_are_not_budgeted_twice(self):
        source = torch.rand(12, 24, 32, 3)
        crops = [SimpleNamespace(frames=range(n), shape=(8, 12)) for n in (3, 9)]
        work = 9 * 8 * 12 * 3 * 4
        threshold = source.nbytes + work + 4096
        with TemporaryDirectory() as folder, patch.object(region_spill, "GIB", 1024), \
                patch.object(memory_management, "RAM_CACHE_HEADROOM", 4096, create=True), \
                patch.object(mm, "get_free_memory", return_value=threshold) as free:
            spill = region_spill.RegionSpill(folder, source.nbytes)
            with patch.object(spill, "copy", wraps=spill.copy) as disk:
                result = region._paste_canvas(source, spill, crops)
                disk.assert_not_called()
                self.assertEqual(spill.reserved, 0)
                self.assertTrue(torch.equal(source, result))
                self.assertNotEqual(source.data_ptr(), result.data_ptr())
                free.return_value -= 1
                mapped = region._paste_canvas(source, spill, crops)
                disk.assert_called_once_with(source, canvas=True)
                self.assertTrue(torch.equal(mapped, result))
                del mapped

    @unittest.skipUnless(os.name == "nt", "Windows commit")
    def test_commit_shortfall_uses_disk_before_retrying_memory(self):
        source = torch.rand(8, 24, 32, 3)
        with TemporaryDirectory() as folder, patch.object(region_spill, "GIB", 1024), \
                patch.object(mm, "get_free_memory", return_value=64 << 30), \
                patch.object(storage, "_windows_available_commit", return_value=source.nbytes), \
                patch.object(region, "output_frames", side_effect=AssertionError("unexpected retry")):
            spill = region_spill.RegionSpill(folder, source.nbytes)
            result = region._paste_canvas(source, spill, [])
            self.assertTrue(torch.equal(result, source))
            del result

    def test_no_disk_space_preserves_canvas_fallback(self):
        source = torch.rand(3, 8, 16, 3)
        with TemporaryDirectory() as folder, patch.object(storage.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            spill = region_spill.RegionSpill(folder, source.nbytes)
            result = region._paste_canvas(source, spill, [])
            self.assertTrue(torch.equal(result, source))
            self.assertNotEqual(source.data_ptr(), result.data_ptr())
            self.assertFalse(list(Path(folder).iterdir()))


@unittest.skipUnless(os.name == "nt", "Windows preallocation")
class MappingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = directory.name
        limit = patch.object(storage, "_MAP_MIN_BYTES", 1)
        limit.start()
        self.addCleanup(limit.stop)

    def test_exact_strided_pixels_shared_lifetime_and_no_flush(self):
        bits = torch.tensor([0, -32768, 32767, 1, -1, 12345], dtype=torch.int16)
        source = bits.view(torch.float16).repeat(16).reshape(4, 6, 4).transpose(1, 2)
        expected = source.contiguous().view(torch.int16).clone()
        with patch.object(os, "fsync", wraps=os.fsync) as sync:
            result = storage.mapped_frame_copy(source, self.folder)
            sync.assert_not_called()
        self.assertTrue(torch.equal(result.view(torch.int16), expected))
        view = result[1:].detach()
        del result
        gc.collect()
        view.fill_(1)
        self.assertTrue(torch.equal(source.contiguous().view(torch.int16), expected))
        del view
        gc.collect()
        self.assertFalse(list(Path(self.folder).iterdir()))

    def test_multiple_unaligned_views_preserve_planar_clip_cache(self):
        source = torch.arange(3 * 11 * 37 * 41).half().reshape(3, 11, 37, 41).movedim(0, -1)
        spill = region_spill.RegionSpill(self.folder, 0)
        with patch.object(storage, "_WRITE_BYTES", 16402), patch.object(
                storage, "_write_mapped", wraps=storage._write_mapped) as write:
            result = spill.clip(source)
            self.assertGreater(write.call_count, 1)
        self.assertTrue(torch.equal(result, source))
        self.assertEqual(result.stride(), source.stride())
        self.assertNotEqual(result.data_ptr(), source.data_ptr())
        del result

    def test_cached_composite_matches_original_writer_across_repeated_pastes(self):
        source = torch.rand(12, 72, 96, 3)
        original = source.clone()
        frames = list(range(12))
        boxes = {f: (10 + f, 8, 42 + f, 40) for f in frames}
        pos = {f: (10 + f, 8, 32, 32) for f in frames}
        weights = torch.zeros(12, 32, 32, dtype=torch.uint8)
        weights[:, 6:-6, 6:-6] = 192
        crop = region.Crop([region.Run(boxes)], frames, pos, (32, 32), weights=weights)
        before = region.windows(source, frames, pos, crop.shape)
        after = before.clone()
        after[:, 6:-6, 6:-6].mul_(.8)
        spill = region_spill.RegionSpill(self.folder, 0)
        plan = region.PastePlan([crop], {0: spill.clip(before)}, {0: spill.clip(after)}, "mask", 0., None)
        with patch.object(region_spill.RegionSpill, "for_images", return_value=spill):
            with patch.object(storage, "_MAP_MIN_BYTES", 1 << 30):
                expected = plan.render(source, region.IMAGE_FEATHER)
            self.assertFalse(torch.equal(expected, original))
            for _ in range(2):
                actual = plan.render(source, region.IMAGE_FEATHER)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                actual.zero_()
                self.assertTrue(torch.equal(source, original))
                self.assertTrue(torch.equal(plan.originals[0], before))
                self.assertTrue(torch.equal(plan.decoded[0], after))
                del actual
        del plan, expected
        self.assertFalse(list(Path(self.folder).iterdir()))

    def test_cancel_does_not_leave_a_partial_mapping_in_the_traceback(self):
        source = torch.ones(3, 4, 4)
        interrupt = Mock(side_effect=[None, RuntimeError("interrupted")])
        with patch.object(storage, "_WRITE_BYTES", 32), self.assertRaisesRegex(RuntimeError, "interrupted"):
            storage.mapped_frame_copy(source, self.folder, check_interrupt=interrupt)
        self.assertEqual(interrupt.call_count, 2)
        self.assertFalse(list(Path(self.folder).iterdir()))

    def test_unsupported_preallocation_falls_back_without_replaying_chunks(self):
        source = torch.rand(7, 4, 8, 3)
        for failure in (None, OSError("unsupported")):
            chunks = Mock(return_value=iter([source[:3], source[3:]]))
            with patch.object(storage, "_reserve_windows_mapping", return_value=None, side_effect=failure), \
                    patch.object(os, "fsync", wraps=os.fsync) as sync:
                result = storage.mapped_frame_chunks(source.shape, source.dtype, chunks, self.folder)
                self.assertTrue(torch.equal(source, result))
                chunks.assert_called_once()
                sync.assert_called_once()
                del result


if __name__ == "__main__":
    unittest.main()
