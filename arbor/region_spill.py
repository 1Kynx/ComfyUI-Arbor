"""Disk-backed working tensors for large CPU video repairs under memory pressure."""

import logging
import math
import shutil
import sys
from pathlib import Path

import torch

from .region_frame_storage import mapped_frame_chunks, mapped_frame_copy, windows_anonymous_frames

log = logging.getLogger("Arbor")
GIB = 1024 ** 3


class ClipWindows:
    """Raw committed frames for one multi-window clip. Assemble its public IMAGE after paste."""

    def __init__(self, total_frames):
        self.total = total_frames
        self.count = 0
        self.parts = []

    def add(self, start, pixels, hold):
        if start != self.count or not 0 <= hold < len(pixels):
            raise ValueError("nonconsecutive windows in a region clip")
        count = len(pixels) - hold
        if start + count > self.total or (self.parts and pixels.shape[1:] != self.parts[0].shape[1:]):
            raise ValueError("region clip window exceeds its frame count or changes shape")
        # The same immutable decoded/source storage is also used by the deferred paste.
        self.parts.append(pixels[:count].detach())
        self.count += count

    def finish(self, spill, *, check_interrupt=None):
        if self.count != self.total or not self.parts:
            raise ValueError("incomplete region clip")
        shape = (self.total, *self.parts[0].shape[1:])
        # Bound CPU conversion as well as file writes when a custom redraw returns float32.
        step = max(1, (32 << 20) // (math.prod(shape[1:]) * torch.float16.itemsize))

        def chunks():
            for part in self.parts:
                for start in range(0, len(part), step):
                    yield part[start:start + step].to(device="cpu", dtype=torch.float16)

        result = mapped_frame_chunks(shape, torch.float16, chunks, spill.directory,
                                     reserve_bytes=spill.reserved, check_interrupt=check_interrupt)
        if result is None:
            if sys.platform == "win32":
                result = windows_anonymous_frames(shape, torch.float16)
            else:
                result = torch.empty(shape, dtype=torch.float16, device="cpu")
            start = 0
            for chunk in chunks():
                if check_interrupt is not None:
                    check_interrupt()
                result[start:start + len(chunk)].copy_(chunk)
                start += len(chunk)
        self.parts.clear()
        return result


class RegionSpill:
    def __init__(self, directory, full_size):
        self.directory = directory
        # Give the full-resolution canvas first claim on free space. Smaller crops can
        # still spill on volumes too small to hold the canvas at all.
        self.reserved = full_size if shutil.disk_usage(directory).free >= full_size + GIB else 0

    @classmethod
    def for_images(cls, images, clip_bytes=0):
        working = max(images.nbytes, clip_bytes)
        if images.device.type != "cpu" or working < GIB:
            return None
        from comfy import model_management as mm
        import folder_paths

        if mm.intermediate_device().type != "cpu" or mm.get_free_memory(images.device) >= images.nbytes + working + GIB:
            return None
        directory = Path(folder_paths.get_temp_directory())
        try:
            directory.mkdir(parents=True, exist_ok=True)
            return cls(directory, images.nbytes)
        except OSError as error:
            log.warning("H3 Region Redraw: cannot use temporary directory %s: %s", directory, error)
            return None

    def copy(self, frames, *, canvas=False):
        from comfy.model_management import throw_exception_if_processing_interrupted

        if canvas:
            self.reserved = 0
        result = mapped_frame_copy(frames, self.directory, reserve_bytes=self.reserved,
                                   check_interrupt=throw_exception_if_processing_interrupted)
        if canvas and result is not None:
            log.info("H3 Region Redraw: %.2f GiB compositing canvas backed by %s", frames.nbytes / GIB, self.directory)
        return result

    def clip(self, frames):
        # H3 decodes channel planes. Keep that layout for alignment and reduction kernels.
        planar = frames.ndim == 4 and frames.stride(-1) > 1 and frames.stride(2) == 1
        mapped = self.copy(frames.movedim(-1, 0) if planar else frames)
        if mapped is not None and planar:
            mapped = mapped.movedim(0, -1)
        return frames if mapped is None else mapped
