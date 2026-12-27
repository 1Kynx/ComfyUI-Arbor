"""Region Redraw for MiniMax H3: redraw part of a finished video at the size the model draws well.

A face a few dozen pixels wide is more than the model can draw at 2K, whatever the sampler does. Here each region of the
mask is cropped, enlarged, redrawn with a latent denoise mask and composited back into the video. Low noise repairs what
is there; high noise and a reference picture replace it. Which regions those are is the mask's business: any tool that
makes one will do. A subject has a mask of its own, wired to its picture, so what goes where is never worked out.

In the order things happen: the masks come apart into regions followed through each shot (Run), regions near each
other share a crop (Crop), a crop's frames are cut out and enlarged (Job), redrawn a few crops to a video, moved back
over where they were and returned to the frames.
"""

import bisect
import functools
import logging
import math
import sys
import time
import zlib
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import groupby
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from .common import IO, schema
from .nodes_sampling import CAT_SAMPLING
from .region_audio import dialogue_window, prepare_dialogue
from .region_sam_prompt import selected_object_ids
from .region_vae import _crop_decoder, _native_half_input, _normalized_half_encoder, crop_tiles
from .region_windows import window_spans

log = logging.getLogger("Arbor")

MAX_RATIO = 2.0                 # the longest a crop gets, either way
SQUARE_WITHIN = 1.4             # a crop this close to square is square: a lone face is
MAX_FRAMES = 362                # longest trained H3 window at 24 fps (17 * 21 + 5)
MIN_SHOT_FRAMES = 5             # minimum spacing between detected shot cuts
MIN_FRAMES = 5                  # skip a sampled region section with this many tracked frames or fewer
MIN_SIDE = 8                    # a smaller piece of mask (px) is not a face
SAME_SHOT = 0.5                 # frames this alike are one shot however much the light changed. Cuts measure under 0.3
LABEL_SHORT = 720               # masks are split into faces at about this short edge
STEADY = 1.35                   # a face whose size varies less than this keeps one crop size: the rest is mask jitter
MAX_HIDDEN = 24                 # frames a face may be hidden for and still be the same face
MAX_CHANGE = 1.5                # a face is not this much larger from one sighting to the next, and moves less than this x its size
MAX_TOUCHING = 3.0              # faces that touch make a piece at most this much larger; more is a mask slipping onto something
MIN_SIZE = 77                   # at 2560: a smaller region gets the crop of one this size, or its surroundings would vanish
GROUP_SIZE = 0                  # one crop per region; a positive limit enables shared crops
MAX_CANVAS = 1536               # longest canvas edge a shared crop may grow to, whatever group_size allows
GROUP_SAVING = 0.15             # faces share a crop only if that saves at least this share of the work
CONTEXT = 2.5                   # default crop size relative to the tracked region
# Defaults for direct calls to the crop and mask helpers. The node passes its widget values explicitly.
GROW = 0.10
FEATHER = 0.10
IMAGE_FEATHER = 0.05            # inward blend width when pasting the decoded crop
TEMPORAL_BLEND = 8              # extra source frames on the oversized side of a size cutoff
CHUNK = 24                      # crops prepared per round, to be put together into a few videos
REEL_TOKENS = 24000             # crops of one canvas are sampled as one video of up to this many tokens
REFINE_SIZE = 480               # default short edge of the redraw canvas, in pixels
AT_ONCE = 2 ** 23               # pixels of a crop's frames worked on at once on the GPU: 40 frames of a 448 px canvas
ALIGN_MOST = 0.05               # share of the canvas's short edge a redrawn frame may be moved back by
ALIGN_SCALE = 0.05              # largest change of size a redrawn region may be put back with
SUBJECT_ALIGN_LIMIT = 0.0125    # maximum edge correction for a subject, as a fraction of the canvas short edge
# in the H3 prompt guide's format (docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md): no style named, so it suits any style;
# sound stays locked to the supplied track or to silence
DEFAULT_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Each subject keeps its distinctive appearance, proportions and original "
    "movement. Its contours read clearly, and fine surface details follow the material as it moves or bends. Where a face "
    "is visible, its features follow the original expression, gaze and lip movement. Where a hand is visible, its fingers "
    "follow the original gesture, including where and when they make or break contact. Nearer shapes naturally hide the "
    "parts behind them. From frame to frame, details match the surrounding image in style, color, lighting and grain, "
    "with the focus and natural motion blur appropriate to their depth and speed."
    "\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A")


# ======================================================================= a few frames at a time, on the GPU

def gpu_first(fn):
    """fn(..., device=) on the GPU when there is one with room to spare, else on the CPU. Growing masks and cutting,
    aligning and pasting crops takes a tenth of the time there, and the models that redraw them leave room for a few
    frames at a time."""
    @functools.wraps(fn)
    def run(*args, **kw):
        from comfy import model_management as mm
        device = mm.get_torch_device()
        if device.type == "cuda":
            try:
                return fn(*args, device=device, **kw)
            except RuntimeError as exc:
                mm.raise_non_oom(exc)
                log.info("H3 Region Redraw: no room on the GPU for %s, on the CPU instead", fn.__name__)
            mm.soft_empty_cache()
        return fn(*args, device=torch.device("cpu"), **kw)
    return run


def at_once(h: int, w: int) -> int:
    """Frames of h x w worked on at once."""
    return max(1, AT_ONCE // (h * w))


def output_frames(images: torch.Tensor) -> torch.Tensor:
    """Allocate one IMAGE on ComfyUI's intermediate device, after the first batch of crops has been sampled."""
    from comfy import memory_management, model_management as mm

    device = mm.intermediate_device()
    size = images.nbytes
    headroom = getattr(memory_management, "RAM_CACHE_HEADROOM", 0)
    if device.type == "cpu" and size >= 1024 ** 3:
        if hasattr(memory_management, "extra_ram_release"):
            memory_management.extra_ram_release(size + headroom)
        if hasattr(mm, "ensure_pin_budget"):
            mm.ensure_pin_budget(size)
        if sys.platform == "win32" and images.device.type == "cpu":
            from .region_frame_storage import windows_anonymous_frames
            try:
                out = windows_anonymous_frames(images.shape, images.dtype)
            except MemoryError:
                if hasattr(memory_management, "extra_ram_release"):
                    memory_management.extra_ram_release(size + headroom, free_active=True)
                if hasattr(mm, "free_pins"):
                    mm.free_pins(size, evict_active=True)
                out = windows_anonymous_frames(images.shape, images.dtype)
            return _fill_canvas(out, images, mm.throw_exception_if_processing_interrupted)
    try:
        out = torch.empty(images.shape, dtype=images.dtype, device=device)
    except RuntimeError as exc:
        # Windows can run out of commit even while ComfyUI still sees free physical RAM.
        if not (mm.is_oom(exc) or "DefaultCPUAllocator: not enough memory" in str(exc)):
            raise
        if device.type == "cpu":
            if hasattr(memory_management, "extra_ram_release"):
                memory_management.extra_ram_release(size + headroom, free_active=True)
            if hasattr(mm, "free_pins"):
                mm.free_pins(size, evict_active=True)
        else:
            mm.soft_empty_cache()
        out = torch.empty(images.shape, dtype=images.dtype, device=device)
    return _fill_canvas(out, images, mm.throw_exception_if_processing_interrupted)


def _fill_canvas(out, images, check_interrupt):
    step = at_once(*images.shape[1:3])
    for start in range(0, len(out), step):
        check_interrupt()
        out[start:start + step].copy_(images[start:start + step])
    return out


def _paste_canvas(images, spill, crops):
    """Choose storage again after decode, independently of where the clips live."""
    if spill is None:
        return output_frames(images)

    from comfy import memory_management, model_management as mm
    from .region_spill import GIB

    # The source and cached crops already exist. Budget only the new output,
    # one aligned FP32 window and headroom for Comfy and the blending kernels.
    largest = max((min(len(c.frames), MAX_FRAMES) * math.prod(c.shape) for c in crops), default=0)
    reserve = largest * images.shape[-1] * torch.float32.itemsize + max(
        2 * GIB, getattr(memory_management, "RAM_CACHE_HEADROOM", 0))
    spill.reserved = 0
    if images.nbytes >= GIB and mm.get_free_memory(images.device) >= images.nbytes + reserve:
        try:
            if sys.platform == "win32":
                from .region_frame_storage import windows_anonymous_frames
                out = windows_anonymous_frames(images.shape, images.dtype, reserve_bytes=reserve)
            else:
                out = torch.empty(images.shape, dtype=images.dtype, device="cpu")
        except (MemoryError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and not (mm.is_oom(exc) or "DefaultCPUAllocator" in str(exc)):
                raise
            log.info("H3 Region Redraw: using temporary storage after canvas allocation failed: %s", exc)
        else:
            log.info("H3 Region Redraw: %.2f GiB compositing canvas in memory, %.2f GiB headroom",
                     images.nbytes / GIB, reserve / GIB)
            return _fill_canvas(out, images, mm.throw_exception_if_processing_interrupted)
    mapped = spill.copy(images, canvas=True)
    return output_frames(images) if mapped is None else mapped


def stretches(keys: list, most: int):
    """(start, stop) of each stretch of equal neighbours in keys, none longer than most. A crop holds still for most of
    its frames, and frames it lies in one place for are cut, masked and pasted in one go."""
    i = 0
    while i < len(keys):
        j = i + 1
        while j < len(keys) and j - i < most and keys[j] == keys[i]:
            j += 1
        yield i, j
        i = j


# ======================================================================= masks to regions

class PackedMask:
    """CPU [frames, height, width] binary mask with eight horizontal pixels per byte."""

    dtype = torch.bool

    def __init__(self, data, width):
        self.data, self.width = data, width
        self.shape = (*data.shape[:2], width)

    @classmethod
    def empty(cls, shape):
        n, h, w = shape
        return cls(torch.empty((n, h, (w + 7) // 8), dtype=torch.uint8, device="cpu"), w)

    def write(self, start, mask):
        packed = np.packbits(mask.numpy(), axis=-1, bitorder="little")
        self.data[start:start + len(mask)].copy_(torch.from_numpy(packed))

    def view(self, span):
        return PackedMask(self.data[span], self.width)

    def __len__(self):
        return len(self.data)

    def pad_frames(self, before, after):
        return PackedMask(F.pad(self.data, (0, 0, 0, 0, before, after)), self.width)

    def subsample(self, step):
        cols = torch.arange(0, self.width, step)
        byte = self.data[:, ::step].index_select(-1, cols // 8)
        return ((byte >> (cols % 8).byte()) & 1).bool()

    def __getitem__(self, span):
        bits = np.unpackbits(self.data[span].numpy(), axis=-1, count=self.width, bitorder="little")
        return torch.from_numpy(bits.view(np.bool_))

    def sample(self, frame, rows, cols):
        byte = self.data[frame][rows[:, None], cols // 8]
        return ((byte >> (cols % 8).byte()) & 1).bool()


class SAMObjectMask:
    """One tracker object at the native Track To Mask output size, unpacked a few frames at a time."""

    def __init__(self, packed: torch.Tensor, hw):
        self.packed = packed
        self.shape = (packed.shape[0], *hw)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, span: slice):
        from comfy.ldm.sam3.tracker import unpack_masks

        bits = unpack_masks(self.packed[span])
        return F.interpolate(bits[:, None].float(), self.shape[1:], mode="bilinear", align_corners=False)[:, 0] > 0.5


def sam_object_masks(track_data: dict, object_indices: str, frame_count: int) -> dict[int, SAMObjectMask]:
    """Match the native SAM3 selector, retaining each selected object's own packed planes."""
    packed = track_data["packed_masks"]
    count = track_data["n_frames"] if packed is None else packed.shape[0]
    if count != frame_count:
        raise ValueError(f"Region Redraw: {frame_count} frames, but {count} SAM tracking frames")
    if packed is None:
        return {}
    objects = packed.shape[1]
    indices = selected_object_ids(object_indices)
    if indices is None:
        indices = range(objects)
    return {i: SAMObjectMask(packed[:, i], track_data["orig_size"]) for i in indices if 0 <= i < objects}


class CroppedLabels:
    """Store the nonzero bounding rectangle of each labelled frame in its original grid coordinates."""

    def __init__(self, shape):
        self.shape = shape
        self.frames = {}

    def store(self, frame, labels, objects, top=0, left=0):
        ys, xs = zip(*(s for s in objects if s is not None))
        y, x = min(s.start for s in ys), min(s.start for s in xs)
        patch = labels[y:max(s.stop for s in ys), x:max(s.stop for s in xs)]
        self.frames[frame] = (top + y, left + x, patch.clone())

    def sample(self, frame, rows, cols):
        y, x, patch = self.frames[frame]
        if isinstance(patch, tuple):
            encoded, shape, dtype = patch
            patch = torch.frombuffer(bytearray(zlib.decompress(encoded)), dtype=dtype).view(shape)
        top, bottom = torch.searchsorted(rows, torch.tensor([y, y + patch.shape[0]])).tolist()
        left, right = torch.searchsorted(cols, torch.tensor([x, x + patch.shape[1]])).tolist()
        out = patch.new_zeros((len(rows), len(cols)))
        out[top:bottom, left:right] = patch[rows[top:bottom, None] - y, cols[left:right] - x]
        return out

    def compact(self):
        """Retain the source contours for new RGB feather widths without pinning dense label grids."""
        for frame, (y, x, patch) in self.frames.items():
            if isinstance(patch, torch.Tensor):
                compressed = zlib.compress(patch.contiguous().numpy(), level=1)
                self.frames[frame] = (y, x, (compressed, patch.shape, patch.dtype))


class BlendWeights:
    """Lossless, independently readable CPU frames of the existing 8-bit feather weights."""

    def __init__(self, shape):
        self.shape = shape
        self.frames = []

    def append(self, weights):
        frames = weights.contiguous().numpy()
        for i, frame in enumerate(frames):
            if i and np.array_equal(frame, frames[i - 1]):
                self.frames.append(self.frames[-1])
                continue
            encoded = zlib.compress(frame, level=1)
            if len(encoded) >= frame.nbytes:
                encoded = frame.tobytes()
            if self.frames and encoded == self.frames[-1]:
                encoded = self.frames[-1]
            self.frames.append(encoded)

    def __getitem__(self, span):
        if isinstance(span, int):
            return self[span:span + 1][0]
        h, w = self.shape[1:]
        frames = self.frames[span]
        out = np.empty((len(frames), h, w), dtype=np.uint8)
        for i, data in enumerate(frames):
            if i and data is frames[i - 1]:
                out[i] = out[i - 1]
                continue
            raw = data if len(data) == h * w else zlib.decompress(data)
            out[i] = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)
        return torch.from_numpy(out)

    def window(self, start, count, before=0, after=0):
        """Share compressed frames with a sampling window; neighbouring source anchors are locked."""
        h, w = self.shape[1:]
        view = BlendWeights((before + count + after, h, w))
        view.frames = self.frames[start:start + count]
        if before or after:
            zero = BlendWeights((1, h, w))
            zero.append(torch.zeros(1, h, w, dtype=torch.uint8))
            view.frames = zero.frames * before + view.frames + zero.frames * after
        return view


@dataclass
class Run:
    """One face in one shot, or faces that touch in the mask: boxes are (x0, y0, x1, y1) in image pixels, keyed by frame;
    parts says which pieces of the labelled mask it is at each frame."""
    boxes: dict
    parts: dict = field(default_factory=dict)
    number: int = 0
    labels: torch.Tensor | CroppedLabels | None = None
    subject: int = 0             # which subject_mask it came from; such a region gets a crop to itself
    blend: list[float] = field(default_factory=list)  # paste strength from first to last, empty when all frames are full
    sam_id: int | None = None    # native tracker object, independently repaired through the ordinary mask input

    def add(self, frame: int, box, pieces: list) -> None:
        old = self.boxes.get(frame, box)
        self.boxes[frame] = (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))
        self.parts.setdefault(frame, []).extend(pieces)

    @property
    def first(self):
        return min(self.boxes)

    @property
    def last(self):
        return max(self.boxes)

    @property
    def size(self):
        return self.sides[len(self.boxes) // 2]

    @property
    def sides(self):
        return sorted(_side(b) for b in self.boxes.values())

    @property
    def least(self):
        """How small the face gets, past a stray frame or two."""
        return self.sides[len(self.boxes) // 10]


def _side(box) -> float:
    return max(box[2] - box[0], box[3] - box[1])


def _short_gaps(frames):
    """Pairs of sightings between which the steady bbox bridges up to four missing frames."""
    return ((left, right) for left, right in zip(frames, frames[1:]) if 1 < right - left <= 5)


def size_filtered_runs(run: Run, max_size: int, transition: int) -> list[Run]:
    """Keep qualifying frames and a graded shoulder on the oversized side of each observed crossing."""
    if run.least > max_size:
        return []

    gains = {frame: 1.0 for frame, box in run.boxes.items() if _side(box) <= max_size}
    if len(gains) == len(run.boxes):
        return [run]
    eligible = set(gains)
    for frame in eligible:
        for direction in (-1, 1):
            for distance in range(1, transition + 1):
                neighbour = frame + direction * distance
                if neighbour not in run.boxes or neighbour in eligible:
                    break
                t = 1 - distance / (transition + 1)
                gains[neighbour] = max(gains.get(neighbour, 0.0), t * t * (3 - 2 * t))

    # An over-limit interval with no remaining edit splits the sampling jobs. A missing
    # detection alone keeps the tracker's existing relationship between its visible frames.
    pieces = []
    for selected, frames in groupby(sorted(run.boxes), key=gains.__contains__):
        if selected:
            boxes = {f: run.boxes[f] for f in frames}
            first, last = min(boxes), max(boxes)
            # Keep a gain even for a hard cut. When crops are shared, the bbox feather
            # otherwise leaks this member's last frame into a frame past its size cutoff.
            blend = [gains.get(f, 0.0) for f in range(first, last + 1)]
            for left, right in _short_gaps(list(boxes)):
                if left in eligible and right in eligible:
                    blend[left - first + 1:right - first] = [1.0] * (right - left - 1)
            pieces.append(replace(run, boxes=boxes, parts={f: run.parts[f] for f in boxes if f in run.parts},
                                  blend=blend))
    return pieces


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _middle(run: Run):
    xs, ys = zip(*(_centre(b) for b in run.boxes.values()))
    return sorted(xs)[len(xs) // 2], sorted(ys)[len(ys) // 2]


def _shot_changes(small):
    change = (small[1:] - small[:-1]).abs().mean((1, 2))
    flat = small.flatten(1) - small.mean((1, 2))[:, None]
    return change, F.cosine_similarity(flat[1:], flat[:-1], dim=1)


def shot_starts(frames: torch.Tensor) -> list[int]:
    """Locate abrupt changes of composition. Compare at a second scale when grain masks a cut."""
    if len(frames) < 2:
        return [0]
    fine, coarse = [], []
    thumbs = frames[:, ::8, ::8]
    step = at_once(*thumbs.shape[1:3])
    for i in range(1, len(frames), step):
        small = thumbs[i - 1:i + step].to("cpu", torch.float32).mean(-1)
        fine.append(_shot_changes(small))
        coarse.append(_shot_changes(F.avg_pool2d(small, 4, ceil_mode=True)))
    change, alike = map(torch.cat, zip(*fine))
    limit = max(0.04, 6 * float(change.median()))
    cuts = (change > limit) & (alike < SAME_SHOT)
    block_change, block_alike = map(torch.cat, zip(*coarse))
    block_limit = max(0.04, 6 * float(block_change.median()))
    candidates = ~cuts & (alike < SAME_SHOT) & (block_change > block_limit) & (block_alike < SAME_SHOT)
    for last in candidates.nonzero().flatten().tolist():
        first, after = last + 1 - MIN_SHOT_FRAMES, last + MIN_SHOT_FRAMES
        if first < 0 or after >= len(frames) or cuts[first:after].any():
            continue
        # Preserve existing cut positions. A brief flash returns to the same composition across this interval.
        edges = [first, after]
        pair = thumbs[edges].to("cpu", torch.float32).mean(-1)
        _, edge_alike = _shot_changes(F.avg_pool2d(pair, 4, ceil_mode=True))
        cuts[last] = edge_alike[0] < SAME_SHOT
    starts = [0]
    for i in cuts.nonzero().flatten().tolist():
        if i + 1 - starts[-1] >= MIN_SHOT_FRAMES:
            starts.append(i + 1)
    return starts


def _gather(parts: list, labels: torch.Tensor) -> list:
    """A subject's pieces around its largest are the subject, cut up by whatever stands in front of it: one piece. Those
    further off stay apart, or a crop would stretch across the frame between them."""
    main, box = max(parts, key=lambda p: _side(p[1]))
    reach = _side(box) / 2
    near = (box[0] - reach, box[1] - reach, box[2] + reach, box[3] + reach)
    rest = []
    for label, b in parts:
        if label == main:
            continue
        if b[0] < near[2] and b[2] > near[0] and b[1] < near[3] and b[3] > near[1]:
            labels[labels == label] = main
            box = (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
        else:
            rest.append((label, b))
    return [(main, box), *rest]


def _foreground_window(mask: np.ndarray):
    """Bounding slices with room for the two dilations used to label touching pieces."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask[rows[0]:rows[-1] + 1].any(axis=0))
    return (slice(max(0, int(rows[0]) - 2), min(mask.shape[0], int(rows[-1]) + 3)),
            slice(max(0, int(cols[0]) - 2), min(mask.shape[1], int(cols[-1]) + 3)))


def split_regions(masks: torch.Tensor | SAMObjectMask, height: int, width: int, subject: bool = False,
                  exclude: torch.Tensor | PackedMask | None = None, *, label_mode="dense"):
    """Label maps and {frame: [(label, box)]} for the separate pieces of a [frames, h, w] mask. Pieces a
    couple of pixels apart are one face, cut by a strand of hair or the mask's edge."""
    from scipy import ndimage

    step = max(1, min(masks.shape[1:]) // LABEL_SHORT)
    shape = (len(masks), math.ceil(masks.shape[1] / step), math.ceil(masks.shape[2] / step))
    sy, sx = step * height / masks.shape[1], step * width / masks.shape[2]
    labels = None
    if label_mode == "dense":
        labels = torch.zeros(shape, dtype=torch.uint8, device="cpu")
    elif label_mode == "cropped":
        labels = CroppedLabels(shape)
    regions = {}
    connectivity = np.ones((3, 3), dtype=np.bool_)
    batch = at_once(*shape[1:])
    visible = None
    if isinstance(masks, SAMObjectMask):
        batch = min(batch, at_once(*masks.shape[1:]))
        # An all-zero bit plane stays zero after the native bilinear resize.
        visible = masks.packed.any(dim=(1, 2)).cpu().numpy()
    if exclude is not None:
        batch = min(batch, at_once(*exclude.shape[1:]), at_once(*masks.shape[1:]))
    for start in range(0, len(masks), batch):
        if visible is not None and not visible[start:start + batch].any():
            continue
        small = masks[start:start + batch][:, ::step, ::step].cpu() > 0.5
        if exclude is not None:
            protected = sized(exclude[start:start + batch], masks.shape[1:])
            small &= ~protected[:, ::step, ::step]
        for j, m in enumerate(small.numpy()):
            window = _foreground_window(m)
            if window is None:
                continue
            f = start + j
            rows, cols = window
            patch = m[rows, cols]
            # Dilate by two four-neighbour steps for grouping, then retain only the input pixels.
            joined = patch
            for _ in range(2):
                grown = joined.copy()
                grown[1:] |= joined[:-1]
                grown[:-1] |= joined[1:]
                grown[:, 1:] |= joined[:, :-1]
                grown[:, :-1] |= joined[:, 1:]
                joined = grown
            found, count = ndimage.label(joined, structure=connectivity)
            found *= patch
            if count <= 255:
                found = found.astype(np.uint8)
            frame_labels = torch.from_numpy(found)
            parts = []
            objects = ndimage.find_objects(found)
            for i, where in enumerate(objects):
                if where is not None:
                    y, x = where
                    box = ((cols.start + x.start) * sx, (rows.start + y.start) * sy,
                           (cols.start + x.stop) * sx, (rows.start + y.stop) * sy)
                    if _side(box) >= MIN_SIDE:
                        parts.append((i + 1, box))
            if parts:
                regions[f] = _gather(parts, frame_labels) if subject else parts
                if isinstance(labels, CroppedLabels):
                    labels.store(f, frame_labels, objects, rows.start, cols.start)
            if isinstance(labels, torch.Tensor):
                if count > 255 and labels.dtype == torch.uint8:
                    labels = labels.to(torch.int32)
                labels[f, rows, cols] = frame_labels
    return labels, regions


def _inside(a, b) -> float:
    """How much of box a lies in box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def link_regions(regions: dict, shots: list[int], *, min_frames: int = MIN_FRAMES) -> list[Run]:
    """Follow the pieces from frame to frame within each shot. A merged mask can't say where one face ends, so faces
    that touch come and go as one piece: whatever overlaps stays in one run, or a face would change mid-shot as its crop
    changed. Apart from that, a face is found again by where it is and how large, even after being hidden for a moment.
    Numbered in order of appearance."""
    runs, active, shot = [], {}, 0
    for f in sorted(regions):
        here = bisect.bisect(shots, f)
        if here != shot:
            active.clear()
            shot = here
        # Keep the latest sighting with each candidate. Looking up max(run.boxes)
        # for every detection otherwise rescans the entire track on every frame.
        active = {key: pair for key, pair in active.items() if f - pair[1] <= MAX_HIDDEN}
        for part, box in sorted(regions[f], key=lambda p: -_side(p[1])):
            hits = []
            size = _side(box)
            for r, last_frame in active.values():
                if f - last_frame > 2:
                    continue
                last = r.boxes[last_frame]
                touching = max(_inside(box, last), _inside(last, box)) > 0.5
                other_size = _side(last)
                if touching and max(size, other_size) <= MAX_TOUCHING * min(size, other_size):
                    hits.append(r)
            if hits:
                for other in hits[1:]:  # two faces came together
                    for g, b in other.boxes.items():
                        hits[0].add(g, b, other.parts[g])
                    runs.remove(other)
                    del active[id(other)]
                best = hits[0]
            else:
                best, nearest = None, math.inf
                for r, last_frame in active.values():
                    if last_frame == f:
                        continue
                    last = r.boxes[last_frame]
                    far = math.dist(_centre(box), _centre(last))
                    other_size = _side(last)
                    large = max(size, other_size)
                    if far < nearest and far < MAX_CHANGE * large and large <= MAX_CHANGE * min(size, other_size):
                        best, nearest = r, far
            if best is None:
                best = Run({})
                runs.append(best)
            best.add(f, box, [part])
            active[id(best)] = best, f
    runs = sorted((r for r in runs if len(r.boxes) > min_frames), key=lambda r: r.first)
    for i, r in enumerate(runs):
        r.number = i + 1
    return runs


def report(runs: list[Run], max_size: int, *, selection_status: str = "") -> str:
    rows = []
    for r in runs:
        name = f"subject {r.subject}" if r.subject else f"region {r.number}"
        if r.sam_id is not None:
            name += f" (SAM ID {r.sam_id})"
        status = "redraw"
        if r.least > max_size:
            status = "larger than max_size"
        elif any(_side(box) > max_size for box in r.boxes.values()):
            status = "redraw size-selected sections (see crops below)"
        cx, cy = _middle(r)
        rows.append(f"{name}: frames {r.first}-{r.last}, at {round(cx)}, {round(cy)}, {round(r.size)} px, {selection_status or status}")
    return "\n".join(rows) or "nothing in the masks"


# ======================================================================= regions to crops

def canvas(ratio: float, size: int) -> tuple[int, int]:
    """(height, width) with size as the short edge, for a width / height of ratio."""
    size = max(32, (size + 16) // 32 * 32)
    ratio = min(max(ratio, 1 / MAX_RATIO), MAX_RATIO)
    return (size, round(size * ratio / 32) * 32) if ratio >= 1 else (round(size / ratio / 32) * 32, size)


def _canvas_for_track(shape, spans, width, height, *, shared=False):
    """Choose a single aligned aspect that can contain every observed mask inside the frame."""
    low = max(w for w, _ in spans) / height
    high = width / max(h for _, h in spans)
    preferred = shape[1] / shape[0]
    if low <= preferred <= high:
        return shape
    short = min(shape)
    # If no supported aspect fits, minimize the padding required outside the source.
    target = min(max(preferred, low), high)
    longest = int(short * MAX_RATIO)
    if shared:
        longest = max(short, min(longest, MAX_CANVAS))
    candidates = [(short, long) for long in range(short, longest + 1, 32)]
    candidates += [(w, h) for h, w in candidates[1:]]

    def distance(hw):
        ratio = hw[1] / hw[0]
        return max(low / ratio, ratio / high, 1.0), abs(math.log(ratio / target))
    return min(candidates, key=distance)


def padded(bw: float, bh: float, face, context: float, least: float) -> tuple[float, float]:
    """The crop around regions spanning bw x bh, the largest of them face = (w, h): as much room around them as that
    region would have alone. A lone region gets context times itself."""
    return (max(least, bw) + (context - 1) * max(least, face[0]),
            max(least, bh) + (context - 1) * max(least, face[1]))


def fit_crop(bw: float, bh: float, size: int, context: float = CONTEXT, least: float = MIN_SIZE,
             face=None, *, shared=True) -> tuple[float, float, tuple[int, int]]:
    """(crop width, crop height, (canvas height, canvas width)) for regions spanning bw x bh: square around a lone face,
    longer around faces side by side or stacked. A lone region's canvas has size as its short edge; regions sharing a
    crop get a larger canvas, so each is enlarged as much as it would be alone. The crop has the canvas's exact shape,
    so nothing is stretched."""
    w, h = padded(bw, bh, face or (bw, bh), context, least)
    ratio = 1.0 if 1 / SQUARE_WITHIN <= w / h <= SQUARE_WITHIN else w / h
    if shared and face is not None:
        near = canvas(ratio, 1024)
        ch = max(h, w * near[0] / near[1])
        short = min(ch, ch * near[1] / near[0]) * size / (max(least, *face) * context)
        size = max(size, round(short / 32) * 32)
    shape = canvas(ratio, size)
    ratio = shape[1] / shape[0]
    ch = max(h, w / ratio)
    return ch * ratio, ch, shape


def _typical(run: Run):
    x, y = _middle(run)
    half = run.size / 2
    return x - half, y - half, x + half, y + half


def _face(group: list[Run]):
    """The largest region's usual width and height."""
    return (max(sorted(b[2] - b[0] for b in r.boxes.values())[len(r.boxes) // 2] for r in group),
            max(sorted(b[3] - b[1] for b in r.boxes.values())[len(r.boxes) // 2] for r in group))


def _work(group: list[Run], size: int, context: float, least: float) -> tuple[float, int, float]:
    """(canvas pixels times frames, longest canvas edge, longest crop edge in the video) for a group in one crop."""
    boxes = [_typical(r) for r in group]
    bw = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    bh = max(b[3] for b in boxes) - min(b[1] for b in boxes)
    cw, ch, shape = fit_crop(bw, bh, size, context, least, _face(group), shared=len(group) > 1)
    frames = max(r.last for r in group) - min(r.first for r in group) + 1
    return shape[0] * shape[1] * frames, max(shape), max(cw, ch)


def group_runs(runs: list[Run], group_size: int = GROUP_SIZE, size: int = REFINE_SIZE, context: float = CONTEXT,
               least: float = MIN_SIZE) -> list[list[Run]]:
    """Regions that are on screen together and near each other share a crop when that is less work than a crop each,
    the crop is at most group_size pixels of the video across, and its canvas at most MAX_CANVAS. Each keeps the room
    around it and the enlargement it would have alone, so sharing costs nothing in how a face is drawn."""
    groups = []
    for r in sorted(runs, key=lambda r: r.size):
        best, most = None, 0.0
        for g in groups if group_size and not r.subject else ():
            if g[0].subject:
                continue
            first, last = min(o.first for o in g), max(o.last for o in g)
            if min(last, r.last) - max(first, r.first) + 1 < 0.5 * (r.last - r.first + 1):
                continue  # mostly at other times: the crop would be redrawn where it isn't
            apart = _work(g, size, context, least)[0] + _work([r], size, context, least)[0]
            work, edge, across = _work(g + [r], size, context, least)
            if across <= group_size and edge <= MAX_CANVAS and apart - work > max(most, GROUP_SAVING * apart):
                best, most = g, apart - work
        if best is None:
            groups.append([r])
        else:
            best.append(r)
    return groups


def _glide(centres: list) -> list:
    """Centres averaged over a few frames, so what follows them does not take on the mask's jitter."""
    out = []
    for i in range(len(centres)):
        near = centres[max(0, i - 6):i + 7]
        out.append((sum(c[0] for c in near) / len(near), sum(c[1] for c in near) / len(near)))
    return out


def _hold(centres: list, room: list) -> list:
    """One axis of the crop's path: it stays put while what it follows wanders within room, and otherwise moves only as
    far as it has to. A model takes a crop that moves for a camera that moves, and shakes everything around the region."""
    path, at = list(centres), centres[0]
    for order in (range(len(path)), range(len(path) - 1, -1, -1)):
        for i in order:
            at = min(max(at, centres[i] - room[i]), centres[i] + room[i])
            path[i] = at
    return path


def steady_boxes(run: Run) -> dict:
    """A gliding box of steady size. Bridge only short dropouts bounded by two sightings."""
    w = sorted(b[2] - b[0] for b in run.boxes.values())[len(run.boxes) // 2]
    h = sorted(b[3] - b[1] for b in run.boxes.values())[len(run.boxes) // 2]
    frames = range(run.first, run.last + 1)
    seen = sorted(run.boxes)
    active = set(seen)
    for left, right in _short_gaps(seen):
        active.update(range(left + 1, right))
    centres, prev = [], run.boxes[run.first]
    for f in frames:
        prev = run.boxes.get(f, prev)
        centres.append(_centre(prev))
    return {f: (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for f, (cx, cy) in zip(frames, _glide(centres))
            if f in active}


def smallest(height: int, width: int) -> float:
    """MIN_SIZE for a video this large: a face is as many pixels smaller as the video is."""
    return MIN_SIZE * max(height, width) / 2560


def _tracking_room(crop_side, region_side, canvas_side):
    room = max(0.0, crop_side - region_side) / 4
    magnification = canvas_side / crop_side
    # Limit the extra displacement introduced by magnification to one H3 VAE cell.
    if magnification > 1:
        room = min(room, 16 / (magnification - 1))
    return room


def _origin_in_frame(origin, side, frame_side):
    remaining = frame_side - side
    return min(max(origin, min(0, remaining)), max(0, remaining))


def _plan_crop(group, height, width, size, context, paste, grow, feather, number):
    """Plan the requested context and follow the regions within this shot before fitting the source to the canvas."""
    first, last = min(r.first for r in group), max(r.last for r in group)
    frames = list(range(first, last + 1))
    union = {}
    for f in frames:
        bs = [r.boxes[f] for r in group if f in r.boxes]
        if bs:
            union[f] = (max(0, min(b[0] for b in bs)), max(0, min(b[1] for b in bs)),
                        min(width, max(b[2] for b in bs)), min(height, max(b[3] for b in bs)))
    spans = sorted((b[2] - b[0], b[3] - b[1]) for b in union.values())
    middle = spans[len(spans) // 2]
    least = smallest(height, width)
    face = _face(group)
    shape = fit_crop(*middle, size, context, least, face, shared=len(group) > 1)[2]
    w, h = padded(*middle, face, context, least)
    if w > width or h > height:  # what the frame cuts off one way is no reason to lose the other way too
        shape = canvas(min(w, width) / min(h, height), size)
    shape = _canvas_for_track(shape, spans, width, height, shared=len(group) > 1)
    crop, support = _track_crop(group, frames, union, shape, face, height, width, context, least, paste, grow, feather, number)
    if any(cw > width + 1e-6 or ch > height + 1e-6 for _, _, cw, ch in crop.pos.values()):
        # A track can turn from wide to tall. Its bare masks may fit a wide canvas
        # while the grown outlines need a squarer one to avoid sampling padded pixels.
        spans = [(r - l, b - t) for l, t, r, b in support.values()]
        fitted = _canvas_for_track(shape, spans, width, height, shared=len(group) > 1)
        if fitted != shape:
            crop, _ = _track_crop(group, frames, union, fitted, face, height, width, context, least, paste, grow, feather, number)
    return crop


def _track_crop(group, frames, union, shape, face, height, width, context, least, paste, grow, feather, number):
    ratio = shape[1] / shape[0]
    centres, spans, heights, prev, largest = [], [], [], next(iter(union.values())), face
    for f in frames:
        prev = union.get(f, prev)
        here = [r.boxes[f] for r in group if f in r.boxes]
        if here:  # the largest face this frame, so a face growing in a push-in keeps its room
            largest = (max(b[2] - b[0] for b in here), max(b[3] - b[1] for b in here))
        centres.append(_centre(prev))
        spans.append((prev[2] - prev[0], prev[3] - prev[1]))
        pw, ph = padded(prev[2] - prev[0], prev[3] - prev[1], largest, context, least)
        heights.append(max(ph, pw / ratio))
    # A sustained wide view can occupy less than half of a push-in. Holding the
    # largest box for that whole shot would starve the distant target of detail.
    small = sorted(heights)[len(heights) // 10]
    if max(heights) <= small * STEADY:
        heights = [max(heights)] * len(frames)
    else:
        heights = [sum(heights[max(0, i - 12):i + 13]) / len(heights[max(0, i - 12):i + 13]) for i in range(len(frames))]
    # sizes and places stay fractional: a crop that grows in a push-in, rounded to whole pixels, would change scale by a
    # different error each frame, and that shake comes back on the way out as the redrawn region wobbling against the rest
    sizes = []
    for ch, (bw, bh) in zip(heights, spans):
        # A sudden change of pose can be larger than the smoothed crop on this frame.
        ch = max(ch, bh, bw / ratio)
        scale = min(1.0, width / (ch * ratio), height / ch)
        # A virtual window may span the frame edge when no supported canvas aspect fits.
        # window() extends edge colours there; paste_crop() writes only visible pixels.
        ch = max(bh, bw / ratio, min(round(ch * scale, 3), height, width / ratio))
        sizes.append((ch * ratio, ch))
    # half of the margin is room to wander, the other half is what stays around the region
    canvas_w, canvas_h = (shape[1], shape[0]) if len(group) == 1 else (0, 0)
    xs = _hold([c[0] for c in centres], [_tracking_room(s[0], b[0], canvas_w) for s, b in zip(sizes, spans)])
    ys = _hold([c[1] for c in centres], [_tracking_room(s[1], b[1], canvas_h) for s, b in zip(sizes, spans)])
    pos = {}
    for f, (cx, cy), (cw, ch) in zip(frames, _glide(list(zip(xs, ys))), sizes):
        x = _origin_in_frame(round(cx - cw / 2, 3), cw, width)
        y = _origin_in_frame(round(cy - ch / 2, 3), ch, height)
        if f in union:
            # Gliding past a fast hand or a turn must still leave its whole current mask in the crop.
            left, top, right, bottom = union[f]
            x = min(max(x, right - cw), left)
            y = min(max(y, bottom - ch), top)
        pos[f] = (x, y, cw, ch)
    crop = Crop(group, frames, pos, shape, number=number)
    support = _fit_context_to_canvas(crop, union, centres, paste, grow, feather, context, height, width)
    return crop, support


def _feather_sigma(region_size, feather):
    return max(1.0, region_size * feather) if feather else 0.0


def _gaussian_radius(sigma):
    return max(1, math.ceil(3 * sigma))


def _resting_centres(bounds):
    """Hold the camera inside the middle half of each feasible interval, leaving room to smooth its path."""
    return _hold([(low + high) / 2 for low, high in bounds],
                 [max(0.0, high - low) / 4 for low, high in bounds])


def _fit_context_to_canvas(crop, boxes, centres, paste, grow, feather, context, height, width):
    """Ease from a wide to a closer composition while preserving the edit support and its feather in source pixels."""
    h, w = crop.shape
    requested = crop.pos
    single = len(crop.group) == 1
    usual = sorted(p[3] for p in requested.values())[len(requested) // 2]
    scales = {f: p[3] / usual for f, p in requested.items()}
    region_size = max(run.size for run in crop.group)
    steady = [steady_boxes(run) for run in crop.group] if paste == "bbox" else []
    support = {}
    for f, (x, y, cw, ch) in requested.items():
        visible = [boxes[f]] if f in boxes else []
        visible.extend(track[f] for track in steady if f in track)
        if not visible:
            continue
        size = region_size * scales[f]
        # A real background pixel beyond the grown contour anchors both its fractional
        # edge and the inward RGB feather. Only the sampling Gaussian extends outward.
        border = _gaussian_radius(_feather_sigma(size, feather)) if feather and (grow or paste == "bbox") else 1
        margin = math.ceil(size * grow) + border
        left = max(0, min(b[0] for b in visible) - margin)
        top = max(0, min(b[1] for b in visible) - margin)
        right = min(width, max(b[2] for b in visible) + margin)
        bottom = min(height, max(b[3] for b in visible) + margin)
        support[f] = left, top, right, bottom
        if x <= left and y <= top and right <= x + cw and bottom <= y + ch:
            continue
        # Preserve the canvas aspect even when containing the visible outline requires
        # a virtual border on the other axis. window() already handles that padding.
        nh = max(ch, bottom - top, (right - left) * h / w)
        nw = max(cw, nh * w / h)
        x = _origin_in_frame(x - (nw - cw) / 2, nw, width)
        y = _origin_in_frame(y - (nh - ch) / 2, nh, height)
        requested[f] = (min(max(x, right - nw), left), min(max(y, bottom - nh), top), nw, nh)
        if nh != ch:
            crop.mask_scales = scales
    fractions = []
    for _, _, cw, ch in requested.values():
        gain = min(w / cw, h / ch)
        scale = min(1.0, gain)
        if single and gain < 2 and context > 1.5:
            # At 2x the preferred view still fits. Tighten continuously toward the
            # close framing, keeping a quarter-region margin on each side where possible.
            close = min(scale, 1.5 / context)
            scale = max(close, gain * (1 - gain / 4))
        fractions.append(scale)
    if min(fractions) >= 1.0:
        return support
    crop.mask_scales = scales
    x_bounds, y_bounds = [], []
    for i, (f, (cx, cy)) in enumerate(zip(crop.frames, _glide(centres))):
        # Ease into the cap over the same 25-frame neighbourhood used for crop size.
        neighbours = fractions[max(0, i - 12):i + 13]
        scale = min(fractions[i], sum(neighbours) / len(neighbours))
        x, y, cw, ch = requested[f]
        if scale >= 1.0:
            if single:
                x_bounds.append((x + cw / 2, x + cw / 2))
                y_bounds.append((y + ch / 2, y + ch / 2))
            continue
        if f in support:
            left, top, right, bottom = support[f]
            scale = min(1.0, max(scale, (right - left) / cw, (bottom - top) / ch))
        nw, nh = cw * scale, ch * scale
        # Keep the subject at the same relative position within the retained context.
        nx = x + (min(max(cx, x), x + cw) - x) * (1 - scale)
        ny = y + (min(max(cy, y), y + ch) - y) * (1 - scale)
        if f in support:
            nx = min(max(nx, right - nw), left)
            ny = min(max(ny, bottom - nh), top)
        crop.pos[f] = (nx, ny, nw, nh)
        if not single:
            continue
        xlo, xhi, ylo, yhi = x, x + cw - nw, y, y + ch - nh
        if f in support:
            xlo, xhi = max(xlo, right - nw), min(xhi, left)
            ylo, yhi = max(ylo, bottom - nh), min(yhi, top)
        x_bounds.append((xlo + nw / 2, xhi + nw / 2))
        y_bounds.append((ylo + nh / 2, yhi + nh / 2))

    if single:
        # Allow the camera to rest inside the feasible area instead of riding the
        # outermost feather pixel as the segmentation moves from frame to frame.
        path = _glide(list(zip(_resting_centres(x_bounds), _resting_centres(y_bounds))))
        for f, (cx, cy), (left, right), (top, bottom) in zip(crop.frames, path, x_bounds, y_bounds):
            if left == right and top == bottom:
                continue
            _, _, nw, nh = crop.pos[f]
            crop.pos[f] = (_origin_in_frame(min(max(cx, left), right) - nw / 2, nw, width),
                           _origin_in_frame(min(max(cy, top), bottom) - nh / 2, nh, height), nw, nh)
    return support


@dataclass
class Crop:
    """One crop through its frames, which follow one another: the regions in it, where it lies in the video at each
    frame, the canvas it is redrawn on, and what of it is pasted back."""
    group: list
    frames: list
    pos: dict                     # frame -> (x0, y0, width, height) in video pixels, fractions kept
    shape: tuple                  # the canvas, (height, width)
    number: int = 0               # among the crops of one video, from 0
    weights: BlendWeights | torch.Tensor | None = None  # sampling footprint on the largest box's grid
    parts: list = field(default_factory=list)  # bit-packed alignment masks on the canvas for a shared crop
    paste_weights: BlendWeights | None = None  # only when faces sharing a crop need different temporal strengths
    source_mask: torch.Tensor | SAMObjectMask | BlendWeights | None = None  # exact support for zero expansion
    native_transition: bool = False  # the sampler already returns boundary frames close to their source
    mask_scales: dict | None = None  # source-pixel growth and feather keep their scale when we trim context
    edge_tapers: dict | None = None  # internal crop edges reached by a reference replacement's spatial feather
    native_spatial: bool = False  # spatial feather is applied in the sampler
    sampling_weights: BlendWeights | None = None  # includes any per-region denoise gains
    image_weights: BlendWeights | None = None  # RGB alpha before per-region temporal gains

    @property
    def subject(self) -> int:
        return self.group[0].subject if self.group else 0

    @property
    def who(self) -> str:
        if len(self.group) == 1 and self.group[0].sam_id is not None:
            return f"region {self.group[0].number} (SAM ID {self.group[0].sam_id})"
        return f"subject {self.subject}" if self.subject else f"regions {sorted(r.number for r in self.group)}"

    @property
    def text(self) -> str:
        short = sorted(min(p[2], p[3]) for p in self.pos.values())
        wide, tall = round(max(p[2] for p in self.pos.values())), round(max(p[3] for p in self.pos.values()))
        least, most = min(self.shape) / short[-1], min(self.shape) / short[0]
        return (f"{self.who}, frames {self.frames[0]}-{self.frames[-1]}, crop up to {wide} x {tall}, redrawn at "
                f"{self.shape[1]} x {self.shape[0]}, source-to-canvas scale {least:.1f}{'' if short[0] == short[-1] else f'-{most:.1f}'}x")


def crop_window(group: list[Run], height: int, width: int, size: int = REFINE_SIZE, context: float = CONTEXT,
                *, paste="mask", grow=GROW, feather=FEATHER):
    crop = _plan_crop(group, height, width, size, context, paste, grow, feather, 0)
    return crop.frames, crop.pos, crop.shape


def plan_crops(groups: list, height: int, width: int, size: int = REFINE_SIZE, context: float = CONTEXT,
               *, paste="mask", grow=GROW, feather=FEATHER) -> list[Crop]:
    return [_plan_crop(g, height, width, size, context, paste, grow, feather, i) for i, g in enumerate(groups)]


# ======================================================================= pixels in and out of a crop

def _gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable blur of [n, 1, h, w]."""
    r = _gaussian_radius(sigma)
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def _dilate(x: torch.Tensor, kernel: int, *, binary=False) -> torch.Tensor:
    """Square maximum filter for [n, 1, h, w]. CPU binary masks use a sliding maximum for wide kernels."""
    if binary and x.device.type == "cpu" and kernel > 1:
        from scipy.ndimage import maximum_filter
        return torch.from_numpy(maximum_filter(x.numpy(), size=(1, 1, kernel, kernel), mode="nearest"))
    x = F.max_pool2d(x, (kernel, 1), stride=1, padding=(kernel // 2, 0))
    return F.max_pool2d(x, (1, kernel), stride=1, padding=(0, kernel // 2))


def _px(v: float) -> int:
    """A fractional length as a whole number of cells, at least one."""
    return max(1, round(v))


def _inner_feather(mask: torch.Tensor, sigma: float, *, paste_radius=None) -> torch.Tensor:
    """Fade towards the edge from inside. Keep a usable centre even in a narrow finger or strand."""
    from scipy import ndimage

    bits = mask.numpy()
    rows = np.flatnonzero(bits.any(axis=1))
    if not len(rows):
        return mask.float()
    cols = np.flatnonzero(bits.any(axis=0))
    # One real background pixel around the work area suffices for the distance transform.
    roi = (slice(max(0, rows[0] - 1), rows[-1] + 2), slice(max(0, cols[0] - 1), cols[-1] + 2))
    active = bits[roi]
    if active.all():
        return mask.float()

    def span_width(lines):
        # Consecutive selected pixels on this row. An edge of the image continues the visible run.
        count = lines.shape[1]
        x = np.arange(count, dtype=np.int32)
        left = np.maximum.accumulate(np.where(lines, -1, x), axis=1)
        right = np.minimum.accumulate(np.where(lines, count, x)[:, ::-1], axis=1)[:, ::-1]
        width = right - left - 1
        width += np.where((left < 0) | (right == count), width, 0)
        return width

    radius = 2 * sigma
    if paste_radius is None or paste_radius + .5 < radius:
        width = np.minimum(span_width(active), span_width(active.T).T)
        if paste_radius is not None:
            # A rounded tip can be one pixel wide on a single row. Consult its
            # immediate neighbours without reaching across gaps to other regions.
            width = ndimage.maximum_filter(width, size=3)
        # A true strand still needs a visible centre. A grown region already
        # contains at least the radius of the disk used to expand it.
        radius = np.clip((width + 1) // 2 - .5, max(.75, (paste_radius or 0) + .5), radius)
    depth = ndimage.distance_transform_edt(active)
    t = np.clip((depth - 0.5) / radius, 0, 1)
    alpha = (t * t * (3 - 2 * t)).astype(np.float32)
    # on_canvas treats quantized weights above two as active. Keep the mask's boundary
    # eligible for sampling even when its visible contribution is barely one percent.
    if paste_radius is None:
        np.maximum(alpha, 3 / 255, out=alpha, where=active)
    out = torch.zeros_like(mask, dtype=torch.float32)
    out[roi] = torch.from_numpy(alpha)
    return out


def _grow_outline(mask: torch.Tensor, radius: float, *, rectangle=False, image_sigma=0.):
    """Offset a source contour and optionally return its inward RGB feather on the same pixel grid."""
    from scipy import ndimage

    bits = mask.numpy()
    rows = np.flatnonzero(bits.any(axis=1))
    if not len(rows) or not radius:
        if image_sigma:
            return mask, _inner_feather(mask, image_sigma, paste_radius=0)
        return mask.float()
    cols = np.flatnonzero(bits.any(axis=0))
    border = math.ceil(radius) + int(bool(image_sigma))
    roi = (slice(max(0, rows[0] - border), rows[-1] + border + 1),
           slice(max(0, cols[0] - border), cols[-1] + border + 1))
    outside = ~bits[roi]
    distance = (ndimage.distance_transform_cdt(outside, metric="chessboard") if rectangle
                else ndimage.distance_transform_edt(outside))
    base = torch.zeros_like(mask, dtype=torch.float32)
    base[roi] = torch.from_numpy(np.clip(1 + radius - distance, 0, 1).astype(np.float32))
    if not image_sigma:
        return base

    # Interpolate between actual grown contours. Thresholding fractional coverage
    # at zero shifts the entire feather one pixel at once during a zoom. Measuring
    # from the ungrown outline instead would leave ghosts of holes that have closed.
    def at(r):
        return _inner_feather(torch.from_numpy(distance <= r + .5), image_sigma, paste_radius=r)

    lower = math.floor(radius)
    ramp = at(lower)
    if radius > lower:
        ramp.lerp_(at(lower + 1), radius - lower)
    image = torch.zeros_like(base)
    image[roi] = torch.minimum(ramp, base[roi])
    return base, image


@gpu_first
def paste_mask(group: list[Run], frames: list[int], pos: dict, height: int, width: int, paste: str = "mask",
               grow: float = GROW, feather: float = FEATHER, keep: torch.Tensor | PackedMask | None = None, *,
               quantized: bool = False, compress: bool = False, mask_scales=None, edge_tapers=None,
               image_feather=None, region_size=None, device):
    """Sampling weights and, when requested, RGB alpha derived from the same grown source-pixel outline."""
    steady = [steady_boxes(r) for r in group] if paste == "bbox" else []
    grid = max(_px(p[3]) for p in pos.values()), max(_px(p[2]) for p in pos.values())
    usual = sorted(p[3] for p in pos.values())[len(pos) // 2]
    size = max(r.size for r in group) if region_size is None else region_size

    def region(t, f):  # the crop of a mask of any size, as nearest scaling to the frame would give, without scaling all of it
        x0, y0, cw, ch = pos[f]
        gh, gw = _px(ch), _px(cw)
        mh, mw = t.shape[1:]
        rows = ((y0 + (torch.arange(gh) + 0.5) * ch / gh) * mh / height).long().clamp(0, mh - 1)
        cols = ((x0 + (torch.arange(gw) + 0.5) * cw / gw) * mw / width).long().clamp(0, mw - 1)
        if isinstance(t, (CroppedLabels, PackedMask)):
            return t.sample(f, rows, cols)
        return t[f][rows[:, None], cols]

    def cut_mask(f):
        x0, y0, cw, ch = pos[f]
        gh, gw = _px(ch), _px(cw)  # this frame's crop on a grid of about one cell per pixel, spanning it exactly
        m = torch.zeros(gh, gw, dtype=torch.bool)
        if paste == "bbox":
            for boxes in steady:
                if f in boxes:
                    a, b, c, d = ((v - o) * n / s for v, o, n, s in
                                  zip(boxes[f], (x0, y0, x0, y0), (gw, gh, gw, gh), (cw, ch, cw, ch)))
                    m[max(round(b), 0):max(round(d), 0), max(round(a), 0):max(round(c), 0)] = True
        else:
            for r in group:
                parts = r.parts.get(f, ())
                if parts:
                    labels = region(r.labels, f)
                    for part in parts:
                        m |= labels == part
        return m

    def protection(f, image_sigma):
        # A separate subject always owns its four-pixel safety margin. Ease RGB
        # into the margin from the editable side, leaving the sampling lock hard.
        from scipy import ndimage

        blocked = _dilate((region(keep, f) > .5)[None, None].float(), 9, binary=True)[0]
        allowed = 1 - blocked
        if not image_sigma:
            return allowed
        if not blocked.any():
            return allowed.expand(2, -1, -1)
        distance = ndimage.distance_transform_edt(allowed[0].numpy())
        t = np.clip((distance - .5) / (2 * image_sigma), 0, 1)
        fade = torch.from_numpy((t * t * (3 - 2 * t)).astype(np.float32))
        return torch.stack((allowed[0], fade))

    keys = []
    for f in frames:
        _, _, cw, ch = pos[f]
        here = size * ch / usual if mask_scales is None else size * mask_scales[f]
        sigma = _feather_sigma(here, feather)
        active_boxes = tuple(f in boxes for boxes in steady)
        image_sigma = _feather_sigma(here, image_feather) if image_feather else 0.
        keys.append((_px(ch), _px(cw), sigma, image_sigma, here * grow, active_boxes))
    dims = (len(frames), *grid)
    padded_frames = {i for i, f in enumerate(frames)
                     if (p := pos[f])[0] < 0 or p[1] < 0 or p[0] + p[2] > width or p[1] + p[3] > height}
    # Only the hard contours are identical. Sampling has its own support floor and curve.
    shared = not edge_tapers and image_feather == feather == 0
    channels = 2 if image_feather is not None and not shared else 1
    outputs = [BlendWeights(dims) if compress else torch.empty(dims, dtype=torch.uint8 if quantized else torch.float32,
                                                                device="cpu")
               for _ in range(channels)]
    tail, written = None, 0
    for i, j in stretches(keys, max(1, at_once(*grid) // channels)):
        gh, gw, sigma, image_sigma, radius, active_boxes = keys[i]
        # Build both contours in a single CPU buffer. Only reuse an identical
        # outline within this scale, before applying frame-specific protection.
        inward = paste == "mask" and grow == 0 and sigma > 0
        w = torch.empty((j - i, channels, gh, gw), dtype=torch.float32, device="cpu")
        previous = None
        for k, f in enumerate(frames[i:j]):
            mask = cut_mask(f)
            if previous is not None and torch.equal(mask, previous):
                w[k].copy_(w[k - 1])
                continue
            previous = mask
            if image_sigma:
                base, image = _grow_outline(mask, radius, rectangle=paste == "bbox", image_sigma=image_sigma)
            else:
                base = image = _grow_outline(mask, radius, rectangle=paste == "bbox") if radius else mask
            w[k, 0].copy_(_inner_feather(mask, sigma) if inward else base)
            if channels == 2:
                w[k, 1].copy_(image)
        # The default paste path is already on the source grid. Avoid a GPU
        # round trip just to quantize and compress CPU distance transforms.
        blur = sigma > 0 and not inward
        if blur or edge_tapers or (gh, gw) != grid:
            w = w.to(device)
        if blur:
            w[:, :1] = _gaussian(w[:, :1], sigma)
        if edge_tapers:
            # The grown edit may fill a tight crop. Give the sampler source context at an
            # internal crop edge, within the available space outside the tracked box.
            for layer, f in zip(w[:, 0], frames[i:j]):
                for side, fraction, strength in edge_tapers.get(f, ()):
                    axis = layer if side < 2 else layer.T
                    extent = fraction * axis.shape[1]
                    count = min(axis.shape[1], math.ceil(extent))
                    t = ((torch.arange(count, device=device) + .5) / extent).clamp_max_(1)
                    gain = 1 - strength * (1 - t.square() * (3 - 2 * t))
                    if side % 2:
                        axis[:, -count:] *= gain.flip((0,))
                    else:
                        axis[:, :count] *= gain
        if keep is not None and paste != "bbox":
            allowed = torch.stack([protection(f, image_sigma) for f in frames[i:j]])
            w.mul_(allowed.to(w.device))
        if (gh, gw) != grid:
            w = F.interpolate(w, size=grid, mode="bilinear", align_corners=False)
        raw = w.cpu()
        # Smooth movement only while the same boxes are present. A new box in a shared
        # crop must not leak backwards or fade the already visible box.
        if paste == "bbox":
            at_start = i == 0 or keys[i - 1][-1] != active_boxes
            at_end = j == len(frames) or keys[j][-1] != active_boxes
            blocks = [raw[:1].expand(2, -1, -1, -1) if at_start else tail, raw]
            if at_end:
                blocks.append(raw[-1:].expand(2, -1, -1, -1))
            held = torch.cat(blocks)
            tail = held[-4:].clone()
            n = len(held) - 4
            if n <= 0:
                continue
            raw = sum(held[k:k + n] for k in range(5)).div_(5)
            if keep is not None:
                # A subject can move into a stationary box during its five-frame
                # average. Lock it on the output frame, including in the sampler.
                for k, weight in enumerate(raw, written):
                    allowed = protection(frames[k], keys[k][3])
                    weight.mul_(F.interpolate(allowed[None], grid, mode="nearest-exact")[0])
        if padded_frames:
            # Exclude the virtual border after spatial and temporal feathering, on each frame's final grid.
            for offset, weight in enumerate(raw):
                if written + offset in padded_frames:
                    x, y, cw, ch = pos[frames[written + offset]]
                    gh_out, gw_out = grid
                    l = max(0, math.ceil(-x * gw_out / cw - 0.5))
                    t = max(0, math.ceil(-y * gh_out / ch - 0.5))
                    r = max(0, math.ceil((width - x) * gw_out / cw - 0.5))
                    b = max(0, math.ceil((height - y) * gh_out / ch - 0.5))
                    weight[:, :t] = 0
                    weight[:, b:] = 0
                    weight[:, :, :l] = 0
                    weight[:, :, r:] = 0
        if quantized or compress:
            raw.mul_(255).round_()
        for channel, out in enumerate(outputs):
            if compress:
                out.append(raw[:, channel].byte())
            else:
                out[written:written + len(raw)].copy_(raw[:, channel])
        written += len(raw)
    if image_feather is None:
        return outputs[0]
    return outputs[0], outputs[-1]


@gpu_first
def on_canvas(weights: torch.Tensor | BlendWeights, shape, *, span=None, packed=False, device):
    """[n, H, W] bool: where blend weights ([n, gh, gw] uint8) let anything through, on the canvas."""
    step = min(at_once(*shape), at_once(*weights.shape[1:]))
    first, stop, _ = (span or slice(None)).indices(weights.shape[0])
    dims = (stop - first, *shape)
    out = PackedMask.empty(dims) if packed else torch.empty(dims, dtype=torch.bool, device="cpu")
    for i in range(first, stop, step):
        block = weights[i:min(i + step, stop)]
        resized = F.interpolate(block[:, None].to(device, torch.float32), size=tuple(shape),
                                mode="bilinear", align_corners=False)
        bits = (resized[:, 0] > 2).cpu()
        if packed:
            out.write(i - first, bits)
        else:
            out[i - first:i - first + len(bits)].copy_(bits)
    return out


def _cover(box, height: int, width: int) -> tuple[int, int, int, int]:
    """(ax, ay, bx, by): the whole pixels a fractional box (x0, y0, w, h) touches, within the frame."""
    x0, y0, w, h = box
    return (max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0),
            min(int(math.ceil(x0 + w)), width), min(int(math.ceil(y0 + h)), height))


def _grid(box, hw, span, device) -> torch.Tensor:
    """grid_sample coordinates [1, h, w, 2] for an output of hw covering box (x0, y0, w, h), read from a picture that
    spans span (ax, ay, bx, by), all in the same pixels."""
    x0, y0, bw, bh = box
    ax, ay, bx, by = span
    xs = (x0 + (torch.arange(hw[1], device=device, dtype=torch.float32) + 0.5) * bw / hw[1] - ax) / (bx - ax) * 2 - 1
    ys = (y0 + (torch.arange(hw[0], device=device, dtype=torch.float32) + 0.5) * bh / hw[0] - ay) / (by - ay) * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], -1)[None]


def _shrunk(x: torch.Tensor, hw) -> torch.Tensor:
    """[n, c, h, w] filtered down towards hw where it is larger, as a resize with antialias would, so sampling it does not
    alias. It spans the same area as before."""
    h, w = max(1, min(x.shape[2], hw[0])), max(1, min(x.shape[3], hw[1]))
    if (h, w) == tuple(x.shape[2:]):
        return x
    return F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False, antialias=True)


def window(images: torch.Tensor, box, hw, device=None) -> torch.Tensor:
    """The fractional box (x0, y0, w, h) of images [n, H, W, c], resampled to hw: what a crop and resize would give,
    without rounding the box to whole pixels. On device, if one is given."""
    span = _cover(box, images.shape[1], images.shape[2])
    part = images[:, span[1]:span[3], span[0]:span[2]]
    part = (part if device is None else part.to(device)).float().movedim(-1, 1)
    part = _shrunk(part, (round(part.shape[2] * hw[0] / box[3]), round(part.shape[3] * hw[1] / box[2])))
    grid = _grid(box, hw, span, part.device).expand(len(part), -1, -1, -1)
    return F.grid_sample(part, grid, mode="bicubic", padding_mode="border", align_corners=False).movedim(1, -1)


def crop_stretches(frames, pos, hw, image_hw):
    """Limit both the canvas and the whole pixels touched in the source (a 448 canvas can cover a 4K frame)."""
    boxes = [pos[f] for f in frames]
    covers = (_cover(box, *image_hw) for box in boxes)
    pixels = max(hw[0] * hw[1], max((bx - ax) * (by - ay) for ax, ay, bx, by in covers))
    return stretches(boxes, max(1, AT_ONCE // pixels))


@gpu_first
def windows(images: torch.Tensor, frames: list, pos: dict, hw, *, device) -> torch.Tensor:
    """A crop's frames cut from the video and enlarged: [n, h, w, 3] in half precision, which is half the memory and
    finer than the 8 bits a video has."""
    out = torch.empty((len(frames), *hw, images.shape[-1]), dtype=torch.float16, device="cpu")
    for i, j in crop_stretches(frames, pos, hw, images.shape[1:3]):
        part = window(images[frames[i]:frames[i] + j - i], pos[frames[i]], hw, device)
        out[i:j].copy_(part.clamp_(0, 1).half())
        del part
    return out


def _warped(x: torch.Tensor, p: torch.Tensor, centre: torch.Tensor, mode: str = "bilinear", *, relative=None) -> torch.Tensor:
    """[n, c, h, w] with each frame read at centre + (1 + s)(q - centre) + (dy, dx) for its p = (dy, dx, s): a shift and
    a change of size about centre ([n, 2] as y, x, in pixels)."""
    n, _, h, w = x.shape
    cy, cx = centre[:, 0, None, None], centre[:, 1, None, None]
    if relative is None:
        dy = torch.arange(h, device=x.device, dtype=torch.float32)[None, :, None] + 0.5 - cy
        dx = torch.arange(w, device=x.device, dtype=torch.float32)[None, None, :] + 0.5 - cx
    else:
        dy, dx = relative
    k = 1 + p[:, 2, None, None]
    # Normalize the row and column vectors before broadcasting them across the image.
    sy = (cy + k * dy + p[:, 0, None, None]) / h * 2 - 1
    sx = (cx + k * dx + p[:, 1, None, None]) / w * 2 - 1
    grid = torch.stack([sx.expand(n, h, w), sy.expand(n, h, w)], -1)
    return F.grid_sample(x, grid, mode=mode, padding_mode="border", align_corners=False)


def offsets(before: torch.Tensor, after: torch.Tensor, weight: torch.Tensor, levels: int = 4, iters: int = 8):
    """(p [n, 3], centre [n, 2]): where to read each frame of after, as _warped does, so that it lies over before (all
    [n, 1, h, w]; weight says where to look, and its middle is the centre a size change is about). Least squares on
    the brightness, coarse to fine, so a move of several pixels is found as well as a fraction of one, and a region
    redrawn a little larger or smaller is put back at its size."""
    n, _, h, w = before.shape
    ys = torch.arange(h, device=before.device, dtype=torch.float32)[:, None] + 0.5
    xs = torch.arange(w, device=before.device, dtype=torch.float32)[None] + 0.5
    mass = weight[:, 0].sum((1, 2)).clamp(min=1e-6)
    centre = torch.stack([(weight[:, 0] * ys).sum((1, 2)) / mass, (weight[:, 0] * xs).sum((1, 2)) / mass], 1)
    p = torch.zeros(n, 3, device=before.device)
    for level in range(levels - 1, -1, -1):
        s = 2 ** level
        b, a, wt = ((F.avg_pool2d(t, s) if s > 1 else t) for t in (before, after, weight))
        b, a, wt = _gaussian(b, 1.0)[:, 0], _gaussian(a, 1.0), wt[:, 0]
        c = centre / s
        yy = torch.arange(b.shape[1], device=b.device, dtype=torch.float32)[None, :, None] + 0.5 - c[:, 0, None, None]
        xx = torch.arange(b.shape[2], device=b.device, dtype=torch.float32)[None, None, :] + 0.5 - c[:, 1, None, None]
        for iteration in range(iters):
            q = torch.stack([p[:, 0] / s, p[:, 1] / s, p[:, 2]], 1)
            wa = _warped(a, q, c, relative=(yy, xx))[:, 0]
            if s == 1 and iteration == 0:
                # The coarse fit accounts for global motion. At full resolution
                # a blinking eye or a speaking mouth should not pull the whole face.
                wt = wt / (1 + ((wa - b) * (255 / 4)).square())
            gy, gx = torch.gradient(wa, dim=(1, 2))
            J = torch.stack([gy, gx, gy * yy + gx * xx], 1)
            del gy, gx
            # One weighted Jacobian serves both normal equations.
            J = J.flatten(2)
            weighted = J * wt.flatten(1)[:, None]
            A = torch.bmm(weighted, J.transpose(1, 2))
            v = torch.bmm(weighted, wa.neg_().add_(b).flatten(1)[:, :, None]).squeeze(-1)
            del J, weighted, wa
            tr = A.diagonal(dim1=1, dim2=2).sum(1)
            ok = torch.linalg.det(A) > 1e-12 * tr ** 3 + 1e-30
            A = torch.where(ok[:, None, None], A, torch.eye(3, device=A.device).expand_as(A))
            step = torch.linalg.solve(A, v) * ok[:, None]
            p = p + torch.stack([step[:, 0] * s, step[:, 1] * s, step[:, 2]], 1)
            dy, dx, scale = step.abs().amax(0).tolist()
            if dy < 0.01 and dx < 0.01 and scale < 1e-4:
                break
    return p, centre


def _alignment_float(pixels, device):
    # Upload the original half pixels or binary masks, then convert on CUDA. A blocking
    # dtype-changing copy can expand the CPU input to FP32 before it crosses the bus.
    return pixels.to(device, torch.float32, non_blocking=torch.device(device).type == "cuda")


def _alignment_detail(luma, *, coarse=False):
    """Keep local structure for registration. A change of exposure is not a camera move."""
    small = F.avg_pool2d(luma, 4)
    light = F.avg_pool2d(F.pad(small, (3, 3, 3, 3), mode="replicate"), 7, 1)
    if coarse:
        return small - light
    return luma - F.interpolate(light, size=luma.shape[-2:], mode="bilinear", align_corners=False)


def _fit_alignment(b, a, area):
    h, w = a.shape[-2:]
    wt = _alignment_float(area, a.device)[:, None]
    wt = _dilate(wt, 9, binary=True) if area.dtype == torch.bool else F.max_pool2d(wt, 9, 1, 4)
    wt = _gaussian(wt, max(h, w) * 0.02)
    p, centre = offsets(b, a, wt)
    r0 = (wt * (a - b) ** 2).sum((1, 2, 3))
    r1 = (wt * (_warped(a, p, centre) - b) ** 2).sum((1, 2, 3))
    reach = (wt[:, 0] > 0.5).flatten(1).float().sum(1).sqrt() / 2
    edge = p[:, :2].abs().amax(1) + p[:, 2].abs() * reach
    # A new silhouette on a featureless surface has no matching points. Do
    # not let the optimizer move it just to push a high-contrast edge away.
    axes = (1, 2, 3)
    signal = torch.minimum((wt * b.square()).sum(axes), (wt * a.square()).sum(axes))
    usable = signal > wt.sum(axes) / 255**2
    return p, centre, wt, reach, usable & (r1 < r0) & (edge >= .05)


def _structure_changed(before, after, areas, device, step):
    """Check each region's detail independently. Most redraws show enough change in the first frame."""
    start = 0
    while start < len(after):
        stop = min(len(after), start + (step if start else 1))
        span = slice(start, stop)
        # Compare detail at quarter resolution: noise and smooth changes of lighting carry little positional information.
        b, a = (_alignment_detail(_alignment_float(v[span], device).mean(-1)[:, None], coarse=True)
                for v in (before, after))
        axes = (2, 3)
        for area in areas:
            mask = F.avg_pool2d(_alignment_float(area[span], device)[:, None], 4)
            # A contrast change alone preserves the position of details.
            gain = ((mask * a * b).sum(axes, keepdim=True)
                    / (mask * a.square()).sum(axes, keepdim=True).clamp_min(1e-6)).clamp(.5, 2.)
            error = (mask * (gain * a - b).square()).sum(axes)
            if (error > mask.sum(axes).clamp_min(1) / 255**2).any().item():
                return True
        start = stop
    return False


def _subject_alignment(before, after, area, job, device):
    """Fit one transform per frame before warping any pixels. A replacement can legitimately change shape."""
    h, w = before.shape[1:3]
    step = at_once(h, w)
    if not _structure_changed(before, after, [area], device, step):
        log.info("H3 Region Redraw: %s, frames %d-%d kept generated geometry; masked detail stayed within one luma level",
                 job.crop.who, job.crop.frames[job.start], job.crop.frames[job.start + len(after) - 1])
        return None
    limit = SUBJECT_ALIGN_LIMIT * min(h, w)
    rows = []
    previous = None
    for i in range(0, len(after), step):
        span = slice(i, i + step)
        b, a = (_alignment_detail(_alignment_float(v[span], device).mean(-1)[:, None]) for v in (before, after))
        p, centre, weight, reach, improved = _fit_alignment(b, a, area[span])
        del b, a, weight
        p = torch.where(improved[:, None], p, 0)
        motion = torch.cat((p[:, :2], (p[:, 2] * reach)[:, None]), 1)
        edge = motion[:, :2].abs().amax(1) + motion[:, 2].abs()
        # Include the change from the preceding batch. One violation rejects the entire window.
        jumps = torch.cat((motion[:1] if previous is None else previous, motion)).diff(dim=0).abs()
        jump = (jumps[:, :2].amax(1) + jumps[:, 2]).max()
        largest, jump, scale = torch.stack((edge.max(), jump, p[:, 2].abs().max())).tolist()
        if largest > limit or jump > limit or scale > ALIGN_SCALE:
            crop = job.crop
            log.info("H3 Region Redraw: %s, frames %d-%d kept generated geometry; fitting stopped at frame %d. "
                     "In the triggering batch: edge correction %.1f px, adjacent change %.1f px (limit %.1f px), "
                     "scale change %.1f%% (limit %.1f%%)", crop.who, crop.frames[job.start],
                     crop.frames[job.start + len(after) - 1], crop.frames[job.start + i + len(p) - 1], largest,
                     jump, limit, 100 * scale, 100 * ALIGN_SCALE)
            return None
        rows.append(torch.cat((p, centre, edge[:, None]), 1))
        previous = motion[-1:]
    fits = torch.cat(rows)
    p, centre, edge = fits[:, :3], fits[:, 3:5], fits[:, 5]
    # Across independent H3 windows either neighbour can retain the raw geometry. Ease the transform
    # itself back to identity on artificial boundaries, sampling each output pixel only once.
    t = torch.arange(len(after), device=device, dtype=torch.float32)
    gain = torch.ones_like(t)
    if job.start > 0:
        gain = (t / 8).clamp(max=1)
    if job.start + len(after) < len(job.crop.frames):
        gain = torch.minimum(gain, ((len(after) - 1 - t) / 8).clamp(max=1))
    gain = gain.square() * (3 - 2 * gain)
    return torch.cat((p * gain[:, None], centre, (edge * gain)[:, None]), 1)


@gpu_first
def align(before: torch.Tensor, after: torch.Tensor, areas: list, *, device, spill=None, subject_job=None) -> tuple[torch.Tensor, float]:
    fits = None
    if subject_job is not None:
        fits = _subject_alignment(before, after, areas[0], subject_job, device)
        if fits is None:
            return after, 0.0
    elif not _structure_changed(before, after, areas, device, at_once(*after.shape[1:3])):
        return after, 0.0
    if spill is not None and after.numel() * 4 >= 256 * 1024 ** 2:
        from comfy.model_management import throw_exception_if_processing_interrupted
        from .region_frame_storage import mapped_frame_chunks, windows_anonymous_frames
        if sys.platform == "win32":
            # Alignment is consumed by the current paste. Only its one window needs backing.
            try:
                out = windows_anonymous_frames(after.shape, torch.float32, reserve_bytes=1024 ** 3)
            except MemoryError:
                pass
            else:
                return _align_frames(before, after, areas, device=device, contiguous_output=True, out=out, fits=fits)
        largest = 0.0

        def blocks():
            nonlocal largest
            # offsets() tests convergence across its batch. Preserve the exact original batches.
            step = at_once(*after.shape[1:3])
            for i in range(0, len(after), step):
                span = slice(i, i + step)
                masks = [a.view(span) if isinstance(a, PackedMask) else a[span] for a in areas]
                pixels, moved = _align_frames(before[span], after[span], masks, device=device, contiguous_output=True,
                                              fits=fits[span] if fits is not None else None)
                largest = max(largest, moved)
                yield pixels
                del pixels

        result = mapped_frame_chunks(after.shape, torch.float32, blocks, spill.directory,
                                     check_interrupt=throw_exception_if_processing_interrupted)
        if result is not None:
            return result, largest
    return _align_frames(before, after, areas, device=device, contiguous_output=spill is not None, fits=fits)


def _align_frames(before: torch.Tensor, after: torch.Tensor, areas: list, *, device,
                  contiguous_output=False, out=None, fits=None) -> tuple[torch.Tensor, float]:
    """after [n, h, w, c] with each region of each frame moved by the fraction of a pixel or the few pixels, and brought
    back to the size, that lay it over before (areas: one [n, h, w] per region). A redraw of something that should stay
    put can come out a little off, or a little larger or smaller, from frame to frame; pasted back, the region then
    shakes or breathes against what is around it. Regions sharing a crop are moved each on its own, and blended where
    their areas meet. A move that would not bring the two closer, or would be large, is left out. Also the largest move
    made at a region's edge, in canvas pixels."""
    h, w = areas[0].shape[1:]
    most, step = ALIGN_MOST * min(h, w), at_once(h, w)
    if out is None:
        if contiguous_output and sys.platform == "win32" and after.numel() * 4 >= 256 * 1024 ** 2:
            from .region_frame_storage import windows_anonymous_frames
            out = windows_anonymous_frames(after.shape, torch.float32)
        else:
            layout = torch.contiguous_format if contiguous_output else torch.preserve_format
            out = torch.empty_like(after, dtype=torch.float32, device="cpu", memory_format=layout)
    largest = 0.0
    for c in range(0, len(after), step):
        x = _alignment_float(after[c:c + step], device)
        if fits is not None:
            block = fits[c:c + step]
            p, centre = block[:, :3], block[:, 3:5]
            warped = _warped(x.movedim(-1, 1), p, centre, "bicubic").movedim(1, -1).clamp_(0, 1)
            out[c:c + len(x)].copy_(torch.where(p.any(1)[:, None, None, None], warped, x))
            largest = max(largest, float(block[:, 5].max()))
            del warped, x
            continue
        b = _alignment_detail(_alignment_float(before[c:c + step], device).mean(-1)[:, None])
        a = _alignment_detail(x.mean(-1)[:, None])
        total = torch.zeros_like(a) if len(areas) > 1 else None
        if total is not None:
            mix = torch.zeros_like(x)
        for area in areas:
            p, centre, wt, reach, improved = _fit_alignment(b, a, area[c:c + step])
            # how far the region's edge moves: the shift, and the size change at the region's reach from its centre
            edge = p[:, :2].abs().amax(1) + p[:, 2].abs() * reach
            use = (p[:, :2].abs().amax(1) <= most) & (p[:, 2].abs() <= ALIGN_SCALE) & improved
            p = p * use[:, None]
            largest = max(largest, float((edge * use).amax()) if len(p) else 0.0)
            moved = torch.where(use[:, None, None, None],
                                _warped(x.movedim(-1, 1), p, centre, "bicubic").movedim(1, -1).clamp_(0, 1), x)
            if total is None:
                mix = moved
                del moved, wt
                break
            total.add_(wt)
            mix.add_(wt.movedim(1, -1) * moved)
            del moved, wt
        if total is not None:  # each region where it is, the frame as it was elsewhere
            t = total.movedim(1, -1)
            mix = torch.where(t > 1e-4, mix / t.clamp(min=1e-4), x) * t.clamp(max=1) + x * (1 - t.clamp(max=1))
            del t
        out[c:c + step].copy_(mix.contiguous() if contiguous_output else mix)
        del mix, total, b, a, x
    return out, largest


def drift(before: torch.Tensor, after: torch.Tensor, area: torch.Tensor | PackedMask) -> torch.Tensor:
    """[3]: how far the colours moved outside area, where nothing was redrawn. That is the VAE's doing, and is taken
    back out of the whole crop when it is pasted. Every fourth pixel each way tells as much as all of them."""
    moved = before.new_zeros(before.shape[-1], dtype=torch.float64)
    count = 0
    step = at_once(*before.shape[1:3])
    for i in range(0, len(before), step):
        span = slice(i, i + step)
        rest = ~(area.view(span).subsample(4) if isinstance(area, PackedMask) else area[span, ::4, ::4])
        delta = before[span, ::4, ::4].to(dtype=torch.float32, copy=True)
        delta.sub_(after[span, ::4, ::4]).mul_(rest[..., None])
        moved.add_(delta.sum((0, 1, 2), dtype=torch.float64))
        count += int(rest.sum())
        del delta
    return (moved / max(count, 1)).float()


def _replacement_edge_tapers(crop, height, width, grow, feather):
    """Find where a grown subject's feather reaches an internal edge of its crop."""
    if len(crop.group) != 1 or not grow or not feather:
        return {}
    run, = crop.group
    region_size = run.size
    typical = sorted(p[3] for p in crop.pos.values())[len(crop.frames) // 2]
    tapers = {}
    for f, (left, top, right, bottom) in run.boxes.items():
        x, y, w, h = crop.pos[f]
        scale = h / typical if crop.mask_scales is None else crop.mask_scales[f]
        sigma = _feather_sigma(region_size * scale, feather)
        radius = region_size * scale * grow
        sides = []
        for side, clearance, length, internal in ((0, left - x, w, x > 1), (1, x + w - right, w, x + w < width - 1),
                                                 (2, top - y, h, y > 1), (3, y + h - bottom, h, y + h < height - 1)):
            # A Gaussian-smoothed step has 10% opacity at about 1.28 sigma.
            contact = min(1.0, (radius + 1.28 * sigma - clearance) / sigma)
            # Preserve the old subject's box and its interpolation neighbours.
            extent = min(max(6.0, 2 * sigma), clearance - 2)
            if internal and radius and contact > 0 and extent > 1:
                sides.append((side, extent / length, contact * contact * (3 - 2 * contact)))
        if sides:
            tapers[f] = sides
    return tapers


def _taper_background_join(blended, original, decoded, box, cover, tapers):
    """Ease low-contrast colour shifts into the source along a truncated feather."""
    ax, ay, bx, by = cover
    x, y, w, h = box
    for i, sides in enumerate(tapers):
        for side, fraction, strength in sides:
            horizontal = side < 2
            width = fraction * (w if horizontal else h)
            count = min(blended.shape[2 if horizontal else 1], math.ceil(width) + 1)
            offset = (ax - x, x + w - bx, ay - y, y + h - by)[side]
            t = ((torch.arange(count, device=blended.device, dtype=torch.float32) + offset) / width).clamp_(0, 1)
            ease = strength * (1 - t.square() * (3 - 2 * t))
            if side % 2:
                ease = ease.flip((0,))
                span = slice(-count, None)
            else:
                span = slice(0, count)
            region = (i, slice(None), span) if horizontal else (i, span, slice(None))
            target, source = blended[region], original[region]
            # A distinct new sleeve may extend well beyond the old silhouette. Preserve its
            # composited pixels when any decoded channel differs from the source by >= 24/255.
            delta = (decoded[region] - source).abs().amax(dim=-1)
            gain = ((24 - 255 * delta) / 12).clamp_(0, 1)
            gain = gain.square() * (3 - 2 * gain) * (ease if horizontal else ease[:, None])
            target.lerp_(source.to(target), gain[..., None])


def _match_edge_colour(blended, original, generated, opacity, feather):
    """Estimate a local RGB bias on the output pixel grid. Apply it only in the spatial feather."""
    h, w = feather.shape[1:3]
    cell = max(4, min(h, w) // 32)
    grid = (max(1, round(h / cell)), max(1, round(w / cell)))
    # Bound intermediates even for many static crops batched together or a large source frame.
    batch = max(1, 1024 ** 2 // (h * w))
    for start in range(0, len(feather), batch):
        span = slice(start, start + batch)
        alpha = feather[span]
        difference = original[span].float() - generated[span]
        # Favor the background and outer feather. Limit the influence of a changed silhouette.
        magnitude = difference.abs().amax(-1, keepdim=True).clamp_min_(18 / 255)
        trust = ((0.92 - alpha) / 0.47).clamp_(0, 1) * ((18 / 255) / magnitude).square_()
        samples = torch.cat((difference.mul_(trust), trust), dim=-1).movedim(-1, 1)
        coarse = F.adaptive_avg_pool2d(samples, grid)
        del samples, difference, magnitude, trust
        # Separable [1, 2, 1] smoothing on the small grid; each pooled cell spans source pixels.
        coarse = F.avg_pool2d(F.pad(coarse, (1, 1, 1, 1), mode="replicate"), 2, stride=1)
        coarse = F.avg_pool2d(coarse, 2, stride=1)
        bias = (coarse[:, :3] / coarse[:, 3:].clamp_min(0.08)).clamp_(-10 / 255, 10 / 255)
        bias = F.interpolate(bias, size=(h, w), mode="bilinear", align_corners=False).movedim(1, -1)
        # A uniform partial-strength mask without an opaque interior is not a spatial feather.
        core = ((alpha.amax((1, 2), keepdim=True) - 0.85) / 0.15).clamp_(0, 1)
        # For a uniform bias and full confidence the residual follows 2a² - a³.
        # It rises monotonically and joins the uncorrected core with unit slope.
        gain = (1 - alpha).square() * core * opacity[span]
        blended[span].addcmul_(bias, gain)


@gpu_first
def _blend(old: torch.Tensor, new: torch.Tensor, weight: torch.Tensor, shift: torch.Tensor, box, cover, *,
           support: torch.Tensor | None = None,
           spatial_weight=None, edge_tapers=(), match_colour=True,
           device) -> torch.Tensor:
    """The pasted patch of frames whose crop lies in one place: old [n, h, w, c] under the pixels `cover` (ax, ay, bx,
    by), with the canvas new [n, H, W, c] read at each pixel's own centre inside the fractional box, by weight
    [n, gh, gw] (0..255) on the box's grid. The box's fraction of a pixel is kept, not rounded away; outside the box
    the weight is 0."""
    ax, ay, bx, by = cover
    hw = (by - ay, bx - ax)
    # Queue uploads on the compute stream. The CPU fallback must finish any download before reading it.
    upload = torch.device(device).type == "cuda"
    aligned = tuple(box) == (ax, ay, bx - ax, by - ay)
    inverse = None

    def resample(data, mode, padding):
        nonlocal inverse
        # On an exact pixel grid even tiny interpolation errors can make a
        # protected pixel nonzero or introduce a fringe along a hard mask.
        if aligned and data.shape[2:] == hw:
            return data.movedim(1, -1)
        if inverse is None:
            span = (box[0], box[1], box[0] + box[2], box[1] + box[3])
            inverse = _grid((ax, ay, bx - ax, by - ay), hw, span, device).expand(len(old), -1, -1, -1)
        return F.grid_sample(data, inverse, mode=mode, padding_mode=padding, align_corners=False).movedim(1, -1)

    def alpha(data):
        result = resample(data[:, None].to(device, torch.float32, non_blocking=upload) / 255, "bilinear", "zeros")
        return result if support is None else result.mul_(support)

    if support is not None:
        support = support.to(device, non_blocking=upload)[..., None]
    w = alpha(weight)
    feather = w if spatial_weight is None else alpha(spatial_weight)
    # Downfilter for the sampling density of the whole window, including any off-frame border.
    filter_hw = (max(hw[0], round(box[3])), max(hw[1], round(box[2])))
    n = _shrunk(new.to(device, torch.float32, non_blocking=upload).movedim(-1, 1), filter_hw)
    # The aligned path may still alias the cached decoded clip.
    n = (resample(n, "bicubic", "border") + shift.to(device, non_blocking=upload)).clamp_(0, 1)
    original = old.to(device, non_blocking=upload)
    blended = original.float() * (1 - w)
    blended.addcmul_(n, w)
    if match_colour:
        _match_edge_colour(blended, original, n, w, feather)
    if edge_tapers:
        _taper_background_join(blended, original, n, box, cover, edge_tapers)
    blended.clamp_(0, 1)
    return torch.where(w == 0, original, blended.to(original.dtype))


def paste_gain(crop: Crop, gain: float) -> float:
    # Almost all of an H3 transition is drawn at graded denoise. Guard only the low-strength
    # end against the VAE reconstruction error that remains even for a completely locked latent.
    return min(1.0, 4 * gain) if crop.native_transition else gain


def group_blend_weights(crop: Crop, members: list[BlendWeights], *, sampling=False) -> BlendWeights:
    """Scale the shared feather after temporal mask filtering, using each face's own support at the output frame."""
    weights = crop.weights if sampling or crop.image_weights is None else crop.image_weights
    out = BlendWeights(weights.shape)
    starts = [r.first for r in crop.group]
    guard_only = crop.image_weights is None and crop.native_spatial and not sampling
    for i, frame in enumerate(crop.frames):
        gains = []
        for r, start in zip(crop.group, starts):
            offset = frame - start
            gain = 1.0
            if r.blend:
                gain = r.blend[offset] if 0 <= offset < len(r.blend) else 0.0
            gains.append(gain if sampling else paste_gain(crop, gain))
        if min(gains) == 1 and not guard_only:
            out.frames.append(weights.frames[i])
            continue
        span = slice(i, i + 1)
        union = weights[span].float()
        if guard_only:
            union.gt_(2).mul_(255)
        if min(gains) == max(gains):
            union.mul_(gains[0])
        else:
            # Preserve the original union feather where an unaffected face still contributes.
            cover, scaled = torch.zeros_like(union), torch.zeros_like(union)
            for member, gain in zip(members, gains):
                w = member[span].float()
                torch.maximum(cover, w, out=cover)
                torch.maximum(scaled, w.mul_(gain), out=scaled)
            union.mul_(scaled.div_(cover.clamp_min_(1)))
        out.append(union.round_().byte())
    return out


def paste_crop(images: torch.Tensor, crop: Crop, drawn: torch.Tensor, first: int, shift: torch.Tensor) -> None:
    """Composite the decoded window at its source coordinates, with the crop's colour offset."""
    frames = crop.frames[first:first + len(drawn)]
    # A small frame late in a zoom may still read weights on the largest crop's grid.
    image = crop.image_weights if crop.image_weights is not None else crop.weights
    hw = max((drawn.shape[1:3], image.shape[1:]), key=math.prod)
    if isinstance(crop.source_mask, (SAMObjectMask, BlendWeights)):
        hw = max((hw, crop.source_mask.shape[1:]), key=math.prod)
    for i, j in crop_stretches(frames, crop.pos, hw, images.shape[1:3]):
        box = crop.pos[frames[i]]
        ax, ay, bx, by = cover = _cover(box, images.shape[1], images.shape[2])
        span = slice(frames[i], frames[i] + j - i)
        old = images[span, ay:by, ax:bx]
        weight_span = slice(first + i, first + j)
        scaled = crop.paste_weights
        spatial_weight = None
        weights = image[weight_span]
        if crop.image_weights is None and crop.native_spatial:
            # Callers supplying only sampled coverage use its active area as the paste guard.
            weights = (weights > 2).byte().mul_(255)
        if scaled is not None:
            # Fully opaque temporal gains reuse the same encoded frames in group_blend_weights().
            encoded = isinstance(image, BlendWeights) and isinstance(scaled, BlendWeights)
            same = encoded and all(a is b for a, b in zip(image.frames[weight_span], scaled.frames[weight_span]))
            if not same:
                spatial_weight = weights
                weights = scaled[weight_span]
        if scaled is None and len(crop.group) == 1 and crop.group[0].blend:
            gains = [paste_gain(crop, v) for v in crop.group[0].blend[weight_span]]
            if min(gains) < 1.0:
                spatial_weight = weights
                gain = weights.new_tensor(gains, dtype=torch.float32)
                weights = weights * gain[:, None, None]
        support = None
        if crop.source_mask is not None:
            mask = crop.source_mask[span]
            h, w = images.shape[1:3]
            if mask.shape[1:] == (h, w):
                support = mask[:, ay:by, ax:bx] > 0.5
            else:
                # Read at the output pixel centres, even when the supplied mask has another resolution.
                ys = (2 * torch.arange(ay, by, device=mask.device) + 1) * mask.shape[1] // (2 * h)
                xs = (2 * torch.arange(ax, bx, device=mask.device) + 1) * mask.shape[2] // (2 * w)
                support = mask[:, ys[:, None], xs] > 0.5
        tapers = ([crop.edge_tapers.get(f, ()) for f in frames[i:j]]
                  if crop.edge_tapers and not crop.native_spatial else ())
        old[:] = _blend(old, drawn[i:j], weights, shift, box, cover, support=support, spatial_weight=spatial_weight,
                         edge_tapers=tapers, match_colour=crop.image_weights is not None or not crop.native_spatial).to(old)


def before_after(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """[n, h, w, 3] twice, the same size: one clip with before above after, or beside it for a crop taller than wide,
    with a black line between. Float in [0, 1]."""
    n, h, w, c = before.shape
    if h > w:
        out = torch.zeros(n, h, 2 * w + 4, c)
        out[:, :, :w], out[:, :, w + 4:] = before, after
    else:
        out = torch.zeros(n, 2 * h + 4, w, c)
        out[:, :h], out[:, h + 4:] = before, after
    return out


# ======================================================================= redrawing

def latent_area(area: torch.Tensor | PackedMask, shape: tuple, vae) -> torch.Tensor:
    """[n, h, w] area down to latents of [frames, h, w]: a latent is in it if any pixel it holds is. The VAE says which
    frames make up each latent: H3's first takes 1 and the next four 4, in chunks of 17, and the last takes what is left."""
    coder = getattr(vae, "first_stage_model", None)
    ratio, chunk = getattr(coder, "vae_ratio_t", None), getattr(coder, "tokens_chunk_size", None)
    if not ratio or not chunk:
        if isinstance(area, PackedMask):
            frames = []
            for i in range(shape[0]):
                start = i * len(area) // shape[0]
                stop = ((i + 1) * len(area) + shape[0] - 1) // shape[0]
                active = area[start:stop].any(0)
                frames.append(F.adaptive_max_pool2d(active[None].float(), shape[1:])[0])
            return torch.stack(frames)
        return F.adaptive_max_pool3d(area[None, None].float(), shape)[0, 0]
    h, w = shape[1:]
    # For the H3 canvas every spatial latent covers one rectangle of whole pixels.
    # Reduce it while each boolean frame is live instead of stacking a full-resolution float video.
    rectangular = area.dtype == torch.bool and area.shape[1] % h == 0 and area.shape[2] % w == 0
    cycle, at, frames = [ratio - coder.frame_pre_padding] + [ratio] * (chunk - 1), 0, []
    for i in range(shape[0]):
        last = i == shape[0] - 1
        start = min(at, len(area) - 1)
        at += cycle[i % chunk]
        span = area[start:len(area) if last else max(at, start + 1)]
        frame = span.any(0) if area.dtype == torch.bool else span.float().amax(0)
        if rectangular:
            frame = frame.reshape(h, area.shape[1] // h, w, area.shape[2] // w).any((1, 3))
        frames.append(frame)
    if rectangular:
        return torch.stack(frames).float()
    return F.adaptive_max_pool2d(torch.stack(frames)[None].float(), shape[1:])[0]


def _hold_to(x: torch.Tensor, frames: int) -> torch.Tensor:
    """x with its last frame held until it has this many."""
    return torch.cat([x, x[-1:].expand(frames - len(x), *x.shape[1:])]) if frames > len(x) else x


class Clip(NamedTuple):
    """Frames to redraw: pixels [n, H, W, 3], where in them (area [n, H, W]), from which conditioning and seed."""
    pixels: torch.Tensor
    area: torch.Tensor | PackedMask
    cond: list | Callable[[], list]  # a stock H3 motion window finishes its VAE encodes before loading Qwen
    seed: int
    temporal: tuple = ()  # per-region (packed spatial support or None for the whole mask, frame gains)
    isolate: bool = False  # sample this window with its own timeline and seed
    spatial: BlendWeights | None = None  # source-grid denoise strengths, including locked context frames
    audio: torch.Tensor | None = None  # matching source dialogue, before H3 end padding


def _sample_strengths(clips, members, spans, count, shape, vae):
    """Average source coverage within each spatial cell and within its own VAE time token."""
    t, h, w = shape
    reduced = []
    for index in members:
        weights = clips[index].spatial
        per_frame = torch.empty((weights.shape[0], h, w), dtype=torch.float32)
        step = at_once(*weights.shape[1:])
        for i in range(0, len(per_frame), step):
            span = slice(i, i + step)
            # The mask and the canvas occupy exactly the same fractional crop. Area reduction
            # preserves thin/partially covered cells without materializing a float canvas video.
            per_frame[span] = F.adaptive_avg_pool2d(weights[span].float(), (h, w)).div_(255)
        reduced.append(per_frame)
    frames = _reel_frames(reduced, spans, count, torch.float32)
    coder = getattr(vae, "first_stage_model", None)
    ratio, chunk = getattr(coder, "vae_ratio_t", None), getattr(coder, "tokens_chunk_size", None)
    if not ratio or not chunk:
        return F.adaptive_avg_pool3d(frames[None, None], shape)[0, 0]
    cycle = [ratio - coder.frame_pre_padding] + [ratio] * (chunk - 1)
    layers, start = [], 0
    for i in range(t):
        stop = count if i == t - 1 else min(count, start + cycle[i % chunk])
        layers.append(frames[min(start, count - 1):stop].mean(0))
        start = stop
    return torch.stack(layers)


def _reel_frames(tensors, spans, count, dtype, *, normalize=False):
    """Copy clips and their held end frames straight into the final H3-aligned buffer."""
    out = torch.empty((count, *tensors[0].shape[1:]), dtype=dtype, device="cpu")
    at = 0
    for frames, span in zip(tensors, spans):
        dest = out[at:at + len(frames)]
        if normalize:
            # Both ends are CPU half tensors. Write x * 2 - 1 into the encoder's only reel buffer.
            torch.mul(frames, 2.0, out=dest)
            dest.sub_(1.0)
        else:
            dest.copy_(frames)
        out[at + len(frames):at + span].copy_(dest[-1:])
        at += span
    out[at:].copy_(out[at - 1:at])
    return out


def reels(clips: list[Clip], clip_length) -> list[list[int]]:
    """Which clips are sampled together, one after another in one video: those of one canvas and prompt, until the
    video is REEL_TOKENS long."""
    if not clip_length:
        return [[i] for i in range(len(clips))]
    out, open_ = [], {}
    for i, clip in enumerate(clips):
        if clip.isolate or clip.audio is not None:
            out.append([i])
            continue
        h, w = clip.pixels.shape[1:3]
        cost = math.ceil((len(clip.pixels) + 1) / clip_length) * clip_length * (h // 32) * (w // 32) // 4
        key = (id(clip.cond), h, w, clip.spatial is not None)
        if key in open_ and open_[key][1] + cost <= REEL_TOKENS:
            open_[key][0].append(i)
            open_[key][1] += cost
        else:
            open_[key] = [[i], cost]
            out.append(open_[key][0])
    return out


def apply_temporal_mask(inside, clips, members, spans, vae):
    """Set H3's inpaint strength per source token, preserving other regions sharing its canvas."""
    coder = vae.first_stage_model
    chunk, ratio = coder.tokens_chunk_size, coder.vae_ratio_t
    cycle = [ratio - coder.frame_pre_padding] + [ratio] * (chunk - 1)
    offset = 0
    for i, (index, span) in enumerate(zip(members, spans)):
        clip = clips[index]
        tokens = len(inside) - offset if i == len(members) - 1 else span // coder.clip_length * chunk
        if clip.temporal:
            start = 0
            for t in range(tokens):
                stop = start + cycle[t % chunk]
                # A reel's aligned tail repeats the last real image (and its mask).
                indices = [min(f, len(clip.pixels) - 1) for f in range(start, stop)]
                layer = inside[offset + t]
                if len(clip.temporal) == 1:
                    gains = clip.temporal[0][1]
                    layer.mul_(sum(gains[f] for f in indices) / len(indices))
                else:
                    gains = [sum(values[f] for f in indices) / len(indices) for _, values in clip.temporal]
                    if min(gains) < 1.0:
                        support = torch.zeros_like(layer)
                        for (part, _), gain in zip(clip.temporal, gains):
                            if gain:
                                active = part[indices[0]:indices[-1] + 1].any(0)
                                spatial = F.adaptive_max_pool2d(active[None].float(), layer.shape)[0].to(layer)
                                torch.maximum(support, spatial.mul_(gain), out=support)
                        layer.mul_(support)
                start = stop
        offset += tokens


def _decoded_crops(vae, sampled, lengths, clip_length, tokens, encode_time, sample_time):
    """Decode in reel order and release frames to the caller in crop order. A reel can hold non-neighbours."""
    decoder = _crop_decoder(vae)
    tiled = decoder is not vae and _native_half_input(vae)
    pending, wanted, decoded = {}, 0, 0
    decode_time, reels_count = 0.0, len(sampled)
    while sampled:
        members, spans, out = sampled.popleft()
        codec = crop_tiles(decoder, (out.shape[-2] * 16, out.shape[-1] * 16)) if tiled else decoder
        at = 0
        for i, span in zip(members, spans):
            # Decode each member separately: the decoder reads past the end into the next clip.
            start = time.perf_counter()
            stop = out.shape[2] if len(members) == 1 else at + span // clip_length * tokens
            images = codec.decode(out[:, :, at:stop])
            n = lengths[i]
            images = images.reshape(-1, *images.shape[-3:])[:n].to("cpu", torch.float16)
            pending[i] = _hold_to(images, n)
            del images
            at = stop
            decode_time += time.perf_counter() - start
            decoded += 1
            if decoded == len(lengths):
                log.info("H3 Region Redraw: %d crops in %d videos, %.0f s (encode %.0f, sample %.0f, decode %.0f)",
                         decoded, reels_count, encode_time + sample_time + decode_time, encode_time, sample_time, decode_time)
            while wanted in pending:
                yield pending.pop(wanted)
                wanted += 1


def redraw_batch(model, vae, clips: list[Clip], sampler, sigmas: torch.Tensor, progress=None, *, stream=False):
    """Encode source crops, sample inside their latent masks, then decode in crop order.

    In grouped mode, compatible crops can share a video. Isolated windows keep their own
    timeline and noise. Stage the source encodes before sampling and defer decoding until
    all videos in this batch have been sampled, to avoid repeated model swaps.
    progress(crops) receives the number of crops in the current video after each step.
    """
    from comfy.nested_tensor import NestedTensor
    from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise
    from comfy_extras.nodes_minimax_h3 import temporal_shape

    coder = getattr(vae, "first_stage_model", None)
    clip_length, tokens = getattr(coder, "clip_length", None), getattr(coder, "tokens_chunk_size", None)
    groups = reels(clips, clip_length if tokens else None)
    native_half = _native_half_input(vae)
    prepared_encoder = _normalized_half_encoder(vae) if native_half else None
    t0 = time.perf_counter()
    staged = deque()
    for members in groups:
        # crops that share a video each start on a clip of the VAE, which encodes its clips apart, so none leaks into
        # the next: each runs on to the end of a clip, with a frame held after it at least
        spans = [n if len(members) == 1 else math.ceil((n + 1) / clip_length) * clip_length
                 for n in (len(clips[i].pixels) for i in members)]
        count, _, audio_t = temporal_shape(sum(spans))
        sources = [clips[i].pixels for i in members]
        dtype = torch.float16 if native_half and all(x.dtype == torch.float16 for x in sources) else torch.float32
        # Channel padding, custom VAEs, and non-CPU inputs keep ComfyUI's input transform.
        normalize = (dtype == torch.float16 and sources[0].shape[-1] == getattr(vae, "output_channels", None)
                     and all(x.device.type == "cpu" and not x.requires_grad for x in sources))
        pixels = _reel_frames(sources, spans, count, dtype, normalize=normalize)
        encoder = crop_tiles(prepared_encoder, pixels.shape[1:3]) if normalize else vae
        video = encoder.encode(pixels).cpu()
        del pixels
        # The H3 temporal maximum reads the last available frame past the end. A held tail of
        # identical masks has exactly that maximum, so a single crop can use its original mask.
        shape = tuple(video.shape[-3:])
        if clips[members[0]].spatial is not None:
            inside = _sample_strengths(clips, members, spans, count, shape, vae).to(video)
        else:
            areas = [clips[i].area for i in members]
            if len(members) == 1 and tokens and getattr(coder, "vae_ratio_t", None):
                area = areas[0]
            elif all(isinstance(a, PackedMask) for a in areas):
                area = PackedMask(_reel_frames([a.data for a in areas], spans, count, torch.uint8), areas[0].width)
            else:
                area = _reel_frames([a[:] if isinstance(a, PackedMask) else a for a in areas],
                                    spans, count, areas[0].dtype)
            inside = latent_area(area, shape, vae).to(video)
            del area
            if any(clips[i].temporal for i in members):
                apply_temporal_mask(inside, clips, members, spans, vae)
        audio = video.new_zeros((1, 32, 2, audio_t))
        dialogue = clips[members[0]].audio
        if dialogue is not None:
            # A source interval can round one step longer than H3's local
            # duration. Trim only the end and keep video padding silent.
            steps = min(audio_t, dialogue.shape[-1])
            audio[..., :steps].copy_(dialogue[..., :steps])
        inside = inside[None, None]
        staged.append((members, spans, video, audio, inside))
    t1 = time.perf_counter()
    condition_time = 0.0
    sampled = deque()
    while staged:
        members, spans, video, audio, inside = staged.popleft()
        latent = NestedTensor((video, audio))
        locked = NestedTensor((inside.expand_as(video), torch.zeros_like(audio)))  # preserve the clean audio
        guider = Guider_Basic(model)
        condition = clips[members[0]].cond
        if callable(condition):
            start = time.perf_counter()
            condition = condition()
            condition_time += time.perf_counter() - start
        guider.set_conds(condition)
        seed = clips[members[0]].seed
        noise = Noise_RandomNoise(seed).generate_noise({"samples": latent})
        step = (lambda *_, k=len(members): progress(k)) if progress else None
        out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=locked, callback=step, seed=seed)
        sampled.append((members, spans, out.unbind()[0].cpu()))
        del video, audio, inside, latent, locked, noise, guider, out, condition
    t2 = time.perf_counter()
    drawn = _decoded_crops(vae, sampled, [len(clip.pixels) for clip in clips], clip_length, tokens, t1 - t0,
                           t2 - t1 - condition_time)
    return drawn if stream else list(drawn)


# ======================================================================= a crop from cut to paste

@dataclass
class Job:
    """A stretch of one crop's frames, enlarged and ready to redraw: MAX_FRAMES at most."""
    crop: Crop
    start: int            # of the crop's frames
    pixels: torch.Tensor  # [n, H, W, 3] on the canvas, half precision
    area: torch.Tensor | PackedMask    # [n, H, W] bool: what is redrawn
    parts: list = field(default_factory=list)  # each region's own area, when regions share the crop
    source_mapped: bool = False


class Stopwatch(dict):
    """Seconds spent, by name."""
    @contextmanager
    def __call__(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self[name] = self.get(name, 0.0) + time.perf_counter() - t


def _crop_weights(images, crop, paste, grow, feather, keep, image_feather):
    # Use the same pixel scale for the union and its members. A neighbour
    # fading out must not trim a smaller region's entire feather.
    region_size = max(r.size for r in crop.group)

    def weights(group, *, with_image=False):
        return paste_mask(group, crop.frames, crop.pos, *images.shape[1:3], paste, grow, feather, keep,
                          compress=True, mask_scales=crop.mask_scales, region_size=region_size,
                          image_feather=image_feather if with_image else None,
                          edge_tapers=crop.edge_tapers if crop.native_spatial else None)

    if crop.weights is not None:
        # A cached sampling mask is immutable. A feather edit only needs new RGB alpha.
        _, crop.image_weights = weights(crop.group, with_image=True)
        if crop.paste_weights is not None:
            members = [weights([r], with_image=True)[1] for r in crop.group]
            crop.paste_weights = group_blend_weights(crop, members)
        return

    crop.weights, crop.image_weights = weights(crop.group, with_image=True)
    if crop.native_spatial:
        crop.sampling_weights = crop.weights
        if crop.native_transition and len(crop.group) == 1:
            crop.sampling_weights = group_blend_weights(crop, [crop.weights], sampling=True)
    if len(crop.group) > 1:
        if any(r.blend for r in crop.group):
            sampling_members, image_members = zip(*(weights([r], with_image=True) for r in crop.group))
            crop.paste_weights = group_blend_weights(crop, image_members)
            if crop.native_spatial and crop.native_transition:
                crop.sampling_weights = group_blend_weights(crop, sampling_members, sampling=True)
            crop.parts = [on_canvas(member, crop.shape, packed=True) for member in sampling_members]
        else:
            crop.parts = [on_canvas(weights([r]), crop.shape, packed=True) for r in crop.group]


def cut(images: torch.Tensor, crop: Crop, start: int, count: int, paste: str, grow: float, feather: float,
        keep: torch.Tensor | PackedMask | None, *, pack_area=False, image_feather=IMAGE_FEATHER) -> Job:
    """count of a crop's frames from its start-th on, out of the video and enlarged, with what of them is redrawn."""
    if crop.weights is None:
        _crop_weights(images, crop, paste, grow, feather, keep, image_feather)
    span = slice(start, start + count)
    if count < len(crop.frames):
        log.info("H3 Region Redraw: %s | sampling source frames %d-%d", crop.text, crop.frames[start],
                 crop.frames[start + count - 1])
    else:
        log.info("H3 Region Redraw: %s", crop.text)
    return Job(crop, start, windows(images, crop.frames[span], crop.pos, crop.shape),
               on_canvas(crop.weights, crop.shape, span=span, packed=pack_area), [p.view(span) for p in crop.parts])


def boundary_clip(job: Job, images, shots, transition, condition, seed):
    """Give H3 actual neighbouring source frames as locked context. Only job frames are returned to paste."""
    crop = job.crop
    first, count = crop.frames[job.start], len(job.pixels)
    last = first + count - 1
    weights = crop.sampling_weights
    basic = Clip(job.pixels, job.area, condition, seed,
                 spatial=weights.window(job.start, count) if weights is not None else None)
    if not crop.native_transition:
        return basic, 0
    strengths = []
    for run in crop.group:
        if run.blend:
            start = run.first
            strengths.append([run.blend[f - start] if 0 <= f - start < len(run.blend) else 0.0
                              for f in range(first, last + 1)])
        else:
            strengths.append([1.0] * count)
    if all(min(values) == 1.0 for values in strengths):
        return basic, 0

    shot = bisect.bisect_right(shots, first)
    shot_start = shots[shot - 1]
    shot_end = shots[shot] - 1 if shot < len(shots) else len(images) - 1
    extent = min(4, transition)
    before = min(extent, first - shot_start) if first == crop.frames[0] and any(0 < g[0] < 1 for g in strengths) else 0
    after = min(extent, shot_end - last) if last == crop.frames[-1] and any(0 < g[-1] < 1 for g in strengths) else 0
    budget = MAX_FRAMES - count
    before = min(before, max(budget - after, budget // 2))
    after = min(after, budget - before)
    pixels, area = job.pixels, job.area
    if before or after:
        pieces = [job.pixels]
        if before:
            frames = list(range(first - before, first))
            pieces.insert(0, windows(images, frames, dict.fromkeys(frames, crop.pos[first]), crop.shape))
        if after:
            frames = list(range(last + 1, last + after + 1))
            pieces.append(windows(images, frames, dict.fromkeys(frames, crop.pos[last]), crop.shape))
        pixels = torch.cat(pieces)
        area = (job.area.pad_frames(before, after) if isinstance(job.area, PackedMask)
                else F.pad(job.area, (0, 0, 0, 0, before, after)))
        # Reuse the compact source mapping for paste. In RAM, share the sampler's allocation.
        centre = slice(before, before + count)
        if not job.source_mapped:
            job.pixels = pixels[centre]
        job.area = area.view(centre) if isinstance(area, PackedMask) else area[centre]
    if weights is not None:
        return Clip(pixels, area, condition, seed, isolate=bool(crop.subject),
                    spatial=weights.window(job.start, count, before, after)), before
    temporal = []
    for i, gains in enumerate(strengths):
        part = job.parts[i] if job.parts else None
        if part is not None and (before or after):
            part = part.pad_frames(before, after)
        temporal.append((part, [0.0] * before + gains + [0.0] * after))
    return Clip(pixels, area, condition, seed, tuple(temporal), bool(crop.subject)), before


def redraw_spans(crop: Crop, temporal_blend: int = 0) -> list[tuple[int, int, int]]:
    """(start, length, held tail) for each redraw. Two neighbouring windows share the exact source frames at a join."""
    return window_spans(len(crop.frames), MAX_FRAMES, temporal_blend, reserve=4 if crop.native_transition else 0)


def paste_report(crop: Crop, temporal_blend: int = 0, clip_number: int | None = None) -> str:
    """Report inclusive frame numbers on the input video for each planned hand-off."""
    lines = [f"crop {crop.number + 1 if clip_number is None else clip_number}: {crop.text}"]
    for run in crop.group:
        if not run.blend:
            continue
        first = run.first
        # End padding closes a transition that reaches the last detected frame.
        ranges, start = [], None
        for i, gain in enumerate([*run.blend, 0.0]):
            if 0 < gain < 1:
                if start is None:
                    start = first + i
            elif start is not None:
                ranges.append(f"{start}-{first + i - 1}")
                start = None
        if ranges:
            action = "graded denoising with source anchors" if crop.native_transition else "partial paste"
            name = f"subject {run.subject}" if run.subject else f"region {run.number}"
            lines.append(f"  {name} max_size transition, {action}, source frames: " + ", ".join(ranges))
    overlaps = [f"{crop.frames[s + n - hold]}-{crop.frames[s + n - 1]}"
                for s, n, hold in redraw_spans(crop, temporal_blend) if hold]
    if overlaps:
        lines.append("  redraw window overlaps, source frames: " + ", ".join(overlaps) + " (blended after decoding)")
    return "\n".join(lines)


def put_back(images: torch.Tensor, job: Job, new: torch.Tensor, clock: Stopwatch,
             previous, hold: int, compare: bool, *, spill=None):
    """Paste each source frame once. Keep only this window's uncommitted tail for the next one."""
    crop = job.crop
    raw = new
    with clock("aligned"):
        areas = job.parts or [job.area]
        kw = {"subject_job": job} if crop.subject else {}
        if spill is not None:
            kw["spill"] = spill
        new, moved = align(job.pixels, new, areas, **kw)
    if not crop.subject or new is not raw:
        log.info("H3 Region Redraw: %s, frames %d-%d moved back by up to %.1f px", crop.who, crop.frames[job.start],
                 crop.frames[job.start + len(new) - 1], moved)
    with clock("pasted"):
        shift = drift(job.pixels, new, job.area)
        overlap = 0
        if previous is not None:
            left, left_shift = previous
            overlap = len(left)
            # Each window has its own VAE colour correction. Express both in this window's colour space.
            left = left.float().add_(left_shift - shift)
            t = torch.arange(1, overlap + 1, device=new.device, dtype=torch.float32) / (overlap + 1)
            t = (t.square() * (3 - 2 * t)).view(-1, 1, 1, 1)
            # Keep the decoded preview immutable. Only the shared frames need a temporary blend.
            joined = left.lerp_(new[:overlap].float(), t).to(new.dtype)
            paste_crop(images, crop, joined, job.start, shift)
            del joined, left
        commit = len(new) - hold
        paste_crop(images, crop, new[overlap:commit], job.start + overlap, shift)
        preview = None
        if compare:
            frames = crop.frames[job.start:job.start + commit]
            after = windows(images, frames, crop.pos, crop.shape)
            preview = before_after(job.pixels[:commit], after)
        tail = (new[commit:].clone(), shift) if hold else None
    return preview, tail


def store_clip(clips: dict, job: Job, pixels: torch.Tensor, hold: int, *, spill=None):
    """Keep the committed part of a raw window, before alignment or overlap blending changes its pixels."""
    crop = job.crop
    count = len(pixels) - hold
    pixels = pixels.detach()
    if len(crop.frames) == len(pixels):
        frames = pixels.to(device="cpu", dtype=torch.float16)
        # Source anchors and VAE padding may share this allocation. Release frames outside the clip.
        if spill is not None:
            frames = spill.clip(frames)
        if frames.untyped_storage().nbytes() != frames.nbytes:
            frames = frames.clone(memory_format=torch.contiguous_format)
        clips[crop.number] = frames
    elif spill is not None:
        from .region_spill import ClipWindows
        if job.start == 0:
            clips[crop.number] = ClipWindows(len(crop.frames))
        clips[crop.number].add(job.start, pixels, hold)
    else:
        if job.start == 0:
            clips[crop.number] = torch.empty((len(crop.frames), *pixels.shape[1:]), device="cpu", dtype=torch.float16)
        clips[crop.number][job.start:job.start + count].copy_(pixels[:count])


def _redraw_batches(jobs, motion_subjects):
    """An explicit source-video reference belongs to one window. Pack the other jobs as usual."""
    batch = []
    for job in jobs:
        single = job[0].subject in motion_subjects
        if batch and (single or len(batch) == CHUNK):
            yield batch
            batch = []
        if single:
            yield [job]
        else:
            batch.append(job)
    if batch:
        yield batch


def _compressed_support(mask):
    """Keep the exact binary selection without retaining the source MASK or SAM tracker."""
    out = BlendWeights(mask.shape)
    step = at_once(*mask.shape[1:])
    for i in range(0, len(mask), step):
        out.append((mask[i:i + step] > .5).to("cpu", torch.uint8))
    return out


@dataclass
class PastePlan:
    """Read-only crop metadata. Both sets of pixels are shared with the public clip outputs."""
    crops: list[Crop]
    originals: dict
    decoded: dict
    paste: str
    grow: float
    keep: BlendWeights | None
    tails: dict = field(default_factory=dict)

    def compact(self):
        masks, labels = {}, set()
        for crop in self.crops:
            crop.sampling_weights = None
            for run in crop.group:
                if isinstance(run.labels, CroppedLabels) and run.labels not in labels:
                    run.labels.compact()
                    labels.add(run.labels)
            if crop.source_mask is not None:
                key = id(crop.source_mask)
                if key not in masks:
                    masks[key] = _compressed_support(crop.source_mask)
                crop.source_mask = masks[key]

    def _comfy_cache_tensors(self):
        return [*self.originals.values(), *self.decoded.values(), *self.tails.values(),
                *(part.data for crop in self.crops for part in crop.parts)]

    def render(self, images, image_feather):
        from comfy.model_management import throw_exception_if_processing_interrupted
        from .region_spill import ClipWindows, RegionSpill

        start = time.perf_counter()
        clip_bytes = sum(t.nbytes for clips in (self.originals, self.decoded, self.tails) for t in clips.values())
        spill = RegionSpill.for_images(images, clip_bytes)
        clock = Stopwatch()
        with clock("canvas"):
            out = _paste_canvas(images, spill, self.crops)
        for saved in self.crops:
            throw_exception_if_processing_interrupted()
            crop = replace(saved)
            if image_feather != IMAGE_FEATHER:
                _crop_weights(images, crop, self.paste, self.grow, 0., None if crop.subject else self.keep, image_feather)
            original, raw = self.originals[crop.number], self.decoded[crop.number]
            previous = None
            for first, count, hold in redraw_spans(crop):
                throw_exception_if_processing_interrupted()
                span = slice(first, first + count)
                area = on_canvas(crop.weights, crop.shape, span=span, packed=True)
                job = Job(crop, first, original[span], area, [p.view(span) for p in crop.parts])
                pixels = raw[span]
                if hold:
                    # The public raw clip commits the next window's prediction.
                    # Restore only this window's distinct overlap for alignment.
                    tail = self.tails[crop.number, first]
                    if spill is None:
                        pixels = torch.cat((pixels[:-hold], tail))
                    else:
                        joined = ClipWindows(count)
                        joined.add(0, pixels, hold)
                        joined.add(count - hold, tail, 0)
                        pixels = joined.finish(spill, check_interrupt=throw_exception_if_processing_interrupted)
                _, previous = put_back(out, job, pixels, clock, previous, hold, False, spill=spill)
                del pixels, job
        log.info("H3 Region Redraw: composited %d crops in %.2f s (canvas %.2f, align %.2f, paste %.2f)",
                 len(self.crops), time.perf_counter() - start, clock["canvas"], clock.get("aligned", 0.), clock.get("pasted", 0.))
        return out


def refine(images: torch.Tensor, crops: list[Crop], redraw, paste: str = "mask", grow: float = GROW,
           feather: float = FEATHER, keep: torch.Tensor | PackedMask | None = None, compare: bool = False,
           *, copy_output: bool = False, temporal_blend: int = 0, original_clips: dict | None = None,
           refined_clips: dict | None = None, pack_areas=False, after_decode=None,
           motion_subjects=(), image_feather=IMAGE_FEATHER, plan: PastePlan | None = None) -> tuple[torch.Tensor, list]:
    """Cut every crop out of images, redraw them a few at a time with redraw([Job]) -> [frames], and feather them
    back, in place. keep is what stays as it is around a repair; a subject is pasted over it. With compare, returns
    per crop before beside after at the canvas size along with the output frames."""
    jobs = [(crop, s, count, hold) for crop in crops for s, count, hold in redraw_spans(crop, temporal_blend)]
    output, tail = images, None
    from .region_spill import RegionSpill
    spill = None
    if copy_output and jobs:
        # A small source can still yield several large full-length face crops.
        ports = int(original_clips is not None) + int(refined_clips is not None)
        clip_pixels = sum(len(crop.frames) * math.prod(crop.shape) for crop in crops)
        spill = RegionSpill.for_images(images, clip_pixels * images.shape[-1] * torch.float16.itemsize * ports)
    compares, clock = {c.number: [] for c in crops} if compare else {}, Stopwatch()
    deferred = deque()

    def paste_window(job, new, hold):
        nonlocal output, tail
        if copy_output and output is images:
            with clock("canvas"):
                output = _paste_canvas(images, spill, crops)
        preview, tail = put_back(output, job, new, clock, tail, hold, compare, spill=spill)
        if compare:
            compares[job.crop.number].append(preview)
        if job.start + len(new) == len(job.crop.frames):
            job.crop.weights = None
            job.crop.sampling_weights = None
            job.crop.image_weights = None
            job.crop.paste_weights = None
            job.crop.parts.clear()

    jobs_left = len(jobs)
    for batch in _redraw_batches(jobs, motion_subjects):
        jobs_left -= len(batch)
        # A large reel can keep its masks packed through both VAE padding and latent pooling.
        packed = pack_areas and sum(n * math.prod(crop.shape) for crop, _, n, _ in batch) >= 64 * 1024 ** 2
        with clock("cut"):
            ready = []
            for crop, s, n, _ in batch:
                job = cut(images, crop, s, n, paste, grow, feather, None if crop.subject else keep,
                          pack_area=packed, image_feather=image_feather)
                if spill is not None:
                    mapped = spill.clip(job.pixels)
                    job.source_mapped = mapped is not job.pixels
                    job.pixels = mapped
                    del mapped
                ready.append(job)
        with clock("redrawn"):
            redrawn = redraw(ready)
        pending = deque(ready)
        take = deque(redrawn).popleft if isinstance(redrawn, (list, tuple)) else iter(redrawn).__next__
        del ready, redrawn
        for _, _, _, hold in batch:
            with clock("redrawn"):
                new = take()
            job = pending.popleft()
            split = spill is not None and len(new) != len(job.crop.frames)
            if split:
                new = spill.clip(new)
            if original_clips is not None:
                # Ordinary one-window source clips already own the file mapping made at cut time.
                single_window = len(job.crop.frames) == len(job.pixels)
                assembled = not single_window or job.pixels.untyped_storage().nbytes() != job.pixels.nbytes
                store_clip(original_clips, job, job.pixels, hold, spill=spill if assembled else None)
                if single_window:
                    # Paste from the same source frames, freeing any sampling-only anchors.
                    job.pixels = original_clips[job.crop.number]
            if refined_clips is not None:
                store_clip(refined_clips, job, new, hold, spill=spill)
            if plan is not None:
                if hold:
                    plan.tails[job.crop.number, job.start] = new[-hold:].detach().to("cpu", torch.float16, copy=True)
            elif spill is None:
                paste_window(job, new, hold)
            else:
                # The two clip ports already retain the decoded pixels. Composite in the same order
                # after all reels finish so the full IMAGE never overlaps H3 sampling or VAE decoding.
                if refined_clips is not None and len(new) == len(job.crop.frames) and new.dtype == torch.float16:
                    new = refined_clips[job.crop.number]
                elif not split:
                    new = spill.clip(new)
                deferred.append((job, new, hold))
            del job, new
        del take
        # Legacy compare workflows do not retain the source crops as outputs. Release
        # each batch's source working set when later batches still need to be sampled.
        if original_clips is None and jobs_left:
            while deferred:
                paste_window(*deferred.popleft())
    if (deferred or (plan is not None and spill is not None)) and after_decode is not None:
        after_decode()
    while deferred:
        paste_window(*deferred.popleft())
    if spill is not None:
        from comfy.model_management import throw_exception_if_processing_interrupted
        from .region_spill import ClipWindows
        for clips in (original_clips, refined_clips):
            for number, windows_ in (clips or {}).items():
                if isinstance(windows_, ClipWindows):
                    clips[number] = windows_.finish(spill, check_interrupt=throw_exception_if_processing_interrupted)
    log.info("H3 Region Redraw: crops cut %.2f s, redrawn %.2f s, output canvas %.2f s, aligned %.2f s, pasted %.2f s",
             *(clock.get(k, 0.0) for k in ("cut", "redrawn", "canvas", "aligned", "pasted")))
    return output, [c[0] if len(c) == 1 else torch.cat(c) for c in compares.values()]


# ======================================================================= the node

def numbered(inputs: dict | None) -> dict:
    """{1: value} from an Autogrow's {"name_1": value}, leaving out what isn't connected."""
    return {int(k.rsplit("_", 1)[-1]): v for k, v in (inputs or {}).items() if v is not None}


def plain(masks: torch.Tensor) -> torch.Tensor:
    return masks[None] if masks.dim() == 2 else masks


def sized(mask: torch.Tensor, hw) -> torch.Tensor:
    """A [n, h, w] bool mask at another size."""
    if tuple(mask.shape[1:]) == tuple(hw):
        return mask
    return F.interpolate(mask[:, None].float(), size=tuple(hw), mode="nearest")[:, 0] > 0.5


def denoised(sigmas: torch.Tensor, denoise: float) -> torch.Tensor:
    """Reproduce the schedule suffix requested by an older Region Redraw workflow."""
    steps = round(max(len(sigmas) - 1, 0) * denoise)
    return sigmas[-(steps + 1):]


def _source_motion(images, job, before, count):
    """Crop exactly the sampler window, including its locked source anchors. Hold the final frame on H3's grid."""
    from comfy_extras.nodes_minimax_h3 import temporal_shape

    crop = job.crop
    centre = crop.frames[job.start:job.start + len(job.pixels)]
    first, last = centre[0], centre[-1]
    lead = list(range(first - before, first))
    tail = list(range(last + 1, last + 1 + count - before - len(centre)))
    frames = lead + centre + tail
    boxes = {f: crop.pos[f] for f in centre}
    boxes.update(dict.fromkeys(lead, crop.pos[first]))
    boxes.update(dict.fromkeys(tail, crop.pos[last]))

    scale = min(1.0, 240 / min(crop.shape), 256 / max(crop.shape))
    h, w = (max(1, round(s * scale)) for s in crop.shape)
    ph, pw = -h % 32, -w % 32
    aligned, _, _ = temporal_shape(count)
    video = torch.empty((aligned, h + ph, w + pw, 3), dtype=torch.float32, device="cpu")
    top, left = ph // 2, pw // 2
    for i in range(0, count, 32):
        part = windows(images, frames[i:i + 32], boxes, (h, w))[..., :3]
        dest = video[i:i + len(part)]
        # Convert straight into the reference and extend its four edges in place.
        rows = dest[:, top:top + h]
        rows[:, :, left:left + w].copy_(part)
        rows[:, :, :left].copy_(part[:, :, :1])
        rows[:, :, left + w:].copy_(part[:, :, -1:])
        dest[:, :top].copy_(rows[:, :1])
        dest[:, top + h:].copy_(rows[:, -1:])
    if aligned > count:
        video[count:].copy_(video[count - 1])
    return video


def _prepare_reference(image: torch.Tensor, refine_size: int) -> torch.Tensor:
    """Enlarge small pictures once. H3's max mode only scales down and aligns to 32 pixels."""
    h, w = image.shape[1:3]
    short = max(32, (refine_size + 16) // 32 * 32)
    # Keep narrow labels within the largest redraw canvas without stretching them.
    scale = min(short / min(w, h), MAX_RATIO * short / max(w, h))
    if scale <= 1:
        return image
    width, height = (max(32, round(side * scale / 32) * 32) for side in (w, h))
    if width < w or height < h:
        return image
    from comfy.utils import common_upscale
    # H3 uses only the first frame of a picture input.
    return common_upscale(image[:1, ..., :3].movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)


def reference_cond(clip, vae, prompt: str, image: torch.Tensor, shape: tuple[int, int], video=None):
    """In max mode the reference sizes come from the sources. The canvas sizes only the unused latent output."""
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
    return MiniMaxH3ReferenceToVideo.execute(clip, prompt, shape[1], shape[0], len(video) if video is not None else 5,
                                             "max", vae, ref_images={"ref_image_1": image},
                                             ref_videos={"ref_video_1": video} if video is not None else None).result[0]


def _stock_reference_encoder(clip, vae):
    """Only reuse conditions when H3's native tokenizer, text encoder and deterministic VAE build them."""
    if not _native_half_input(vae):
        return False
    try:
        from comfy.sd import CLIP
        from comfy.text_encoders.minimax import MiniMaxH3ClipModel, MiniMaxH3TEModel, MiniMaxH3Tokenizer, MiniMaxQwenSDTokenizer
    except ImportError:
        return False

    if type(clip) is not CLIP or type(clip.tokenizer) is not MiniMaxH3Tokenizer:
        return False
    tokenizer, text = clip.tokenizer, clip.cond_stage_model
    tokens, qwen = getattr(tokenizer, "qwen3vl_32b", None), getattr(text, "qwen3vl_32b", None)
    # te() creates a native subclass for the checkpoint's dtype and quantization metadata.
    if (not isinstance(text, MiniMaxH3TEModel) or type(text).__module__ != MiniMaxH3TEModel.__module__
            or type(tokens) is not MiniMaxQwenSDTokenizer or type(qwen) is not MiniMaxH3ClipModel):
        return False
    if ({"tokenize", "encode_from_tokens", "encode_from_tokens_scheduled"}.intersection(vars(clip))
            or any("tokenize_with_weights" in vars(t) for t in (tokenizer, tokens))
            or any("encode_token_weights" in vars(m) for m in (text, qwen))):
        return False
    coder, patcher = vae.first_stage_model, getattr(vae, "patcher", None)
    return (getattr(patcher, "model", None) is coder and "encode" not in vars(coder)
            and not any(getattr(patcher, name, None) for name in (
                "patches", "object_patches", "weight_wrapper_patches", "hook_patches", "injections", "callbacks", "wrappers")))


def release_finished_text_encoder(clip, model):
    """Free the finished encoder on a GPU too small to keep it alongside the denoiser."""
    from comfy import model_management as mm
    from comfy.model_patcher import ModelPatcher

    encoder = getattr(clip, "patcher", None)
    unload = getattr(mm, "unload_model_and_clones", None)
    if not callable(unload) or not isinstance(encoder, ModelPatcher) or not isinstance(model, ModelPatcher):
        return
    device = encoder.load_device
    if (device.type == "cuda" and device == model.load_device and encoder.is_dynamic()
            and encoder is not model and not encoder.is_clone(model)
            and encoder.model_size() + model.model_size() > mm.get_total_memory(device)):
        unload(encoder, unload_additional_models=False)


def release_finished_sampler_ram(model, output_bytes, *, output_pending, label="denoiser host staging before decode"):
    """Give the completed denoiser's host staging back to a large CPU composite under RAM pressure."""
    if output_bytes < 1024 ** 3:
        return
    from comfy import memory_management, model_management as mm
    from comfy.model_patcher import ModelPatcher

    release = getattr(model, "partially_unload_ram", None)
    if (not isinstance(model, ModelPatcher) or not callable(release) or not model.is_dynamic()
            or mm.intermediate_device().type != "cpu"):
        return
    target = max(2 * 1024 ** 3, getattr(memory_management, "RAM_CACHE_HEADROOM", 0))
    if output_pending:
        target += output_bytes
    shortfall = target - mm.get_free_memory(torch.device("cpu"))
    if shortfall > 0:
        freed = release(shortfall)
        if freed:
            log.info("H3 Region Redraw: released %.2f GiB of %s", freed / 1024 ** 3, label)


def release_before_paste(model, vae, output_bytes):
    """Large CPU composites can now release their own finished H3 models before the canvas is allocated."""
    from comfy import model_management as mm
    from comfy.model_patcher import ModelPatcher

    if mm.get_free_memory(torch.device("cpu")) >= output_bytes + 2 * 1024 ** 3:
        return
    for patcher in (model, getattr(vae, "patcher", None)):
        if not isinstance(patcher, ModelPatcher) or patcher.load_device.type != "cuda" or not patcher.is_dynamic():
            continue
        release_finished_sampler_ram(patcher, output_bytes, output_pending=True, label="host staging before paste")
        unload = getattr(mm, "unload_model_and_clones", None)
        if callable(unload):
            unload(patcher, unload_additional_models=False)


def select_regions(subjects, masks, height, width, shots, max_size, paste="mask", *, min_frames=MIN_FRAMES, temporal_blend=TEMPORAL_BLEND,
                   sam_masks: dict[int, SAMObjectMask] | None = None):
    """Keep label grids only for regions that will be redrawn."""
    runs, keep = [], None
    label_mode = "cropped" if paste == "mask" else "none"
    for i, m in sorted(subjects.items()):
        labels, regions = split_regions(m, height, width, subject=True, label_mode=label_mode)
        for r in link_regions(regions, shots, min_frames=0):
            r.labels, r.subject = labels, i
            runs.append(r)
    ordinary = sam_masks if sam_masks is not None else ({None: masks} if masks is not None else {})
    if subjects and ordinary:
        ordered = [subjects[i] for i in sorted(subjects)]
        first = ordered[0]  # the original union grid, even when other subjects use different resolutions
        keep = PackedMask.empty(first.shape)
        batch = min(at_once(*m.shape[1:]) for m in ordered)
        for start in range(0, len(first), batch):
            span = slice(start, start + batch)
            union = first[span].cpu() > 0.5
            for m in ordered[1:]:
                union |= sized(m[span].cpu() > 0.5, first.shape[1:])
            keep.write(start, union)
    number = 0
    for sam_id, mask in ordinary.items():
        # A tracked object can show on both sides of an occluder. Group its nearby
        # pieces like a subject mask; only pixels that SAM actually selected are relabelled.
        labels, regions = split_regions(mask, height, width, subject=sam_id is not None, exclude=keep,
                                        label_mode=label_mode)
        for r in link_regions(regions, shots, min_frames=0):
            number += 1
            r.number, r.labels, r.sam_id = number, labels, sam_id
            runs.append(r)
    chosen, rows = [], []
    for run in runs:
        pieces = size_filtered_runs(run, max_size, temporal_blend)
        kept = [p for p in pieces if len(p.boxes) > min_frames]
        chosen.extend(kept)
        status = ""
        if len(kept) < len(pieces):
            status = "redraw qualifying sections" if kept else "skipped by min_frames"
        rows.append(report([run], max_size, selection_status=status))
        for p in pieces:
            if len(p.boxes) <= min_frames:
                rows.append(f"  skipped frames {p.first}-{p.last}: {len(p.boxes)} tracked frames <= min_frames {min_frames}")
    return chosen, keep if any(not r.subject for r in chosen) else None, "\n".join(rows) or "nothing in the masks"


def separate_sam_masks(group_size, track_data, indices, frames):
    if group_size == 0 and track_data is not None:
        selected = sam_object_masks(track_data, indices, frames)
        if selected:
            return selected
    return None


class H3RegionRedraw(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Arbor_H3RegionRedraw", "Region Redraw for MiniMax H3", CAT_SAMPLING,
            "Repair masked details in a finished video, including faces, hands and objects. A subject can also be replaced "
            "using a reference picture. Each region is cropped, enlarged, "
            "redrawn with a feathered sampling mask and returned to its source frames.",
            [IO.Image.Input("images", tooltip="The finished video's frames"),
             IO.Model.Input("model", tooltip="The H3 model, after its LoRAs"),
             IO.Clip.Input("clip", tooltip="The H3 text encoder"),
             IO.Vae.Input("vae", tooltip="The H3 video VAE"),
             IO.Mask.Input("masks", optional=True, lazy=True,
                           tooltip="One mask per frame. Connect SAM3 Track to Mask here and set group size to 0 "
                                   "to redraw its selected object IDs separately. Subject masks take precedence."),
             IO.Autogrow.Input("subject_masks", optional=True, template=IO.Autogrow.TemplateNames(
                 input=IO.Mask.Input("subject_mask", tooltip="One subject, redrawn alone, from the reference of the same number"),
                 names=[f"subject_mask_{i}" for i in range(1, 10)], min=0)),
             IO.Autogrow.Input("subject_references", optional=True, template=IO.Autogrow.TemplateNames(
                 input=IO.Image.Input("subject_reference", tooltip="Small references are enlarged with Lanczos to match refine size. "
                                                                   "Use <Picture 1> in the prompt."),
                 names=[f"subject_reference_{i}" for i in range(1, 10)], min=0)),
             IO.MultiType.Input("audio", types=[IO.Audio, IO.Latent], optional=True,
                                tooltip="Source soundtrack or H3 audio/AV latent, starting at frame 0. "
                                        "Every region uses the same soundtrack at 24 fps."),
             IO.Vae.Input("audio_vae", optional=True,
                          tooltip="MiniMax H3 audio VAE. Required for AUDIO, unused for a latent."),
             IO.Sampler.Input("sampler", tooltip="Connect KSamplerSelect set to lcm for the tested repair settings."),
             IO.Sigmas.Input("sigmas", tooltip="Use the entire connected schedule. Set the starting sigma and steps upstream."),
             IO.String.Input("prompt", multiline=True, default=DEFAULT_PROMPT,
                             tooltip="Describe the masked detail in H3's prompt format. The default follows the source appearance and motion. "
                                     "A subject's picture is <Picture 1>. Include <Video 1> to use "
                                     "that subject's source crop as a motion reference."),
             IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                          control_after_generate=IO.ControlAfterGenerate.fixed),
             IO.Int.Input("refine_size", default=REFINE_SIZE, min=384, max=1536, step=32,
                          tooltip="Short edge in pixels for one region, rounded to the nearest multiple of 32. A crop shared by several "
                                  "regions can use a larger canvas to preserve detail."),
             IO.Float.Input("context", default=CONTEXT, min=1.0, max=6.0, step=0.1,
                             tooltip="Preferred surrounding context as a multiple of the region. The crop can expand "
                                     "to fit the grown contour and the sampling transition."),
             IO.Int.Input("max_size", default=480, min=16, max=2048, step=8,
                          tooltip="Maximum tracked long edge in source pixels for both region and subject masks, "
                                  "including subjects with reference images. A short transition can extend past this limit."),
             IO.Int.Input("group_size", default=GROUP_SIZE, min=0, max=2048, step=32,
                          tooltip="Maximum shared crop size in source pixels. At 0, each region has its own crop "
                                  "and each crop window is sampled independently. "
                                  "A direct SAM3 Track to Mask connection then keeps selected object IDs apart."),
             IO.Int.Input("min_frames", optional=True, default=MIN_FRAMES, min=0, max=MAX_FRAMES, step=1,
                          tooltip="Skip a region section with this many tracked frames or fewer after size filtering. "
                                  "0 allows sections of any length."),
             IO.Combo.Input("paste", options=["mask", "bbox"], default="mask",
                            tooltip="Mask follows each frame's selection. At zero growth, only selected source pixels "
                                    "are pasted. Bbox uses a steady rectangle around the region."),
             IO.Float.Input("grow", default=0.15, min=0.0, max=1.0, step=0.01,
                             tooltip="Expand the shared sampling and paste contour by this fraction of the region size."),
             IO.Float.Input("feather", default=0.0, min=0.0, max=0.5, step=0.01,
                             display_name="sampling feather",
                             tooltip="Feather the denoise mask during sampling, relative to the region size. "
                                     "Set 0 for a hard sampling mask."),
             IO.Int.Input("temporal_blend", optional=True, default=TEMPORAL_BLEND, min=0, max=32, step=1,
                          tooltip="Extra tracked frames on the oversized side of a max_size crossing. H3 eases the "
                                   "repair over these existing frames for region and subject masks. 0 cuts at the size limit."),
             IO.Float.Input("image_feather", optional=True, default=IMAGE_FEATHER, min=0.0, max=0.5, step=0.01,
                            display_name="paste feather",
                            tooltip="Blend the decoded crop inward from the grown contour, independently of "
                                    "sampling feather. Set 0 for a hard paste edge. With a fixed seed, changing only "
                                    "this width reuses cached crops when available.")],
            [IO.Image.Output(display_name="images"),
             IO.Image.Output(display_name="original_clips", is_output_list=True,
                             tooltip="Source crop for each repaired region, at the sampling size, in report order."),
             IO.Image.Output(display_name="refined_clips", is_output_list=True,
                             tooltip="Matching crops decoded by H3 with the sampled edge, before alignment and compositing."),
             IO.String.Output(display_name="report")],
            ["face", "small face", "face fix", "face detailer", "adetailer", "h3", "refine", "mask", "inpaint", "replace",
             "region", "detail"],
            input_list=False, accept_all_inputs=True)

    @classmethod
    def check_lazy_status(cls, group_size, images, _sam3_track=None, _sam3_indices="", **inputs):
        if "masks" in inputs and inputs["masks"] is None:
            if separate_sam_masks(group_size, _sam3_track, _sam3_indices, len(images)) is None:
                return ["masks"]
        return []

    @classmethod
    def execute(cls, *args, **inputs) -> IO.NodeOutput:
        # Older Python callers passed a numeric strength between sigmas and the prompt.
        if len(args) > 6 and not isinstance(args[6], str):
            inputs["denoise"] = args[6]
            args = args[:6] + args[7:]
        output, _ = cls._process(False, *args, **inputs)
        return output

    @staticmethod
    def _process(defer_paste, /, model, vae, clip, images, sampler, sigmas, prompt, seed, refine_size, context, max_size,
                 group_size, paste, grow, feather, compare=None, masks=None, subject_masks=None,
                 subject_references=None, temporal_blend=TEMPORAL_BLEND, *, min_frames=MIN_FRAMES, image_feather=IMAGE_FEATHER,
                 audio=None, audio_vae=None, _sam3_track=None, _sam3_indices="",
                 **legacy_inputs) -> tuple[IO.NodeOutput, PastePlan | None]:
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.utils import ProgressBar
        from comfy_execution.graph_utils import ExecutionBlocker

        # accept_all_inputs forwards saved constants and links from legacy API prompts.
        legacy_denoise = float(legacy_inputs.get("denoise", 1.0))
        if not 0.0 <= legacy_denoise <= 1.0:
            raise ValueError("Region Redraw: legacy denoise must be between 0 and 1.")
        if not 0.0 <= image_feather <= 0.5:
            raise ValueError("Region Redraw: paste feather must be between 0 and 0.5.")

        start = time.perf_counter()
        # In a saved API prompt an explicit compare switch still controls the old side-by-side output on slot 1.
        no_clips = ExecutionBlocker(None)
        no_originals = (ExecutionBlocker("Region Redraw: turn compare on to get the compare clips")
                        if compare is False else no_clips)

        n, height, width = images.shape[:3]
        sam_masks = separate_sam_masks(group_size, _sam3_track, _sam3_indices, n)
        subjects = {i: plain(m) for i, m in numbered(subject_masks).items()}
        refs = numbered(subject_references)
        masks = None if masks is None else plain(masks)
        for m in [*subjects.values(), *([] if masks is None else [masks])]:
            if m.shape[0] != n:
                raise ValueError(f"Region Redraw: {n} frames, but {m.shape[0]} masks")
        shots = shot_starts(images)
        chosen, keep, text = select_regions(subjects, masks, height, width, shots, max_size, paste,
                                            min_frames=min_frames, temporal_blend=temporal_blend, sam_masks=sam_masks)
        for i in sorted(set(refs) - set(subjects)):
            text += f"\nsubject reference {i} has no subject mask, so it was not used"
        log.info("H3 Region Redraw: shots start at %s\n%s", shots, text)
        if sigmas is not None and legacy_denoise < 1:
            total = max(0, len(sigmas) - 1)
            sigmas = denoised(sigmas, legacy_denoise)
            text += f"\nlegacy denoise {legacy_denoise:g}: using the last {max(0, len(sigmas) - 1)} of {total} steps"
        if legacy_denoise == 0:
            text += "\ndenoise 0 leaves everything as it was"
        elif sigmas is not None and len(sigmas) < 2:
            text += "\nno sampling steps in the sigma schedule"
        if not chosen or sigmas is None or len(sigmas) < 2:
            return IO.NodeOutput(images, no_originals, no_clips, text), None

        dialogue = None
        if audio is not None:
            dialogue, audio_report = prepare_dialogue(audio, audio_vae, n)
            text += "\n" + audio_report
            log.info("H3 Region Redraw: %s", audio_report)

        crops = plan_crops(group_runs(chosen, group_size, refine_size, context, smallest(height, width)), height,
                           width, refine_size, context, paste=paste, grow=grow, feather=feather)
        for crop in crops:
            crop.native_spatial = feather > 0
            if crop.native_spatial and paste == "mask" and grow:
                crop.edge_tapers = _replacement_edge_tapers(crop, height, width, grow, feather)
        coder = getattr(vae, "first_stage_model", None)
        # temporal_shape() and latent_area() must describe the same 1 + 4*4 frame cycle.
        temporal_codec = tuple(getattr(coder, name, None) for name in
                               ("clip_length", "vae_ratio_t", "tokens_chunk_size", "frame_pre_padding"))
        if temporal_blend and temporal_codec == (17, 4, 5, 3):
            for crop in crops:
                crop.native_transition = any(0 < gain < 1 for run in crop.group for gain in run.blend)
        if paste == "mask" and grow == 0:
            for crop in crops:
                if crop.subject:
                    crop.source_mask = subjects[crop.subject]
                elif sam_masks is not None:
                    crop.source_mask = sam_masks[crop.group[0].sam_id]
                else:
                    crop.source_mask = masks

        planned = time.perf_counter()
        # Share the prepared image across all crops and motion windows for this subject.
        for subject in sorted({c.subject for c in crops if c.subject and c.subject in refs}):
            image = refs[subject]
            refs[subject] = _prepare_reference(image, refine_size)
            if refs[subject] is not image:
                rh, rw = refs[subject].shape[1:3]
                text += f"\nsubject {subject} reference: {image.shape[2]} x {image.shape[1]} -> {rw} x {rh} (Lanczos)"
        positive = None
        if any(not c.subject or c.subject not in refs for c in crops):
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        conds = {}  # Static references are encoded before sampling.
        # The stock encoder returns posterior means. Identical pictures therefore share one condition
        # across canvases. Keep custom (potentially stochastic) VAEs' original encoding schedule.
        reference_canvas = (32, 32) if refs and _stock_reference_encoder(clip, vae) else None
        motion_subjects = {c.subject for c in crops if c.subject in refs} if legacy_denoise == 1.0 and "<Video 1>" in prompt else set()
        for c in crops:
            if not c.subject or c.subject not in refs:
                continue
            key = c.subject, reference_canvas or c.shape
            if c.subject not in motion_subjects and key not in conds:
                conds[key] = reference_cond(clip, vae, prompt, refs[c.subject], key[1])
        if len(crops) > 1:
            release_finished_text_encoder(clip, model)
        conditioning_seconds = time.perf_counter() - planned
        windows_to_sample = sum(len(redraw_spans(c)) for c in crops)
        bar = ProgressBar(windows_to_sample * (len(sigmas) - 1))
        remaining_windows = windows_to_sample

        def motion_condition(job, before, count):
            nonlocal conditioning_seconds
            begin = time.perf_counter()
            video = _source_motion(images, job, before, count)
            condition = reference_cond(clip, vae, prompt, refs[job.crop.subject], reference_canvas or job.crop.shape, video)
            del video
            release_finished_text_encoder(clip, model)
            conditioning_seconds += time.perf_counter() - begin
            return condition

        def redraw(jobs):
            nonlocal remaining_windows
            throw_exception_if_processing_interrupted()
            # cut() has cached weights for these crops' entire runs, including any later time slices.
            clips, spans = [], []
            for job in jobs:
                if not defer_paste:
                    for run in job.crop.group:
                        run.labels = None
                condition = conds.get((job.crop.subject, reference_canvas or job.crop.shape), positive)
                item, before = boundary_clip(job, images, shots, temporal_blend, condition, seed + job.crop.number)
                if dialogue is not None:
                    first = job.crop.frames[job.start] - before
                    item = item._replace(audio=dialogue_window(dialogue, first, len(item.pixels)))
                if group_size == 0:
                    # A preceding crop changes H3's temporal context and the noise at this window's first frame.
                    item = item._replace(isolate=True)
                if job.crop.subject in motion_subjects:
                    make_condition = functools.partial(motion_condition, job, before, len(item.pixels))
                    item = item._replace(cond=make_condition if reference_canvas is not None else make_condition())
                clips.append(item)
                spans.append(slice(before, before + len(job.pixels)))
            drawn = redraw_batch(model, vae, clips, sampler, sigmas, bar.update, stream=True)
            remaining_windows -= len(jobs)
            if remaining_windows == 0:
                release_finished_sampler_ram(model, images.nbytes, output_pending=len(jobs) == windows_to_sample)
            # Do not keep the previous full decode (including context) alive while decoding the next crop.
            decoded = iter(drawn)
            return (next(decoded)[span] for span in spans)

        # Comfy caches the entire output tuple. Capture decoded pixels before paste even if the first run
        # only requests the finished video, so connecting a clip later reads exactly that generation.
        originals = {} if compare is None else None
        refined = {}
        plan = None
        if defer_paste:
            plan = PastePlan(crops, originals, refined, paste, grow, _compressed_support(keep) if keep is not None else None)
        out, compares = refine(images, crops, redraw, paste, grow, feather, keep, bool(compare), copy_output=True,
                               image_feather=image_feather, plan=plan,
                               original_clips=originals, refined_clips=refined, pack_areas=True, motion_subjects=motion_subjects,
                               after_decode=lambda: release_before_paste(model, vae, images.nbytes))
        if plan is not None:
            plan.compact()
        log.info("H3 Region Redraw: plan %.2f s, conditioning %.2f s (including references), %d crops, total %.2f s",
                 planned - start, conditioning_seconds, len(crops), time.perf_counter() - start)
        # Sampling and seed offsets use processing order. Present the results in source-frame order.
        chronological = sorted(crops, key=lambda c: c.frames[0])
        source_clips = compares or originals
        source_clips = [source_clips[c.number] for c in chronological] if source_clips else no_originals
        generated_clips = [refined[c.number] for c in chronological] if refined else no_clips
        reports = [paste_report(c, clip_number=i) for i, c in enumerate(chronological, 1)]
        return IO.NodeOutput(out, source_clips, generated_clips, "\n".join([text, "", *reports])), plan


NODES = [H3RegionRedraw]

# ComfyUI evicts whole nodes under RAM pressure. Keep the reusable crop outputs in their
# own cache entry so reading a crop does not require the much larger composited video.
REGION_CLIPS = IO.Custom("ARBOR_H3_REGION_CLIPS")
REGION_PASTE = IO.Custom("ARBOR_H3_REGION_PASTE")


class H3RegionRun(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return replace(H3RegionRedraw.define_schema(), node_id="Arbor_H3RegionRun", display_name="H3 Region Redraw (execution)",
                       is_dev_only=True, search_aliases=[], outputs=[IO.Image.Output(), REGION_CLIPS.Output()])

    @classmethod
    def check_lazy_status(cls, **inputs):
        return H3RegionRedraw.check_lazy_status(**inputs)

    @classmethod
    def execute(cls, _defer_paste=False, **inputs):
        output, plan = H3RegionRedraw._process(_defer_paste, **inputs)
        images, originals, refined, report = output.result
        # Expanded API workflows link directly to the private clip node's original socket order.
        return IO.NodeOutput(None if _defer_paste else images, (originals, report, refined, plan))


class H3RegionClips(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Arbor_H3RegionClips", "H3 Region Clip Outputs", CAT_SAMPLING,
                      "The local crops and report from one redraw.", [REGION_CLIPS.Input("bundle")],
                      [REGION_PASTE.Output(display_name="ready"), IO.Image.Output(is_output_list=True),
                       IO.String.Output(), IO.Image.Output(is_output_list=True)], input_list=False, is_dev_only=True)

    @classmethod
    def execute(cls, bundle):
        originals, report, refined, plan = bundle
        return IO.NodeOutput(plan if plan is not None else True, originals, report, refined)


class H3RegionVideo(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Arbor_H3RegionVideo", "H3 Region Video Output", CAT_SAMPLING,
                      "Composite cached H3 crops into the source video.",
                      [IO.Image.Input("images"), REGION_PASTE.Input("ready"),
                       IO.Float.Input("image_feather", optional=True, default=IMAGE_FEATHER, min=0., max=.5, step=.01)],
                      [IO.Image.Output()],
                      input_list=False, is_dev_only=True)

    @classmethod
    def execute(cls, images, ready, image_feather=IMAGE_FEATHER):
        if not 0. <= image_feather <= .5:
            raise ValueError("Region Redraw: paste feather must be between 0 and 0.5.")
        return IO.NodeOutput(ready.render(images, image_feather) if isinstance(ready, PastePlan) else images)


EXECUTION_NODES = [H3RegionRun, H3RegionClips, H3RegionVideo]
