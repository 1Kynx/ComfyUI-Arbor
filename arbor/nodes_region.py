"""Region Redraw for MiniMax H3: redraw part of a finished video at the size the model draws well.

A face a few dozen pixels wide is more than the model can draw at 2K, whatever the sampler does. Here each region of the
mask is cropped, enlarged, redrawn inside a latent noise mask and feathered back into the video. Low noise repairs what
is there; high noise and a reference picture replace it. Which regions those are is the mask's business: any tool that
makes one will do. A subject has a mask of its own, wired to its picture, so what goes where is never worked out.

In the order things happen: the masks come apart into regions followed through each shot (Run), regions near each
other share a crop (Crop), a crop's frames are cut out and enlarged (Job), redrawn a few crops to a video, moved back
over where they were and feathered into the frames.
"""

import bisect
import copy
import functools
import logging
import math
import sys
import time
import zlib
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import groupby
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from .common import IO, schema
from .nodes_sampling import CAT_SAMPLING
from .region_sam_prompt import selected_object_ids

log = logging.getLogger("Arbor")

MAX_RATIO = 2.0                 # the longest a crop gets, either way
SQUARE_WITHIN = 1.4             # a crop this close to square is square: a lone face is
MAX_FRAMES = 243                # frames redrawn in one pass
MIN_FRAMES = 5                  # a shorter run is a blip in the mask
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
GROW = 0.12                     # mask dilation as a fraction of the region size
FEATHER = 0.03                  # edge softness as a fraction of the region size
TEMPORAL_BLEND = 8              # extra source frames on the oversized side of a size cutoff
CHUNK = 24                      # crops prepared per round, to be put together into a few videos
REEL_TOKENS = 24000             # crops of one canvas are sampled as one video of up to this many tokens
REFINE_SIZE = 768               # default short edge of the redraw canvas, in pixels
AT_ONCE = 2 ** 23               # pixels of a crop's frames worked on at once on the GPU: 40 frames of a 448 px canvas
ALIGN_MOST = 0.05               # share of the canvas's short edge a redrawn frame may be moved back by
ALIGN_SCALE = 0.05              # largest change of size a redrawn region may be put back with
# in the H3 prompt guide's format (docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md): no style named, so it suits any style;
# the audio is held silent, so the sound fields are N/A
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
        top, bottom = torch.searchsorted(rows, torch.tensor([y, y + patch.shape[0]])).tolist()
        left, right = torch.searchsorted(cols, torch.tensor([x, x + patch.shape[1]])).tolist()
        out = patch.new_zeros((len(rows), len(cols)))
        out[top:bottom, left:right] = patch[rows[top:bottom, None] - y, cols[left:right] - x]
        return out


class BlendWeights:
    """Lossless, independently readable CPU frames of the existing 8-bit feather weights."""

    def __init__(self, shape):
        self.shape = shape
        self.frames = []

    def append(self, weights):
        for frame in weights.contiguous().numpy():
            encoded = zlib.compress(frame, level=1)
            if len(encoded) >= frame.nbytes:
                encoded = frame.tobytes()
            if self.frames and encoded == self.frames[-1]:
                encoded = self.frames[-1]
            self.frames.append(encoded)

    def __getitem__(self, span):
        h, w = self.shape[1:]
        frames = self.frames[span]
        out = np.empty((len(frames), h, w), dtype=np.uint8)
        for i, data in enumerate(frames):
            raw = data if len(data) == h * w else zlib.decompress(data)
            out[i] = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)
        return torch.from_numpy(out)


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
        return self.sides[len(self.sides) // 2]

    @property
    def sides(self):
        return sorted(_side(b) for b in self.boxes.values())

    @property
    def least(self):
        """How small the face gets, past a stray frame or two."""
        return self.sides[len(self.sides) // 10]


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


def shot_starts(frames: torch.Tensor) -> list[int]:
    """First frame of each shot: a cut is a frame far more different from the last than the clip's usual change, and with
    nothing where it was: light sweeping over a shot changes as much, but leaves everything in place. Two cuts within a few
    frames are a flash, not a shot: what was in it would be too short to redraw."""
    if len(frames) < 2:
        return [0]
    changes, similarities = [], []
    thumbs = frames[:, ::8, ::8]
    step = at_once(*thumbs.shape[1:3])
    for i in range(1, len(frames), step):
        small = thumbs[i - 1:i + step].to("cpu", torch.float32).mean(-1)
        changes.append((small[1:] - small[:-1]).abs().mean((1, 2)))
        flat = small.flatten(1) - small.mean((1, 2))[:, None]
        similarities.append(F.cosine_similarity(flat[1:], flat[:-1], dim=1))
    change = torch.cat(changes)
    limit = max(0.04, 6 * float(change.median()))
    alike = torch.cat(similarities)
    starts = [0]
    for i, (c, a) in enumerate(zip(change.tolist(), alike.tolist())):
        if c > limit and a < SAME_SHOT and i + 1 - starts[-1] >= MIN_FRAMES:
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


def _joined(masks: torch.Tensor) -> torch.Tensor:
    """[n, h, w] bool with every piece grown by two pixels (each pixel's four neighbours, twice), so that pieces a
    couple of pixels apart touch."""
    x = masks
    for _ in range(2):
        grown = x.clone()
        grown[:, 1:] |= x[:, :-1]
        grown[:, :-1] |= x[:, 1:]
        grown[:, :, 1:] |= x[:, :, :-1]
        grown[:, :, :-1] |= x[:, :, 1:]
        x = grown
    return x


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
            patch = small[j:j + 1, rows, cols]
            found, count = ndimage.label(_joined(patch)[0].numpy(), structure=np.ones((3, 3)))
            found *= m[rows, cols]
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


def link_regions(regions: dict, shots: list[int]) -> list[Run]:
    """Follow the pieces from frame to frame within each shot. A merged mask can't say where one face ends, so faces
    that touch come and go as one piece: whatever overlaps stays in one run, or a face would change mid-shot as its crop
    changed. Apart from that, a face is found again by where it is and how large, even after being hidden for a moment.
    Numbered in order of appearance."""
    runs, active, shot = [], [], 0
    for f in sorted(regions):
        here = bisect.bisect(shots, f)
        if here != shot:
            active, shot = [], here
        seen = set()
        for part, box in sorted(regions[f], key=lambda p: -_side(p[1])):
            hits = []
            for r in active:
                last = r.boxes[r.last]
                touching = max(_inside(box, last), _inside(last, box)) > 0.5
                if touching and f - r.last <= 2 and max(_side(box), _side(last)) <= MAX_TOUCHING * min(_side(box), _side(last)):
                    hits.append(r)
            if hits:
                for other in hits[1:]:  # two faces came together
                    for g, b in other.boxes.items():
                        hits[0].add(g, b, other.parts[g])
                    runs.remove(other)
                    active.remove(other)
                best = hits[0]
            else:
                best, nearest = None, math.inf
                for r in active:
                    last = r.boxes[r.last]
                    far = math.dist(_centre(box), _centre(last))
                    large = max(_side(box), _side(last))
                    if (id(r) not in seen and f - r.last <= MAX_HIDDEN and far < nearest and far < MAX_CHANGE * large
                            and large <= MAX_CHANGE * min(_side(box), _side(last))):
                        best, nearest = r, far
            if best is None:
                best = Run({})
                runs.append(best)
                active.append(best)
            best.add(f, box, [part])
            seen.add(id(best))
    runs = sorted((r for r in runs if len(r.boxes) >= MIN_FRAMES), key=lambda r: r.first)
    for i, r in enumerate(runs):
        r.number = i + 1
    return runs


def report(runs: list[Run], max_size: int) -> str:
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
        rows.append(f"{name}: frames {r.first}-{r.last}, at {round(_middle(r)[0])}, "
                    f"{round(_middle(r)[1])}, {round(r.size)} px, {status}")
    return "\n".join(rows) or "nothing in the masks"


# ======================================================================= regions to crops

def canvas(ratio: float, size: int) -> tuple[int, int]:
    """(height, width) with size as the short edge, for a width / height of ratio."""
    ratio = min(max(ratio, 1 / MAX_RATIO), MAX_RATIO)
    return (size, round(size * ratio / 32) * 32) if ratio >= 1 else (round(size / ratio / 32) * 32, size)


def padded(bw: float, bh: float, face, context: float, least: float) -> tuple[float, float]:
    """The crop around regions spanning bw x bh, the largest of them face = (w, h): as much room around them as that
    region would have alone. A lone region gets context times itself."""
    return (max(least, bw) + (context - 1) * max(least, face[0]),
            max(least, bh) + (context - 1) * max(least, face[1]))


def fit_crop(bw: float, bh: float, size: int, context: float = CONTEXT, least: float = MIN_SIZE,
             face=None) -> tuple[float, float, tuple[int, int]]:
    """(crop width, crop height, (canvas height, canvas width)) for regions spanning bw x bh: square around a lone face,
    longer around faces side by side or stacked. A lone region's canvas has size as its short edge; regions sharing a
    crop get a larger canvas, so each is enlarged as much as it would be alone. The crop has the canvas's exact shape,
    so nothing is stretched."""
    face = face or (bw, bh)
    w, h = padded(bw, bh, face, context, least)
    ratio = 1.0 if 1 / SQUARE_WITHIN <= w / h <= SQUARE_WITHIN else w / h
    near = canvas(ratio, 1024)
    ch = max(h, w * near[0] / near[1])
    short = min(ch, ch * near[1] / near[0]) * size / (max(least, *face) * context)
    shape = canvas(ratio, max(size, round(short / 32) * 32))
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
    cw, ch, shape = fit_crop(bw, bh, size, context, least, _face(group))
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


def crop_window(group: list[Run], height: int, width: int, size: int = REFINE_SIZE, context: float = CONTEXT):
    """(frames, {frame: (x0, y0, crop width, crop height)}, canvas shape). The crop holds still and follows the faces only
    when they would otherwise near its edge. Its size follows them when they really grow, which keeps a face in a push-in
    equally large on the canvas all the way."""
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
    shape = fit_crop(*middle, size, context, least, face)[2]
    w, h = padded(*middle, face, context, least)
    if w > width or h > height:  # what the frame cuts off one way is no reason to lose the other way too
        shape = canvas(min(w, width) / min(h, height), size)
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
    typical = sorted(heights)[len(heights) // 2]
    if max(heights) <= typical * STEADY:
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
        # Keep the canvas aspect where it fits. At the frame edges the mask takes priority on both axes.
        sizes.append((max(bw, round(ch * ratio * scale, 3)), max(bh, round(ch * scale, 3))))
    # half of the margin is room to wander, the other half is what stays around the region
    xs = _hold([c[0] for c in centres], [max(s[0] - b[0], 0) / 4 for s, b in zip(sizes, spans)])
    ys = _hold([c[1] for c in centres], [max(s[1] - b[1], 0) / 4 for s, b in zip(sizes, spans)])
    pos = {}
    for f, (cx, cy), (cw, ch) in zip(frames, _glide(list(zip(xs, ys))), sizes):
        x = min(max(round(cx - cw / 2, 3), 0), width - cw)
        y = min(max(round(cy - ch / 2, 3), 0), height - ch)
        if f in union:
            # Gliding past a fast hand or a turn must still leave its whole current mask in the crop.
            left, top, right, bottom = union[f]
            x = min(max(x, right - cw), left)
            y = min(max(y, bottom - ch), top)
        pos[f] = (x, y, cw, ch)
    return frames, pos, shape


@dataclass
class Crop:
    """One crop through its frames, which follow one another: the regions in it, where it lies in the video at each
    frame, the canvas it is redrawn on, and what of it is pasted back."""
    group: list
    frames: list
    pos: dict                     # frame -> (x0, y0, width, height) in video pixels, fractions kept
    shape: tuple                  # the canvas, (height, width)
    number: int = 0               # among the crops of one video, from 0
    weights: BlendWeights | torch.Tensor | None = None  # uint8 blend weights on the largest box's grid
    parts: list = field(default_factory=list)  # bit-packed alignment masks on the canvas for a shared crop
    paste_weights: BlendWeights | None = None  # only when faces sharing a crop need different temporal strengths
    source_mask: torch.Tensor | SAMObjectMask | None = None  # original input for a mask paste with zero expansion
    native_transition: bool = False  # the sampler already returns boundary frames close to their source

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
                f"{self.shape[1]} x {self.shape[0]}, enlarged {least:.1f}{'' if short[0] == short[-1] else f'-{most:.1f}'}x")


def plan_crops(groups: list, height: int, width: int, size: int = REFINE_SIZE, context: float = CONTEXT) -> list[Crop]:
    return [Crop(g, *crop_window(g, height, width, size, context), number=i) for i, g in enumerate(groups)]


# ======================================================================= pixels in and out of a crop

def _gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable blur of [n, 1, h, w]."""
    r = max(1, math.ceil(sigma * 3))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def _dilate(x: torch.Tensor, kernel: int) -> torch.Tensor:
    """Square dilation of [n, 1, h, w], one axis at a time: on the CPU a wide square kernel takes minutes per crop."""
    x = F.max_pool2d(x, (kernel, 1), stride=1, padding=(kernel // 2, 0))
    return F.max_pool2d(x, (1, kernel), stride=1, padding=(0, kernel // 2))


def _px(v: float) -> int:
    """A fractional length as a whole number of cells, at least one."""
    return max(1, round(v))


@gpu_first
def paste_mask(group: list[Run], frames: list[int], pos: dict, height: int, width: int, paste: str = "mask",
               grow: float = GROW, feather: float = FEATHER, keep: torch.Tensor | PackedMask | None = None, *,
               quantized: bool = False, compress: bool = False, device):
    """[frames, h, w] blend weights on the largest crop's grid: the group's faces, grown over the head and feathered, away
    from keep. "mask" follows the mask's outline; "bbox" is a steady box that ignores it."""
    steady = [steady_boxes(r) for r in group] if paste == "bbox" else []
    grid = max(_px(p[3]) for p in pos.values()), max(_px(p[2]) for p in pos.values())
    usual = sorted(p[3] for p in pos.values())[len(pos) // 2]
    size = max(r.size for r in group)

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

    keys = []
    for f in frames:
        _, _, cw, ch = pos[f]
        here = size * ch / usual
        sigma = max(1.0, here * feather) if feather or paste == "bbox" else 0.0
        active_boxes = tuple(f in boxes for boxes in steady)
        keys.append((_px(ch), _px(cw), int(here * grow) * 2 + 1, sigma, active_boxes))
    dims = (len(frames), *grid)
    out = BlendWeights(dims) if compress else torch.empty(dims, dtype=torch.uint8 if quantized else torch.float32,
                                                         device="cpu")
    tail, written = None, 0
    for i, j in stretches(keys, at_once(*grid)):
        gh, gw, kernel, sigma, active_boxes = keys[i]
        masks = torch.stack([cut_mask(f) for f in frames[i:j]]).to(device, torch.float32)
        w = _dilate(masks[:, None], kernel)
        if sigma:
            w = _gaussian(w, sigma)
            if paste == "mask" and grow == 0:
                w *= masks[:, None]
        if keep is not None:
            protected = torch.stack([region(keep, f) > 0.5 for f in frames[i:j]]).to(device, torch.float32)
            w *= 1 - _dilate(protected[:, None], 9)
        if (gh, gw) != grid:
            w = F.interpolate(w, size=grid, mode="bilinear", align_corners=False)
        raw = w[:, 0].cpu()
        # Smooth movement only while the same boxes are present. A new box in a shared
        # crop must not leak backwards or fade the already visible box.
        if paste == "bbox":
            at_start = i == 0 or keys[i - 1][-1] != active_boxes
            at_end = j == len(frames) or keys[j][-1] != active_boxes
            blocks = [raw[:1].expand(2, -1, -1) if at_start else tail, raw]
            if at_end:
                blocks.append(raw[-1:].expand(2, -1, -1))
            held = torch.cat(blocks)
            tail = held[-4:].clone()
            n = len(held) - 4
            if n <= 0:
                continue
            raw = sum(held[k:k + n] for k in range(5)).div_(5)
        if quantized or compress:
            raw.mul_(255).round_()
        if compress:
            out.append(raw.byte())
        else:
            out[written:written + len(raw)].copy_(raw)
        written += len(raw)
    return out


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
    h, w = min(x.shape[2], hw[0]), min(x.shape[3], hw[1])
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
        for _ in range(iters):
            q = torch.stack([p[:, 0] / s, p[:, 1] / s, p[:, 2]], 1)
            wa = _warped(a, q, c, relative=(yy, xx))[:, 0]
            gy, gx = torch.gradient(wa, dim=(1, 2))
            J = torch.stack([gy, gx, gy * yy + gx * xx], 1)
            del gy, gx
            A = torch.einsum("nihw,njhw,nhw->nij", J, J, wt)
            v = -torch.einsum("nihw,nhw->ni", J, wa.sub_(b).mul_(wt))
            del J, wa
            tr = A.diagonal(dim1=1, dim2=2).sum(1)
            ok = torch.linalg.det(A) > 1e-12 * tr ** 3 + 1e-30
            A = torch.where(ok[:, None, None], A, torch.eye(3, device=A.device).expand_as(A))
            step = torch.linalg.solve(A, v) * ok[:, None]
            p = p + torch.stack([step[:, 0] * s, step[:, 1] * s, step[:, 2]], 1)
            dy, dx, scale = step.abs().amax(0).tolist()
            if dy < 0.01 and dx < 0.01 and scale < 1e-4:
                break
    return p, centre


@gpu_first
def align(before: torch.Tensor, after: torch.Tensor, areas: list, *, device, spill=None) -> tuple[torch.Tensor, float]:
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
                return _align_frames(before, after, areas, device=device, contiguous_output=True, out=out)
        largest = 0.0

        def blocks():
            nonlocal largest
            # offsets() tests convergence across its batch. Preserve the exact original batches.
            step = at_once(*after.shape[1:3])
            for i in range(0, len(after), step):
                span = slice(i, i + step)
                masks = [a.view(span) if isinstance(a, PackedMask) else a[span] for a in areas]
                pixels, moved = _align_frames(before[span], after[span], masks, device=device, contiguous_output=True)
                largest = max(largest, moved)
                yield pixels
                del pixels

        result = mapped_frame_chunks(after.shape, torch.float32, blocks, spill.directory,
                                     check_interrupt=throw_exception_if_processing_interrupted)
        if result is not None:
            return result, largest
    return _align_frames(before, after, areas, device=device, contiguous_output=spill is not None)


def _align_frames(before: torch.Tensor, after: torch.Tensor, areas: list, *, device,
                  contiguous_output=False, out=None) -> tuple[torch.Tensor, float]:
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
        b = before[c:c + step].to(device, torch.float32).mean(-1)[:, None]
        x = after[c:c + step].to(device, torch.float32)
        a = x.mean(-1)[:, None]
        total = torch.zeros_like(a) if len(areas) > 1 else None
        if total is not None:
            mix = torch.zeros_like(x)
        for area in areas:
            wt = _gaussian(F.max_pool2d(area[c:c + step].to(device, torch.float32)[:, None], 9, 1, 4), max(h, w) * 0.02)
            p, centre = offsets(b, a, wt)
            r0 = (wt * (a - b) ** 2).sum((1, 2, 3))
            r1 = (wt * (_warped(a, p, centre) - b) ** 2).sum((1, 2, 3))
            # how far the region's edge moves: the shift, and the size change at the region's reach from its centre
            reach = (wt[:, 0] > 0.5).flatten(1).float().sum(1).sqrt() / 2
            edge = p[:, :2].abs().amax(1) + p[:, 2].abs() * reach
            use = (p[:, :2].abs().amax(1) <= most) & (p[:, 2].abs() <= ALIGN_SCALE) & (r1 < r0)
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
    rest = ~(area.subsample(4) if isinstance(area, PackedMask) else area[:, ::4, ::4])
    delta = before[:, ::4, ::4].to(dtype=torch.float32, copy=True)
    delta.sub_(after[:, ::4, ::4].float()).mul_(rest[..., None])
    moved = delta.sum((0, 1, 2), dtype=torch.float64)
    return (moved / max(int(rest.sum()), 1)).float()


@gpu_first
def _blend(old: torch.Tensor, new: torch.Tensor, weight: torch.Tensor, shift: torch.Tensor, box, cover, *,
           support: torch.Tensor | None = None,
           device) -> torch.Tensor:
    """The pasted patch of frames whose crop lies in one place: old [n, h, w, c] under the pixels `cover` (ax, ay, bx,
    by), with the canvas new [n, H, W, c] read at each pixel's own centre inside the fractional box, by weight
    [n, gh, gw] (0..255) on the box's grid. The box's fraction of a pixel is kept, not rounded away; outside the box
    the weight is 0."""
    ax, ay, bx, by = cover
    hw = (by - ay, bx - ax)
    inverse = _grid((ax, ay, bx - ax, by - ay), hw, (box[0], box[1], box[0] + box[2], box[1] + box[3]), device)
    inverse = inverse.expand(len(old), -1, -1, -1)
    w = F.grid_sample(weight[:, None].to(device, torch.float32) / 255, inverse, mode="bilinear", padding_mode="zeros",
                      align_corners=False).movedim(1, -1)
    if support is not None:
        w *= support.to(device)[..., None]
    n = _shrunk(new.to(device, torch.float32).movedim(-1, 1), hw)
    n = F.grid_sample(n, inverse, mode="bicubic", padding_mode="border", align_corners=False).movedim(1, -1)
    original = old.to(device)
    blended = original.float() * (1 - w)
    blended.add_(n.add_(shift.to(device)).mul_(w)).clamp_(0, 1)
    return torch.where(w == 0, original, blended.to(original.dtype))


def paste_gain(crop: Crop, gain: float) -> float:
    # Almost all of an H3 transition is drawn at graded denoise. Guard only the low-strength
    # end against the VAE reconstruction error that remains even for a completely locked latent.
    return min(1.0, 4 * gain) if crop.native_transition else gain


def group_blend_weights(crop: Crop, members: list[BlendWeights]) -> BlendWeights:
    """Scale the shared feather after temporal mask filtering, using each face's own support at the output frame."""
    out = BlendWeights(crop.weights.shape)
    starts = [r.first for r in crop.group]
    for i, frame in enumerate(crop.frames):
        gains = []
        for r, start in zip(crop.group, starts):
            offset = frame - start
            gain = 1.0
            if r.blend:
                gain = r.blend[offset] if 0 <= offset < len(r.blend) else 0.0
            gains.append(paste_gain(crop, gain))
        if min(gains) == 1:
            out.frames.append(crop.weights.frames[i])
            continue
        span = slice(i, i + 1)
        union = crop.weights[span].float()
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
    """Feather drawn (the crop's frames from its first-th on, on its canvas) into images, in place, with shift added
    to its colours."""
    frames = crop.frames[first:first + len(drawn)]
    # A small frame late in a zoom may still read weights on the largest crop's grid.
    hw = max((drawn.shape[1:3], crop.weights.shape[1:]), key=math.prod)
    if isinstance(crop.source_mask, SAMObjectMask):
        hw = max((hw, crop.source_mask.shape[1:]), key=math.prod)
    for i, j in crop_stretches(frames, crop.pos, hw, images.shape[1:3]):
        box = crop.pos[frames[i]]
        ax, ay, bx, by = cover = _cover(box, images.shape[1], images.shape[2])
        span = slice(frames[i], frames[i] + j - i)
        old = images[span, ay:by, ax:bx]
        weights = (crop.paste_weights or crop.weights)[first + i:first + j]
        if len(crop.group) == 1 and crop.group[0].blend:
            gain = weights.new_tensor([paste_gain(crop, v) for v in crop.group[0].blend[first + i:first + j]],
                                      dtype=torch.float32)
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
        old[:] = _blend(old, drawn[i:j], weights, shift, box, cover, support=support).to(old)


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
    cond: list
    seed: int
    temporal: tuple = ()  # per-region (packed spatial support or None for the whole mask, frame gains)
    isolate: bool = False  # a reference subject entering or leaving its own track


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


def _native_half_input(vae):
    """The stock H3 FP16 encoder's CPU input transform is exactly x * 2 - 1.

    Crops already contain binary16 values. Doubling is exact on [0, 1], so the half subtraction is
    the same single rounding as float subtraction followed by the VAE's cast to half.
    Other VAEs and custom input transforms keep their float32 input.
    """
    if getattr(vae, "vae_dtype", None) != torch.float16:
        return False
    try:
        from comfy.sd import VAE
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    except ImportError:
        return False
    if type(vae) is not VAE or type(vae.first_stage_model) is not MiniMaxH3VideoVAE:
        return False
    if (getattr(vae.encode, "__func__", None) is not VAE.encode or
            getattr(vae.vae_encode_crop_pixels, "__func__", None) is not VAE.vae_encode_crop_pixels):
        return False
    if "_encode_tiled_owned" in vars(vae) or "encode_tiled_3d" in vars(vae):
        return False
    affine = (lambda x: x * 2.0 - 1.0).__code__
    transform = getattr(vae.process_input, "__code__", None)
    return transform is not None and transform.co_code == affine.co_code and transform.co_consts == affine.co_consts


def _normalized_half_encoder(vae):
    """Only the encoder facade changes. Its model and patcher stay shared with the original VAE."""
    encoder = copy.copy(vae)
    # Both the normal path and its OOM/tiled retry read the same already-normalized reel.
    # A shared workflow VAE must still normalize its own ordinary [0, 1] input.
    encoder.process_input = lambda pixels: pixels
    return encoder


def reels(clips: list[Clip], clip_length) -> list[list[int]]:
    """Which clips are sampled together, one after another in one video: those of one canvas and prompt, until the
    video is REEL_TOKENS long."""
    if not clip_length:
        return [[i] for i in range(len(clips))]
    out, open_ = [], {}
    for i, clip in enumerate(clips):
        if clip.isolate:
            # Subject anchors must stay with their own track even when two runs share the
            # same reference conditioning. Ordinary repairs can still share the existing reel.
            out.append([i])
            continue
        h, w = clip.pixels.shape[1:3]
        cost = math.ceil((len(clip.pixels) + 1) / clip_length) * clip_length * (h // 32) * (w // 32) // 4
        key = (id(clip.cond), h, w)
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


def _crop_decoder(vae):
    """Stock H3 writes finalized RGB into the supplied buffer. Store those writes in the crop's final dtype."""
    try:
        from comfy.sd import VAE
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    except ImportError:
        return vae
    if type(vae) is not VAE or type(vae.first_stage_model) is not MiniMaxH3VideoVAE:
        return vae
    identity = (lambda x: x).__code__
    transform = getattr(vae.process_output, "__code__", None)
    if (not vae.handles_tiling or not getattr(vae.first_stage_model, "comfy_has_chunked_io", False)
            or vae.output_device.type != "cpu" or vae.vae_output_dtype() != torch.float32
            or getattr(vae.decode, "__func__", None) is not VAE.decode or "_decode_tiled_owned" in vars(vae)
            or transform is None or transform.co_code != identity.co_code or transform.co_consts != identity.co_consts):
        return vae
    decoder = copy.copy(vae)
    decoder.vae_output_dtype = lambda: torch.float16
    return decoder


def _decoded_crops(vae, sampled, lengths, clip_length, tokens, encode_time, sample_time):
    """Decode in reel order and release frames to the caller in crop order. A reel can hold non-neighbours."""
    vae = _crop_decoder(vae)
    pending, wanted, decoded = {}, 0, 0
    decode_time, reels_count = 0.0, len(sampled)
    while sampled:
        members, spans, out = sampled.popleft()
        at = 0
        for i, span in zip(members, spans):
            # Decode each member separately: the decoder reads past the end into the next clip.
            start = time.perf_counter()
            stop = out.shape[2] if len(members) == 1 else at + span // clip_length * tokens
            images = vae.decode(out[:, :, at:stop])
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
    """The redrawn frames of each clip, each only inside its area: the rest of a crop stays as it is and gives the
    model something to match, which steadies the face. Without a guide, so blur is not carried over. H3 samples one
    video at a time and every call has a fixed cost far above that of a small crop, so crops of one canvas are put one
    after another into one video, cut to cut, and sampled together. Every video is encoded before the first is
    sampled, and all are sampled before the first is decoded: the VAE and the model take each other's place in memory,
    and that costs seconds every time they swap. progress(crops) is called after every step with the number of crops
    in the video."""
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
        encoder = prepared_encoder if normalize else vae
        video = encoder.encode(pixels).cpu()
        del pixels
        # The H3 temporal maximum reads the last available frame past the end. A held tail of
        # identical masks has exactly that maximum, so a single crop can use its original mask.
        if len(members) == 1 and tokens and getattr(coder, "vae_ratio_t", None):
            area = clips[members[0]].area
        else:
            areas = [clips[i].area for i in members]
            if all(isinstance(a, PackedMask) for a in areas):
                area = PackedMask(_reel_frames([a.data for a in areas], spans, count, torch.uint8), areas[0].width)
            else:
                area = _reel_frames([a[:] if isinstance(a, PackedMask) else a for a in areas],
                                    spans, count, areas[0].dtype)
        audio = video.new_zeros((1, 32, 2, audio_t))
        inside = latent_area(area, tuple(video.shape[-3:]), vae).to(video)
        if any(clips[i].temporal for i in members):
            apply_temporal_mask(inside, clips, members, spans, vae)
        inside = inside[None, None]
        staged.append((members, spans, video, audio, inside))
        del area
    t1 = time.perf_counter()
    sampled = deque()
    while staged:
        members, spans, video, audio, inside = staged.popleft()
        latent = NestedTensor((video, audio))
        locked = NestedTensor((inside.expand_as(video), torch.zeros_like(audio)))  # the audio stays silent
        guider = Guider_Basic(model)
        guider.set_conds(clips[members[0]].cond)
        seed = clips[members[0]].seed
        noise = Noise_RandomNoise(seed).generate_noise({"samples": latent})
        step = (lambda *_, k=len(members): progress(k)) if progress else None
        out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=locked, callback=step, seed=seed)
        sampled.append((members, spans, out.unbind()[0].cpu()))
        del video, audio, inside, latent, locked, noise, guider, out
    t2 = time.perf_counter()
    drawn = _decoded_crops(vae, sampled, [len(clip.pixels) for clip in clips], clip_length, tokens, t1 - t0, t2 - t1)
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


def cut(images: torch.Tensor, crop: Crop, start: int, count: int, paste: str, grow: float, feather: float,
        keep: torch.Tensor | PackedMask | None, *, pack_area=False) -> Job:
    """count of a crop's frames from its start-th on, out of the video and enlarged, with what of them is redrawn."""
    if crop.weights is None:
        def weights(group):
            return paste_mask(group, crop.frames, crop.pos, *images.shape[1:3], paste, grow, feather, keep,
                              compress=True)
        crop.weights = weights(crop.group)
        if len(crop.group) > 1:  # each region is moved back on its own
            if any(r.blend for r in crop.group):
                members = [weights([r]) for r in crop.group]
                crop.paste_weights = group_blend_weights(crop, members)
                crop.parts = [on_canvas(member, crop.shape, packed=True) for member in members]
            else:
                crop.parts = [on_canvas(weights([r]), crop.shape, packed=True) for r in crop.group]
    span = slice(start, start + count)
    log.info("H3 Region Redraw: %s", crop.text)
    return Job(crop, start, windows(images, crop.frames[span], crop.pos, crop.shape),
               on_canvas(crop.weights, crop.shape, span=span, packed=pack_area), [p.view(span) for p in crop.parts])


def boundary_clip(job: Job, images, shots, transition, condition, seed):
    """Give H3 actual neighbouring source frames as locked context. Only job frames are returned to paste."""
    crop = job.crop
    first, count = crop.frames[job.start], len(job.pixels)
    last = first + count - 1
    basic = Clip(job.pixels, job.area, condition, seed)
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
    temporal = []
    for i, gains in enumerate(strengths):
        part = job.parts[i] if job.parts else None
        if part is not None and (before or after):
            part = part.pad_frames(before, after)
        temporal.append((part, [0.0] * before + gains + [0.0] * after))
    return Clip(pixels, area, condition, seed, tuple(temporal), bool(crop.subject)), before


def redraw_spans(crop: Crop, temporal_blend: int = 0) -> list[tuple[int, int, int]]:
    """(start, length, held tail) for each redraw. Two neighbouring windows share the exact source frames at a join."""
    length = len(crop.frames)
    overlap = min(max(temporal_blend, 0), MAX_FRAMES // 3)
    if not overlap or length <= MAX_FRAMES:
        step = math.ceil(length / math.ceil(length / MAX_FRAMES))
        return [(s, min(step, length - s), 0) for s in range(0, length, step)]
    stride_total = length - overlap
    count = math.ceil(stride_total / (MAX_FRAMES - overlap))
    bounds = [i * stride_total // count for i in range(count + 1)]
    return [(start, stop - start + overlap, overlap if i + 1 < count else 0)
            for i, (start, stop) in enumerate(zip(bounds, bounds[1:]))]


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
    if not crop.subject:  # what is repaired should stay where it was; a subject may be drawn anew
        with clock("aligned"):
            areas = job.parts or [job.area]
            new, moved = align(job.pixels, new, areas, spill=spill) if spill is not None else align(job.pixels, new, areas)
        log.info("H3 Region Redraw: %s, frames %d-%d moved back by up to %.1f px", crop.who, crop.frames[job.start],
                 crop.frames[job.start + len(new) - 1], moved)
    with clock("pasted"):
        shift = drift(job.pixels, new, job.area)
        if previous is not None:
            left, left_shift = previous
            overlap = len(left)
            if crop.subject and spill is not None:
                # The raw multi-window preview owns these decoded frames until assembly.
                # A subject bypasses align(), which otherwise creates an independent output.
                new = new.clone()
            # Each window has its own VAE colour correction. Express both in this window's colour space.
            left = left.float().add_(left_shift - shift)
            t = torch.arange(1, overlap + 1, device=new.device, dtype=torch.float32) / (overlap + 1)
            t = (t.square() * (3 - 2 * t)).view(-1, 1, 1, 1)
            new[:overlap].copy_(left.lerp_(new[:overlap].float(), t))
        commit = len(new) - hold
        paste_crop(images, crop, new[:commit], job.start, shift)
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


def refine(images: torch.Tensor, crops: list[Crop], redraw, paste: str = "mask", grow: float = GROW,
           feather: float = FEATHER, keep: torch.Tensor | PackedMask | None = None, compare: bool = False,
           *, copy_output: bool = False, temporal_blend: int = 0, original_clips: dict | None = None,
           refined_clips: dict | None = None, pack_areas=False, after_decode=None) -> tuple[torch.Tensor, list]:
    """Cut every crop out of images, redraw them a few at a time with redraw([Job]) -> [frames], and feather them
    back, in place. keep is what stays as it is around a repair; a subject is pasted over it. With compare, returns
    per crop before beside after at the canvas size along with the output frames."""
    jobs = [(crop, s, count, hold) for crop in crops for s, count, hold in redraw_spans(crop, temporal_blend)]
    output, tail = images, None
    from .region_spill import RegionSpill
    spill = RegionSpill.for_images(images) if copy_output and jobs else None
    compares, clock = {c.number: [] for c in crops} if compare else {}, Stopwatch()
    deferred = deque()

    def paste_window(job, new, hold):
        nonlocal output, tail
        if copy_output and output is images:
            mapped = spill.copy(images, canvas=True) if spill is not None else None
            output = output_frames(images) if mapped is None else mapped
        preview, tail = put_back(output, job, new, clock, tail, hold, compare, spill=spill)
        if compare:
            compares[job.crop.number].append(preview)
        if job.start + len(new) == len(job.crop.frames):
            job.crop.weights = None
            job.crop.paste_weights = None
            job.crop.parts.clear()

    for c in range(0, len(jobs), CHUNK):
        batch = jobs[c:c + CHUNK]
        # A large reel can keep its masks packed through both VAE padding and latent pooling.
        packed = pack_areas and sum(n * math.prod(crop.shape) for crop, _, n, _ in batch) >= 64 * 1024 ** 2
        with clock("cut"):
            ready = []
            for crop, s, n, _ in batch:
                job = cut(images, crop, s, n, paste, grow, feather, None if crop.subject else keep, pack_area=packed)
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
            if spill is None:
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
        if original_clips is None and c + len(batch) < len(jobs):
            while deferred:
                paste_window(*deferred.popleft())
    if deferred and after_decode is not None:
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
    log.info("H3 Region Redraw: crops cut %.0f s, redrawn %.0f s, aligned %.0f s, pasted %.0f s",
             *(clock.get(k, 0.0) for k in ("cut", "redrawn", "aligned", "pasted")))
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
    """The last steps of sigmas, as Split Sigmas Denoise's low_sigmas: denoise 0.5 of 0.7, 0.49, 0 keeps 0.49, 0."""
    steps = round(max(len(sigmas) - 1, 0) * denoise)
    return sigmas[-(steps + 1):]


def reference_cond(clip, vae, prompt: str, image: torch.Tensor, shape: tuple[int, int]):
    """H3's own reference conditioning for one subject, at the canvas it will be drawn on."""
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
    return MiniMaxH3ReferenceToVideo.execute(clip, prompt, shape[1], shape[0], 5, "match", vae,
                                             ref_images={"ref_image_1": image}).result[0]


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


def select_regions(subjects, masks, height, width, shots, max_size, paste="mask", *, temporal_blend=TEMPORAL_BLEND,
                   sam_masks: dict[int, SAMObjectMask] | None = None):
    """Keep label grids only for regions that will be redrawn."""
    runs, keep = [], None
    label_mode = "cropped" if paste == "mask" else "none"
    for i, m in sorted(subjects.items()):
        labels, regions = split_regions(m, height, width, subject=True, label_mode=label_mode)
        for r in link_regions(regions, shots):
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
        labels, regions = split_regions(mask, height, width, exclude=keep, label_mode=label_mode)
        for r in link_regions(regions, shots):
            number += 1
            r.number, r.labels, r.sam_id = number, labels, sam_id
            runs.append(r)
    chosen = [piece for run in runs for piece in size_filtered_runs(run, max_size, temporal_blend)]
    return chosen, keep if any(not r.subject for r in chosen) else None, report(runs, max_size)


def separate_sam_masks(group_size, track_data, indices, frames):
    if group_size == 0 and track_data is not None:
        selected = sam_object_masks(track_data, indices, frames)
        if len(selected) > 1:
            return selected
    return None


class H3RegionRedraw(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Arbor_H3RegionRedraw", "Region Redraw for MiniMax H3", CAT_SAMPLING,
            "Repair masked details in a finished video, including faces, hands and objects. A subject can also be replaced "
            "using a reference picture. Each region is cropped, enlarged, "
            "redrawn and feathered back; other frames and pixels are untouched.",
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
                 input=IO.Image.Input("subject_reference", tooltip="The picture for the subject mask of the same number. "
                                                                   "The prompt calls it <Picture 1>"),
                 names=[f"subject_reference_{i}" for i in range(1, 10)], min=0)),
             IO.Sampler.Input("sampler", tooltip="Connect KSamplerSelect set to lcm for the tested repair settings."),
             IO.Sigmas.Input("sigmas", tooltip="Connect the full Pika six-step schedule to use its last three steps "
                                               "at the default denoise of 0.5."),
             IO.String.Input("prompt", multiline=True, default=DEFAULT_PROMPT,
                             tooltip="Describe the masked detail in H3's prompt format. The default follows the source appearance and motion. "
                                     "A subject's picture is <Picture 1>"),
             IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                          control_after_generate=IO.ControlAfterGenerate.fixed),
             IO.Float.Input("denoise", default=0.5, min=0.0, max=1.0, step=0.01,
                            tooltip="Fraction of the connected schedule to run, counting from the end. "
                                    "0.5 takes three of six steps, 1 takes all steps, and 0 skips the redraw."),
             IO.Int.Input("refine_size", default=REFINE_SIZE, min=384, max=1536, step=32,
                          tooltip="Short edge of the redraw canvas in pixels. Larger values give the region more "
                                  "detail to work with and increase VAE and sampling cost."),
             IO.Float.Input("context", default=CONTEXT, min=1.2, max=6.0, step=0.1,
                            tooltip="Crop size as a multiple of the region. Lower: it fills the crop and is enlarged "
                                    "more. Higher: the model sees more of what surrounds it"),
             IO.Int.Input("max_size", default=480, min=16, max=1024, step=8,
                          tooltip="Maximum tracked long edge in source pixels for both region and subject masks, "
                                  "including subjects with reference images. A short transition can extend past this limit."),
             IO.Int.Input("group_size", default=GROUP_SIZE, min=0, max=2048, step=32,
                          tooltip="Maximum shared crop size in source pixels. Set to 0 for a crop per region. "
                                  "A direct SAM3 Track to Mask connection then keeps selected object IDs apart."),
             IO.Combo.Input("paste", options=["mask", "bbox"], default="mask",
                            tooltip="Mask follows each frame's selection. At zero growth, only selected source pixels "
                                    "are pasted. Bbox uses a steady rectangle around the region."),
             IO.Float.Input("grow", default=GROW, min=0.0, max=1.0, step=0.01,
                            tooltip="How far the redrawn area reaches past the mask, as a share of the region's size"),
             IO.Float.Input("feather", default=FEATHER, min=0.0, max=0.5, step=0.01,
                            tooltip="Softness of the pasted edge, as a share of the region's size"),
             IO.Int.Input("temporal_blend", optional=True, default=TEMPORAL_BLEND, min=0, max=32, step=1,
                          tooltip="Extra tracked frames on the oversized side of a max_size crossing. H3 eases the "
                                  "repair over these existing frames for region and subject masks. 0 cuts at the size limit.")],
            [IO.Image.Output(display_name="images"),
             IO.Image.Output(display_name="original_clips", is_output_list=True,
                             tooltip="Source crop for each repaired region, at the sampling size, in report order."),
             IO.Image.Output(display_name="refined_clips", is_output_list=True,
                             tooltip="Matching crops as decoded by H3, before alignment, color correction and feathering."),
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
    def execute(cls, model, vae, clip, images, sampler, sigmas, denoise, prompt, seed, refine_size, context, max_size,
                group_size, paste, grow, feather, compare=None, masks=None, subject_masks=None,
                subject_references=None, temporal_blend=TEMPORAL_BLEND, *, _sam3_track=None, _sam3_indices="",
                **legacy_inputs) -> IO.NodeOutput:
        # ComfyUI forwards linked inputs from older API prompts even after removal from the schema.
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.utils import ProgressBar
        from comfy_execution.graph_utils import ExecutionBlocker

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
        start = time.perf_counter()
        shots = shot_starts(images)
        chosen, keep, text = select_regions(subjects, masks, height, width, shots, max_size, paste,
                                            temporal_blend=temporal_blend, sam_masks=sam_masks)
        for i in sorted(set(refs) - set(subjects)):
            text += f"\nsubject reference {i} has no subject mask, so it was not used"
        log.info("H3 Region Redraw: shots start at %s\n%s", shots, text)
        sigmas = None if sigmas is None else denoised(sigmas, denoise)
        if sigmas is not None and len(sigmas) < 2:
            text += "\ndenoise 0 leaves everything as it was"
        if not chosen or sigmas is None or len(sigmas) < 2:
            return IO.NodeOutput(images, no_originals, no_clips, text)

        planned = time.perf_counter()
        crops = plan_crops(group_runs(chosen, group_size, refine_size, context, smallest(height, width)), height,
                           width, refine_size, context)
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
        positive = None
        if any(c.subject not in refs for c in crops):
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        conds = {}  # encoded up front: the text encoder would otherwise push the model out between crops
        for c in crops:
            if c.subject in refs and (c.subject, c.shape) not in conds:
                conds[c.subject, c.shape] = reference_cond(clip, vae, prompt, refs[c.subject], c.shape)
        if len(crops) > 1:
            release_finished_text_encoder(clip, model)
        encoded = time.perf_counter()
        windows_to_sample = sum(len(redraw_spans(c)) for c in crops)
        bar = ProgressBar(windows_to_sample * (len(sigmas) - 1))
        remaining_windows = windows_to_sample

        def redraw(jobs):
            nonlocal remaining_windows
            throw_exception_if_processing_interrupted()
            # cut() has cached weights for these crops' entire runs, including any later time slices.
            clips, spans = [], []
            for job in jobs:
                for run in job.crop.group:
                    run.labels = None
                condition = conds.get((job.crop.subject, job.crop.shape), positive)
                item, before = boundary_clip(job, images, shots, temporal_blend, condition, seed + job.crop.number)
                clips.append(item)
                spans.append(slice(before, before + len(job.pixels)))
            drawn = redraw_batch(model, vae, clips, sampler, sigmas, bar.update, stream=True)
            remaining_windows -= len(jobs)
            if remaining_windows == 0:
                release_finished_sampler_ram(model, images.nbytes, output_pending=len(jobs) == windows_to_sample)
            return (frames[span] for frames, span in zip(drawn, spans))

        # Comfy caches the entire output tuple. Capture decoded pixels before paste even if the first run
        # only requests the finished video, so connecting a clip later reads exactly that generation.
        originals = {} if compare is None else None
        refined = {}
        out, compares = refine(images, crops, redraw, paste, grow, feather, keep, bool(compare), copy_output=True,
                               original_clips=originals, refined_clips=refined, pack_areas=True,
                               after_decode=lambda: release_before_paste(model, vae, images.nbytes))
        log.info("H3 Region Redraw: plan %.0f s, prompt %.0f s, %d crops %.0f s", planned - start, encoded - planned,
                 len(crops), time.perf_counter() - encoded)
        # Sampling and seed offsets use processing order. Present the results in source-frame order.
        chronological = sorted(crops, key=lambda c: c.frames[0])
        source_clips = compares or originals
        source_clips = [source_clips[c.number] for c in chronological] if source_clips else no_originals
        generated_clips = [refined[c.number] for c in chronological] if refined else no_clips
        reports = [paste_report(c, clip_number=i) for i, c in enumerate(chronological, 1)]
        return IO.NodeOutput(out, source_clips, generated_clips, "\n".join([text, "", *reports]))


NODES = [H3RegionRedraw]

# ComfyUI evicts whole nodes under RAM pressure. Keep the reusable crop outputs in their
# own cache entry so reading a crop does not require the much larger composited video.
REGION_CLIPS = IO.Custom("ARBOR_H3_REGION_CLIPS")


class H3RegionRun(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return replace(H3RegionRedraw.define_schema(), node_id="Arbor_H3RegionRun", display_name="H3 Region Redraw (execution)",
                       is_dev_only=True, search_aliases=[], outputs=[IO.Image.Output(), REGION_CLIPS.Output()])

    @classmethod
    def check_lazy_status(cls, **inputs):
        return H3RegionRedraw.check_lazy_status(**inputs)

    @classmethod
    def execute(cls, **inputs):
        images, originals, refined, report = H3RegionRedraw.execute(**inputs).result
        # Expanded API workflows link directly to the private clip node's original socket order.
        return IO.NodeOutput(images, (originals, report, refined))


class H3RegionClips(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Arbor_H3RegionClips", "H3 Region Clip Outputs", CAT_SAMPLING,
                      "The local crops and report from one redraw.", [REGION_CLIPS.Input("bundle")],
                      [IO.Boolean.Output(display_name="ready"), IO.Image.Output(is_output_list=True),
                       IO.String.Output(), IO.Image.Output(is_output_list=True)], input_list=False, is_dev_only=True)

    @classmethod
    def execute(cls, bundle):
        return IO.NodeOutput(True, *bundle)


class H3RegionVideo(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Arbor_H3RegionVideo", "H3 Region Video Output", CAT_SAMPLING,
                      "Release the finished video after its matching crop outputs have been cached.",
                      [IO.Image.Input("images"), IO.Boolean.Input("ready", force_input=True)], [IO.Image.Output()],
                      input_list=False, is_dev_only=True)

    @classmethod
    def execute(cls, images, ready):
        return IO.NodeOutput(images)


EXECUTION_NODES = [H3RegionRun, H3RegionClips, H3RegionVideo]
