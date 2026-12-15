"""Sampling helpers for MiniMax H3: re-sample an existing video close to the original, with less memory.

- **H3 Add Guide Frames** anchors chosen frames of the original video at the same frames of the target, one
  single-frame guide each (core "Add Guide for MiniMax H3" once per frame, in one node). A single-frame guide
  costs one latent frame of attention; a whole-clip guide doubles the sequence.
- **H3 Tiled Refine** samples the video in overlapping spatial tiles that each keep the whole timeline, blended
  at every step, so a step only holds one tile's tokens.
"""

import copy
import logging
import math
import uuid
from functools import lru_cache
from time import perf_counter

import torch
import torch.nn.functional as F

from . import tree as T
from .common import IO, schema
from .media import h3_frame_start, is_video

CAT_SAMPLING = "Arbor/Sampling"
log = logging.getLogger("Arbor")

# H3's native canvas (768 x 1344 px) in latent pixels (1/16), +10% for the overlap: auto-sized tiles stay
# within it (2K portrait = 2x2, measured closer to the original than untiled)
NATIVE_LATENT_AREA = round((768 // 16) * (1344 // 16) * 1.1)


# ======================================================================= Add Guide Frames

def guide_indices(spec, n: int) -> list[int]:
    """Frames of an n-frame clip, Batch Pick syntax, in order and without repeats; out of range is an error."""
    try:
        idx = T.parse_indices(spec, n)
    except ValueError as e:
        raise ValueError(f"H3 Add Guide Frames: {e}") from None
    out = []
    for i in idx:
        if not -n <= i < n:
            raise IndexError(f"H3 Add Guide Frames: frame {i} is outside the {n}-frame video")
        if i % n not in out:
            out.append(i % n)
    return out


class H3AddGuideFrames(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Arbor_H3AddGuideFrames", "Add Guide Frames for MiniMax H3", CAT_SAMPLING,
            "Anchor the listed frames of a video, each as its own single-frame guide, at the same frames of the "
            "H3 target — one core 'Add Guide for MiniMax H3' per frame, in one node. Each guide costs one latent "
            "frame of attention (9 on a 124-frame video: +24%); a whole-clip guide costs +100%.",
            [IO.Conditioning.Input("positive"),
             IO.Vae.Input("vae", tooltip="The H3 video VAE"),
             IO.Latent.Input("latent", tooltip="The H3 AV latent being sampled"),
             IO.MultiType.Input(IO.Image.Input("images", tooltip="The original video's frames, or the video"),
                                types=[IO.Video]),
             IO.String.Input("frames", default="0, 17::17, -1",
                             tooltip="Frames to anchor, e.g. 0, 17::17, -1 (every 17th and the last)")],
            [IO.Conditioning.Output(display_name="positive"), IO.Int.Output(display_name="count")],
            ["h3 guide", "keyframes", "guide frames", "anchor frames", "add guide", "refine", "video to video"],
            input_list=False)

    @classmethod
    def execute(cls, positive, vae, latent, images, frames) -> IO.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide

        if is_video(images):
            images = images.get_components().images
        picked = guide_indices(frames, int(images.shape[0]))
        if not picked:
            raise ValueError("H3 Add Guide Frames: no frames picked")
        for i in picked:
            positive = MiniMaxH3AddGuide.execute(positive, latent, i, vae=vae, image=images[i:i + 1]).result[0]
        return IO.NodeOutput(positive, len(picked))


# ======================================================================= Tiled Refine

def _spans(size: int, n: int, overlap: int) -> list[tuple[int, int]]:
    """n spans of even length covering 0..size (latent units), neighbours sharing ~overlap."""
    if n <= 1 or size <= 2:
        return [(0, size)]
    # Plan in whole DiT patches, including H3's padded last patch. Rounding
    # the last start down on an odd grid used to leave a strip with no weight.
    patches = (size + 1) // 2
    length = min(patches, math.ceil((size + (n - 1) * overlap) / (2 * n)))
    starts = [2 * round(i * (patches - length) / (n - 1)) for i in range(n)]
    return [(s, min(size, s + 2 * length)) for s in dict.fromkeys(starts)]


def auto_grid(h: int, w: int, overlap: int, *, fits=None) -> tuple[int, int]:
    """(tiles down, tiles across): the fewest tiles that keep every tile within H3's native canvas."""
    best = None
    for ty in range(1, 7):
        for tx in range(1, 7):
            th = max(b - a for a, b in _spans(h, ty, overlap))
            tw = max(b - a for a, b in _spans(w, tx, overlap))
            within_area = th * tw <= NATIVE_LATENT_AREA or (fits is not None and fits(th, tw))
            too_big = max(th, tw) > 2 * min(th, tw) or not within_area
            if too_big and (ty, tx) != (6, 6):
                continue
            key = (ty * tx, abs(math.log(th / tw)))  # fewest tiles, then the least stretched (H3 trains near 1:1.75)
            if best is None or key < best[0]:
                best = (key, (ty, tx))
    return best[1]


def _sparse_grid(payload, full, audio_t, overlap):
    """Budget full still images or one synchronized video against the current AV window."""
    t, h, w = full
    layout = payload.get("layout")
    signature = getattr(layout, "signature", ())
    refs = payload.get("refs") or ()
    if (not refs or payload.get("keyframes") or h % 2 or w % 2
            or len(signature) != 5 or signature[2:4] != (h, w)):
        return None
    # H3 can retain the original layout across time windows for image-only prompts.
    # Replace the target streams, keeping all prompt and static reference rows.
    fixed = layout.seq_len - signature[1] * h * w // 4 + 2 * (audio_t - signature[4])
    rh = rw = 0
    if len(refs) == 1 and signature[1] == t and framed_like(refs[0], t, h, w):
        rh, rw = refs[0]["latent"].shape[-2:]
        fixed -= t * rh * rw // 4
    elif not all(r.get("kind") == "image" for r in refs):
        return None
    if fixed < 0:
        return None
    return _sparse_candidate(t, h, w, overlap, fixed, rh, rw)


@lru_cache(maxsize=64)
def _sparse_candidate(t, h, w, overlap, fixed, rh, rw):
    """Cache only dimensions and token counts, never the input tensors."""
    normal = auto_grid(h, w, overlap)
    if normal == (1, 1):
        return None

    def fits(th, tw):
        rows = fixed + t * th * tw // 4
        if rh:
            # A non-integral reference video boundary can add one patch on each axis.
            ref_y = min(rh // 2, math.ceil(th * rh / (2 * h)) + 1)
            ref_x = min(rw // 2, math.ceil(tw * rw / (2 * w)) + 1)
            rows += t * ref_y * ref_x
        return rows <= 64 * 1024 and th * tw <= 96 * 168

    candidate = auto_grid(h, w, overlap, fits=fits)
    return candidate if math.prod(candidate) < math.prod(normal) else None


def plan_tiles(h: int, w: int, tiles_y: int, tiles_x: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """(y0, y1, x0, x1) latent boxes, row by row; 0 tiles on both axes = auto."""
    if tiles_y <= 0 or tiles_x <= 0:
        ay, ax = auto_grid(h, w, overlap)
        tiles_y, tiles_x = tiles_y if tiles_y > 0 else ay, tiles_x if tiles_x > 0 else ax
    return [(y0, y1, x0, x1) for y0, y1 in _spans(h, tiles_y, overlap) for x0, x1 in _spans(w, tiles_x, overlap)]


def _ramp(n, left, right):
    """Complementary raised cosines sampled at cell centres, including the last partial patch."""
    weight = torch.ones(n, dtype=torch.float32)
    for length, flip in ((left, False), (right, True)):
        if length > 0:
            ramp = torch.arange(length, dtype=torch.float32).add_(.5).mul_(math.pi / (2 * length)).sin_().square_()
            if flip:
                weight[-length:].mul_(ramp.flip(0))
            else:
                weight[:length].mul_(ramp)
    return weight


def tile_weights(box, h: int, w: int, feather: int, *, neighbours=None) -> torch.Tensor:
    y0, y1, x0, x1 = box

    def axis(lo, hi, size, spans):
        length = hi - lo
        if not feather:
            return torch.ones(length)
        if spans is None:
            return _ramp(length, min(length, feather) if lo else 0, min(length, feather) if hi < size else 0)
        left = max((b - lo for a, b in spans if a < lo), default=0)
        right = max((hi - a for a, b in spans if a > lo), default=0)
        return _ramp(length, left, right)

    ys, xs = neighbours or (None, None)
    return axis(y0, y1, h, ys)[:, None] * axis(x0, x1, w, xs)[None, :]


def _tile_plan(h, w, tiles_y, tiles_x, overlap, feather):
    boxes = plan_tiles(h, w, tiles_y, tiles_x, overlap)
    if len(boxes) == 1:
        return [(boxes[0], None)]
    neighbours = {b[:2] for b in boxes}, {b[2:] for b in boxes}
    total = torch.zeros(h, w, dtype=torch.float32)
    plan = []
    for box in boxes:
        y0, y1, x0, x1 = box
        weight = tile_weights(box, h, w, feather, neighbours=neighbours)
        total[y0:y1, x0:x1] += weight
        plan.append((box, weight))
    if not (total > 0).all():
        raise ValueError("H3 Tiled Refine: the tile grid does not cover the full latent.")
    for (y0, y1, x0, x1), weight in plan:
        weight.div_(total[y0:y1, x0:x1])
    return plan


SAME_FRAMING = 0.03  # a reference video this close to the video's shape, and as long, shows the same frame


def framed_like(ref: dict, latent_t: int, h: int, w: int) -> bool:
    """Whether a reference video shows the same frame as the video being refined: as long, and the same shape within
    3%. That is how the IC refiner and edits give their source, and such a reference is cropped to each tile like the
    video. A reference of another shape or length (a motion, camera or style reference) goes to every tile whole."""
    z = ref.get("latent")
    if ref.get("kind") not in ("video", "video_audio") or z is None or z.dim() != 5:
        return False
    return (ref.get("arbor_follows_window", True) and z.shape[2] == latent_t
            and abs((z.shape[4] / z.shape[3]) / (w / h) - 1) < SAME_FRAMING)


def ref_box(ref: dict, box, h: int, w: int) -> tuple[int, int, int, int]:
    """A tile's box (on the video's latent grid of h x w) on a same-framed reference's own grid, out to whole 2 x 2
    patches: (y0, y1, x0, x1)."""
    rh, rw = ref["latent"].shape[3], ref["latent"].shape[4]
    y0, y1, x0, x1 = box
    return (2 * math.floor(y0 * rh / h / 2), min(rh, 2 * math.ceil(y1 * rh / h / 2)),
            2 * math.floor(x0 * rw / w / 2), min(rw, 2 * math.ceil(x1 * rw / w / 2)))


def crop_ref(ref: dict, box, h: int, w: int) -> dict:
    """A same-framed reference video cut to one tile."""
    a, b, c, d = ref_box(ref, box, h, w)
    out = dict(ref)
    out["latent"] = ref["latent"][..., a:b, c:d]
    out["latent_h"], out["latent_w"] = b - a, d - c
    return out


def ref_place(ref: dict, box, h: int, w: int) -> tuple[float, float, float, float]:
    """Where a same-framed reference cut to a tile lies, as fractions of the tile: (y0, y1, x0, x1). Its grid is
    coarser than the video's and the cut goes out to whole patches of it, so it reaches a little past the tile:
    0 to 1.05 of a 2K tile, from a 768p draft."""
    rh, rw = ref["latent"].shape[3], ref["latent"].shape[4]
    a, b, c, d = ref_box(ref, box, h, w)
    y0, y1, x0, x1 = box
    return ((a * h / rh - y0) / (y1 - y0), (b * h / rh - y0) / (y1 - y0),
            (c * w / rw - x0) / (x1 - x0), (d * w / rw - x0) / (x1 - x0))


def crop_payload(payload: dict, box, guided: bool = True, full=None) -> dict:
    """The H3 payload of one tile: guides cropped to it, or left out when not guided; with full (latent t, h, w of the
    whole video), a reference video framed like the video is cropped to the tile too. The layout is left for the model
    to rebuild."""
    y0, y1, x0, x1 = box
    keyframes = []
    for kf in payload.get("keyframes") or []:
        kf = dict(kf)
        if kf.get("latent") is not None:
            if guided:
                # H3 pads the target to whole patches but patchifies the guides directly.
                z = kf["latent"][..., y0:y1 + y1 % 2, x0:x1 + x1 % 2]
                if z.shape[-2] % 2 or z.shape[-1] % 2:
                    z = F.pad(z, (0, z.shape[-1] % 2, 0, z.shape[-2] % 2, 0, 0), mode="circular")
                kf["latent"] = z
            else:
                del kf["latent"]
                if kf.get("audio_latent") is None:
                    continue
        keyframes.append(kf)
    out = {k: v for k, v in payload.items() if k != "layout"}
    if payload.get("keyframes") is not None:
        out["keyframes"] = keyframes
    refs = payload.get("refs") or []
    if full is not None and refs:
        t, h, w = full
        refs = [crop_ref(r, box, h, w) if framed_like(r, t, h, w) else r for r in refs]
        out["refs"] = refs
    # same order as MiniMaxH3._cond_latents: keyframes, then references (whole, but for one framed like the video:
    # the others have a canvas of their own)
    out["cond_video_latents"] = ([kf["latent"] for kf in keyframes if kf.get("latent") is not None]
                                 + [r["latent"] for r in refs if "latent" in r])
    return out


# ----------------------------------------------------------------------- what the text says of a reference video
# The text encoder reads a reference video too: two frames a second, as blocks of picture tokens in the prompt's own
# rows, one token per 32 px. They go to every tile whole, though a tile sees only its part of that video, and are a
# good part of a tile's rows (a 5 s draft: 6000 of 59000). A tile keeps the tokens over its own part.

QWEN_FPS = 2          # frames a second the text encoder is shown (MiniMaxH3ReferenceToVideo)
QWEN_PAIR = 2         # frames in one block of picture tokens
VISION_TAG = 0        # payload text_token_tags: a picture token, or the marker either side of a block


def ref_frames(latent_t: int) -> int:
    """Pixel frames of a reference video with this many latent frames (H3 clips are 17k + 5 frames)."""
    return 5 if latent_t <= 2 else (latent_t - 2) // 5 * 17 + 5


def text_keep(tags: torch.Tensor, refs: list, box, full) -> torch.Tensor | None:
    """Which rows of the text a tile keeps: all of them but the picture tokens of same-framed reference videos that
    lie outside the tile. None if nothing is left out, or if the blocks are not laid out as expected (then the text
    stays whole)."""
    t, h, w = full
    flat = (tags.reshape(-1) == VISION_TAG).long()
    edge = torch.diff(flat, prepend=flat.new_zeros(1), append=flat.new_zeros(1))
    runs = list(zip((edge == 1).nonzero().flatten().tolist(), (edge == -1).nonzero().flatten().tolist()))
    owners = []  # the reference each block belongs to, in the order the tokenizer writes them
    for i, r in enumerate(refs):
        if r.get("kind") == "image":
            owners.append(i)
        elif r.get("kind") in ("video", "video_audio"):
            shown = math.ceil(ref_frames(r.get("arbor_text_t", r["latent_t"])) / (24 // QWEN_FPS))
            owners += [i] * math.ceil(shown / QWEN_PAIR)
    if len(owners) != len(runs):
        return None
    keep = torch.ones(flat.numel(), dtype=torch.bool)
    for (start, stop), i in zip(runs, owners):
        r = refs[i]
        if not framed_like(r, t, h, w):
            continue
        gh, gw = r["latent"].shape[3] // 2, r["latent"].shape[4] // 2
        if stop - start != gh * gw + 2:  # the block, and a marker either side
            return None
        a, b, c, d = ref_box(r, box, h, w)
        grid = torch.zeros(gh, gw, dtype=torch.bool)
        grid[a // 2:b // 2, c // 2:d // 2] = True
        keep[start + 1:stop - 1] = grid.reshape(-1)
    return None if bool(keep.all()) else keep


# ----------------------------------------------------------------------- a tile's own packing
# H3 packs one sequence: text, guides, references, audio, video. Each row has its own (time, row, column) position, so
# rows can be left out, or given the position of where they really lie, and the model reads them as that. Two things
# use it: a guide mask leaves out the guide rows outside it (a guide is a second copy of the clip's tokens), and a
# reference cut to a tile is put where its patches are.
#
# Two pieces of H3 make this work: the packed layout (an object the model takes from the payload when its shape
# matches) and the guide rows, which a small filter on the model picks from the kept tokens. If H3 changes either,
# both turn off with a warning.

KEEP = "arbor_guide_keep"  # payload key: which guide rows the model keeps
LAYOUT_FIELDS = {"seq_len", "position_ids", "img_pos", "img_update", "audio_pos", "audio_update", "signature",
                 "segments"}
PICTURES = ("cond", "ref_img", "video")       # segments of picture rows; the model embeds them in this order
SOUND = ("cond_audio", "ref_audio", "audio")


def mask_grid(mask, h: int, w: int) -> torch.Tensor:
    """[frames, H, W] mask -> [frames, h, w] uint8 on the latent grid: 1 where any pixel of the cell is in it."""
    out = [(F.adaptive_max_pool2d(mask[i:i + 8].float()[:, None], (h, w))[:, 0] > 0.5).to(torch.uint8)
           for i in range(0, mask.shape[0], 8)]  # a few frames at a time: a 2K clip at once is gigabytes
    return torch.cat(out)


def _guide_tokens(grid, count, frame, margin):
    """Pool and dilate before slicing so a mask just over a tile edge has the same margin in both tiles."""
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN
    last = grid.shape[0] - 1
    frames, p = [], int(frame)
    for j in range(count):
        n = FRAME_PER_TOKEN[j % len(FRAME_PER_TOKEN)]
        lo = min(max(p, 0), last)
        frames.append(grid[lo:min(max(p + n, lo + 1), last + 1)].amax(0))
        p += n
    m = F.max_pool2d(torch.stack(frames).float()[:, None], 2, 2, ceil_mode=True)  # 2x2 latent cells per token
    if margin > 0:
        m = F.max_pool2d(m, 2 * margin + 1, 1, margin)
    return m[:, 0] > 0.5


def _token_slice(grid, box):
    y0, y1, x0, x1 = box
    return grid[:, y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2].reshape(-1)


def guide_keep(grid: torch.Tensor, latent, frame: int, box, margin: int = 1) -> torch.Tensor:
    return _token_slice(_guide_tokens(grid, latent.shape[2], frame, margin), box)


def rows_of(latent: torch.Tensor) -> int:
    """Rows a conditioning latent takes in the packed sequence."""
    return latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2)


def _axis(size: int, area: float, lo: float, hi: float, n: int) -> torch.Tensor:
    """Positions along one axis of n rows spread over lo..hi (fractions) of a canvas `size` latents long: H3 puts a
    canvas of any size on the same span about 16, and a row at where it starts. 0..1 in size / 2 rows is the
    canvas's own grid."""
    ratio = size / area
    return ((1 - ratio) / 2 + ratio * (lo + torch.arange(n, dtype=torch.float64) / n * (hi - lo))) * 32


def place(layout, latents: list, places: list, th: int, tw: int) -> None:
    """Give conditioning the positions of where it lies on a canvas of th x tw latents, in place: places has
    (y0, y1, x0, x1) as fractions of the canvas, or None, per conditioning latent. H3 lays a reference out as if it
    showed exactly the canvas; one cut to a tile shows a little more, and without this would sit up to 5% off the
    tile it is the source of."""
    conds = [s for s in layout.segments if s[2] in ("cond", "ref_img")]
    if len(conds) != len(places) or len(conds) != len(latents):
        raise ValueError("H3 conditioning rows do not match the conditioning")
    area = math.sqrt(th * tw)
    for (a, b, _), z, at in zip(conds, latents, places):
        if at is None:
            continue
        t, nh, nw = z.shape[2], z.shape[3] // 2, z.shape[4] // 2
        if b - a != t * nh * nw:
            raise ValueError("an H3 reference does not have the rows of its latent")
        grid = layout.position_ids[a:b].view(t, nh, nw, 3)
        grid[..., 1] = _axis(th, area, at[0], at[1], nh)[:, None]
        grid[..., 2] = _axis(tw, area, at[2], at[3], nw)


def repack(layout, keeps: list):
    """A copy of an H3 packed layout with rows of its picture conditioning left out: keeps has one entry per guide and
    reference picture or video, in the layout's order, the rows kept (one bool per row, None for all of them). Every
    row left keeps its position. Returns the layout and which conditioning still has rows, as indices into keeps."""
    import copy
    if set(vars(layout)) != LAYOUT_FIELDS:
        raise ValueError(f"unknown H3 layout fields {sorted(set(vars(layout)) ^ LAYOUT_FIELDS)}")
    conds = [i for i, s in enumerate(layout.segments) if s[2] in ("cond", "ref_img")]
    if len(conds) != len(keeps) or any(
            k is not None and layout.segments[i][1] - layout.segments[i][0] != k.numel() for i, k in zip(conds, keeps)):
        raise ValueError("H3 conditioning rows do not match the conditioning")
    which = {i: j for j, i in enumerate(conds)}
    rows, segments, left, off = [], [], [], 0
    for i, (a, b, kind) in enumerate(layout.segments):
        r = torch.arange(a, b)
        j = which.get(i)
        if j is not None:
            if keeps[j] is not None:
                r = r[keeps[j]]
            if len(r) == 0:
                continue  # a guide the mask leaves nothing of
            left.append(j)
        rows.append(r)
        segments.append((off, off + len(r), kind))
        off += len(r)
    new = copy.copy(layout)
    new.seq_len = off
    new.position_ids = layout.position_ids[torch.cat(rows)]
    new.segments = segments
    for pos, update, kinds in (("img_pos", "img_update", PICTURES), ("audio_pos", "audio_update", SOUND)):
        mine = [s for s in segments if s[2] in kinds]
        setattr(new, pos, torch.cat([torch.arange(a, b) for a, b, _ in mine]))
        setattr(new, update, torch.cat([torch.full((b - a,), kind == kinds[-1], dtype=torch.bool) for a, b, kind in mine]))
    return new, left


def install_row_filter(diffusion_model) -> bool:
    """Let the model drop guide rows a payload's KEEP leaves out. Once per model; False if H3 has no such step."""
    if getattr(diffusion_model, "_arbor_row_filter", False):
        return True
    original = getattr(diffusion_model, "_cond_video_rows", None)
    if original is None:
        return False

    def cond_video_rows(payload, device):
        rows = original(payload, device)
        keep = payload.get(KEEP)
        if keep is None or rows is None:
            return rows
        if keep.numel() != rows.shape[0]:
            raise RuntimeError(f"H3 Tiled Refine: guide mask covers {keep.numel()} rows, the guides have "
                               f"{rows.shape[0]}")
        return rows[keep.to(rows.device)]
    diffusion_model._cond_video_rows = cond_video_rows
    diffusion_model._arbor_row_filter = True
    return True


def _position_tile(layout, latents, places, box, full, text_rows, refs):
    """Keep the original H3 coordinate system even when a tile drops most of the reference and text rows."""
    _, h, w = full
    h, w = h + h % 2, w + w % 2
    y0, y1, x0, x1 = box
    th, tw = y1 - y0, x1 - x0
    target = (y0 / h, (y1 + th % 2) / h, x0 / w, (x1 + tw % 2) / w)
    positions = layout.position_ids
    if text_rows is not None:
        # Text stays at its original indices. The reference/target timeline
        # still starts after the complete prompt, including the omitted rows.
        n = layout.signature[0]
        positions[:n, 0] = text_rows.nonzero().flatten().to(positions)
        positions[n:, 0].add_(text_rows.numel() - n)

    guides = sum(kind == "cond" for _, _, kind in layout.segments)
    spatial = [target] * guides
    for p in places[guides:]:
        spatial.append(None if p is None else ((y0 + p[0] * th) / h, (y0 + p[1] * th) / h,
                                                 (x0 + p[2] * tw) / w, (x0 + p[3] * tw) / w))
    place(layout, latents, spatial, h, w)
    area = math.sqrt(h * w)
    xs = _axis(w, area, 0., 1., w // 2)
    ys = _axis(h, area, 0., 1., h // 2)
    ref_audio = iter(r for r in refs if r.get("ref_audio_t", 0))
    for a, b, kind in layout.segments:
        if kind == "video":
            grid = positions[a:b].view(full[0], (th + 1) // 2, (tw + 1) // 2, 3)
            grid[..., 1] = ys[y0 // 2:(y1 + 1) // 2, None]
            grid[..., 2] = xs[x0 // 2:(x1 + 1) // 2]
        elif kind in SOUND:
            axis = xs
            if kind == "ref_audio":
                ref = next(ref_audio)
                if ref["kind"] == "video_audio":
                    rw = ref["latent_w"]
                    axis = _axis(rw, math.sqrt(rw * ref["latent_h"]), 0., 1., rw // 2)
            positions[a:(a + b) // 2, 2] = axis[0]
            positions[(a + b) // 2:b, 2] = axis[-1]


def packed(payload: dict, text_len: int, size, audio_t: int, keeps: list, places: list, *, coordinates=None) -> dict:
    """The payload of a video of size (latent frames, height, width) with a layout of its own: conditioning put where
    it lies (place) and rows left out (repack). keeps and places have one entry per conditioning latent, in the
    payload's order."""
    from comfy.ldm.minimax.model import PackedLayout
    t, h, w = size
    h, w = h + h % 2, w + w % 2  # as the model pads it, to whole patches
    layout = PackedLayout(text_len, t, h, w, audio_t, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
    latents = payload["cond_video_latents"]
    if coordinates is not None:
        _position_tile(layout, latents, places, *coordinates)
    out = dict(payload)
    if all(k is None for k in keeps):
        out["layout"] = layout
        return out
    out["layout"], left = repack(layout, keeps)
    out["cond_video_latents"] = [latents[j] for j in left]
    if any(keeps[j] is not None for j in left):
        out[KEEP] = torch.cat([torch.ones(rows_of(latents[j]), dtype=torch.bool) if keeps[j] is None else keeps[j]
                               for j in left])
    return out


def _window_origin(window) -> int:
    """Undo MiniMaxH3._window_payload's shift only for looking up the full-length guide mask."""
    if window is None:
        return 0
    return h3_frame_start(window.index_list[0]) - int(getattr(window, "causal_anchor_index", None) is not None)


def _sample_stats(executor, *args, **kwargs):
    """Report each sampler invocation, including model staging, without retaining its tensors."""
    if not log.isEnabledFor(logging.INFO):
        return executor(*args, **kwargs)
    from comfy import model_management as mm

    device = executor.class_obj.model_patcher.load_device

    def available():
        try:
            ram = mm.get_free_memory(torch.device("cpu")) / 2**30
            if device.type == "cuda":
                return f"RAM {ram:.2f} GiB, VRAM {torch.cuda.mem_get_info(device)[0] / 2**30:.2f} GiB"
            return f"RAM {ram:.2f} GiB"
        except (RuntimeError, OSError):
            return "memory statistics unavailable"

    before = available()
    start = perf_counter()
    result = executor(*args, **kwargs)
    elapsed = perf_counter() - start
    log.info("H3 Tiled Refine: sample %s in %.2fs, free before [%s], after [%s]",
             kwargs.get("latent_shapes"), elapsed, before, available())
    return result


def _prepare_guide_windows(executor, model, *args, **kwargs):
    """Keep the original Qwen presentation and guide-mask origin across both native window modes."""
    options = kwargs.get("model_options") or {}
    handler = options.get("context_handler")
    if handler is not None and hasattr(handler, "cond_retain_index_list"):
        from comfy import patcher_extension
        from comfy.context_windows import IndexListCallbacks

        retain = handler.cond_retain_index_list

        def resize(key, value, window, x, device, _conds):
            if key != "minimax_payload":
                return None
            resized = model.model.resize_cond_for_context_window(
                key, value, window, x, device, retain_index_list=retain)
            # With only unrelated motion references, H3 leaves the payload alone.
            # A reference as long as one window is still shorter than the source.
            if resized is None and any(r.get("kind") in ("video", "video_audio") for r in value.cond.get("refs") or ()):
                resized = value
            if resized is not None:
                data = {**resized.cond, "arbor_guide_frame_offset": _window_origin(window)}
                # The native handler slices a synchronized reference latent, but the
                # text encoder's picture blocks still describe the entire reference.
                if data.get("refs"):
                    data["refs"] = [
                        dict(r, arbor_text_t=old["latent_t"], arbor_follows_window=old["latent_t"] == window.total_frames)
                        if old.get("kind") in ("video", "video_audio") else r
                        for old, r in zip(value.cond["refs"], data["refs"], strict=True)]
                return resized._copy_with(data)

        handler = options["context_handler"] = copy.copy(handler)
        handler.callbacks = patcher_extension.copy_nested_dicts(handler.callbacks)
        patcher_extension.add_callback_with_key(IndexListCallbacks.RESIZE_COND_ITEM, "arbor_guide_mask",
                                                resize, handler.callbacks)
    return executor(model, *args, **kwargs)


def _tile_options(c, full, box):
    """Keep per-branch attention statistics tied to the same tile over successive steps."""
    opts = {**c.get("transformer_options", {}), "arbor_h3_tile": box}
    ids = opts.get("uuids")
    if not ids:
        return opts
    payload = c.get("minimax_payload") or {}
    origin = payload.get("arbor_guide_frame_offset")
    if origin is None:
        origin = _window_origin(opts.get("context_window"))
    key = repr((full, box, origin))
    # One UUID per conditioning branch. Extra list entries would change batch partitioning.
    return {**opts, "uuids": [uuid.uuid5(u, key) if isinstance(u, uuid.UUID) else (u, key) for u in ids]}


def _tile_input(streams, box):
    """Pack a strided video crop and the shared audio directly into one allocation."""
    y0, y1, x0, x1 = box
    parts = [streams[0][..., y0:y1, x0:x1], *streams[1:]]
    b = parts[0].shape[0]
    sizes = [p.numel() // b for p in parts]
    out = parts[0].new_empty((b, 1, sum(sizes)))
    for dst, src in zip(out.split(sizes, dim=-1), parts):
        dst.view_as(src).copy_(src)
    return out, [p.shape for p in parts]


def _layout_key(box, full, audio_t, text_len, rows, payload):
    """Only geometry goes into PackedLayout. Never retain an encoding, an input latent or a model."""
    refs = tuple((r["kind"], r.get("latent_t"), r.get("latent_h"), r.get("latent_w"),
                  r.get("ref_audio_t"), framed_like(r, *full)) for r in payload.get("refs") or ())
    kfs = tuple((kf["resolved_frame_index"],
                 kf["latent"].shape[2] if kf.get("latent") is not None else None,
                 kf["audio_latent"].shape[-1] if kf.get("audio_latent") is not None else None)
                for kf in payload.get("keyframes") or ())
    return box, full, audio_t, text_len, None if rows is None else rows.numpy().tobytes(), refs, kfs


def make_wrapper(tiles_y: int, tiles_x: int, overlap: int, feather: int, previous=None, guide_mask=None,
                 margin: int = 1, *, sparse_auto=False):
    """model_function_wrapper: run each model call tile by tile and blend the denoised predictions. With a guide mask,
    only the guide tokens inside it go in: a tile it misses runs without the guide, a tile it touches with part of
    it. A reference video framed like the video is cut to each tile, with what the text says of it, and put at the
    positions of where it lies in the tile."""
    from comfy.model_management import throw_exception_if_processing_interrupted
    from comfy.utils import unpack_latents
    announced = set()
    layouts = {}

    @lru_cache(maxsize=2)
    def plans(h, w, device, ny, nx):
        return [(box, weight.to(device) if weight is not None else None)
                for box, weight in _tile_plan(h, w, ny, nx, overlap, feather)]

    @lru_cache(maxsize=1)
    def grid(h, w):
        return mask_grid(guide_mask, h, w)

    @lru_cache(maxsize=16)
    def guide(h, w, count, frame):
        return _guide_tokens(grid(h, w), count, frame, margin)

    def run(apply_model, x, t, c, args):
        if previous is not None:
            return previous(apply_model, {**args, "input": x, "timestep": t, "c": c})
        return apply_model(x, t, **c)

    def say(key, message, *values):
        if key not in announced:
            announced.add(key)
            log.info("H3 Tiled Refine: " + message, *values)

    def tile_conds(c, box, full, audio_t, counts):
        """What one tile's conds differ in from the whole video's: its payload, and its text if part of that is left
        out. full is the whole video's latent size (frames, height, width)."""
        payload = c.get("minimax_payload")
        if not isinstance(payload, dict):
            return {}
        t, h, w = full
        y0, y1, x0, x1 = box
        size = (t, y1 - y0, x1 - x0)
        whole = size == full
        refs = payload.get("refs") or []
        framed = [not whole and framed_like(r, t, h, w) for r in refs]  # the references cut to this tile
        pad_guide = whole and (h % 2 or w % 2) and payload.get("keyframes")
        tile = payload if whole and not pad_guide else crop_payload(payload, box, full=full)
        out = {"minimax_payload": tile}
        text, tags = c.get("c_crossattn"), payload.get("text_token_tags")
        text_rows = None
        if any(framed):
            videos = [f for r, f in zip(refs, framed) if r.get("kind") in ("video", "video_audio")]
            say("refs", "<Video %s> has the video's framing and is cropped to each tile",
                ">, <Video ".join(str(i + 1) for i, f in enumerate(videos) if f))  # numbered as the prompt does
            if torch.is_tensor(tags) and torch.is_tensor(text) and tags.numel() == text.shape[1]:
                text_rows = text_keep(tags.cpu(), refs, box, full)
                if text_rows is not None:
                    indices = text_rows.nonzero().flatten()
                    text = out["c_crossattn"] = text.index_select(1, indices.to(text.device))
                    tile["text_token_tags"] = tags.reshape(-1).index_select(0, indices.to(tags.device)).reshape(*tags.shape[:-1], -1)
                    counts[2] += indices.numel()
                    counts[3] += text_rows.numel()
        if not torch.is_tensor(text):
            return out
        try:
            keyframes = [kf for kf in tile.get("keyframes") or [] if kf.get("latent") is not None]
            keeps = [None] * len(tile.get("cond_video_latents") or [])
            places = [None] * len(keyframes) + [ref_place(r, box, h, w) if f else None
                                                for r, f in zip(refs, framed) if "latent" in r]
            if len(places) != len(keeps):
                raise ValueError("H3 conditioning does not match its latents")
            if guide_mask is not None and keyframes:
                origin = payload.get("arbor_guide_frame_offset")
                if origin is None:
                    origin = _window_origin(c.get("transformer_options", {}).get("context_window"))
                for j, kf in enumerate(keyframes):
                    frame = origin + kf.get("resolved_frame_index", 0)
                    k = _token_slice(guide(h, w, kf["latent"].shape[2], frame), box)
                    counts[0] += int(k.sum())
                    counts[1] += k.numel()
                    keeps[j] = None if bool(k.all()) else k
            unguided = bool(keyframes) and all(k is not None and not bool(k.any()) for k in keeps[:len(keyframes)])
            if unguided:
                tile = out["minimax_payload"] = crop_payload(tile, (0, size[1], 0, size[2]), False)
                keeps, places = keeps[len(keyframes):], places[len(keyframes):]
            # With static pictures a whole-frame window can still carry the full
            # clip's layout. Cache its actual AV geometry just like a spatial tile.
            signature = getattr(tile.get("layout"), "signature", None)
            rebuild = not whole or (signature is not None and (signature[1], signature[4]) != (t, audio_t))
            if rebuild or any(k is not None for k in keeps):
                key = None
                if rebuild and not (guide_mask is not None and keyframes):
                    key = _layout_key(box, full, audio_t, text.shape[1], text_rows, payload)
                    if key in layouts:
                        out["minimax_payload"] = {**tile, "layout": layouts[key]}
                        return out
                result = packed(tile, int(text.shape[1]), size, audio_t, keeps, places,
                                coordinates=None if whole else (box, full, text_rows, refs))
                out["minimax_payload"] = result
                if key is not None:
                    layout = result["layout"]
                    # The next step visits tiles in the same order. Evicting the oldest
                    # on a miss drops the next tile and can force a full rebuild every
                    # step. Keep the layouts that fit (at most 33 bytes per CPU row).
                    if (layout.position_ids.device.type == "cpu" and len(layouts) < 24
                            and layout.seq_len + sum(v.seq_len for v in layouts.values()) <= 512_000):
                        layouts[key] = layout
        except Exception as e:  # H3 changed under us: refine with the stock packing rather than fail
            if "packing" not in announced:
                announced.add("packing")
                log.warning("H3 Tiled Refine: using native layout for incompatible tile conditioning (%s)", e)
        return out

    def wrapper(apply_model, args):
        nonlocal sparse_auto
        x, t, c = args["input"], args["timestep"], args["c"]
        shapes = c.get("latent_shapes")
        if shapes is None or len(shapes) < 2:
            return run(apply_model, x, t, c, args)
        if sparse_auto and tiles_x == tiles_y == 0:
            faster = _sparse_grid(c.get("minimax_payload") or {}, tuple(shapes[0][-3:]), int(shapes[1][-1]), overlap)
            if faster is not None:
                try:
                    return sample_tiles(apply_model, args, *faster)
                except RuntimeError as error:
                    from comfy import model_management as mm
                    mm.raise_non_oom(error)
                    sparse_auto = False
                # The failed call's traceback must release its activations before retrying.
                mm.soft_empty_cache()
                log.warning("H3 Tiled Refine: insufficient memory for larger tiles, retrying at native tile size")
        return sample_tiles(apply_model, args, tiles_y, tiles_x)

    def sample_tiles(apply_model, args, ny, nx):
        x, t, c = args["input"], args["timestep"], args["c"]
        shapes = c["latent_shapes"]
        streams = unpack_latents(x, shapes)
        video = streams[0]
        h, w = video.shape[-2:]
        full, audio_t = (video.shape[2], h, w), int(shapes[1][-1])
        plan = plans(h, w, video.device, ny, nx)
        counts = [0, 0, 0, 0]  # guide tokens kept, of; text rows kept, of

        def report():
            payload = c.get("minimax_payload")
            refs = (payload.get("refs") or ()) if isinstance(payload, dict) else ()
            images = sum(r.get("kind") == "image" for r in refs)
            say((h, w, len(plan), images), "%dx%d px, tiles: %d, up to %dx%d px%s%s%s", w * 16, h * 16, len(plan),
                max(b[3] - b[2] for b, _ in plan) * 16, max(b[1] - b[0] for b, _ in plan) * 16,
                f", full reference images per tile: {images}" if images else "",
                f", guide mask keeps {counts[0] / counts[1]:.0%} of the guide tokens" if counts[1] else "",
                f", a tile keeps {counts[2] / counts[3]:.0%} of the text rows" if counts[3] else "")

        if len(plan) == 1:
            conds = tile_conds(c, plan[0][0], full, audio_t, counts)
            if sparse_auto and c.get("transformer_options", {}).get("context_window") is not None:
                # Even a whole-frame window needs its own sparse attention statistics.
                conds["transformer_options"] = _tile_options(c, full, plan[0][0])
            report()
            return run(apply_model, x, t, {**c, **conds}, args)

        # Accumulate into the final packed tensor. No second full-size video to concatenate.
        result = torch.zeros_like(x, dtype=torch.float32)
        outputs = unpack_latents(result, shapes)
        missing = [None] * len(streams)
        for box, wt in plan:
            throw_exception_if_processing_interrupted()  # a step is several model calls: let Cancel in between
            y0, y1, x0, x1 = box
            xt, tshapes = _tile_input(streams, box)
            ct = {**c, "latent_shapes": tshapes, "transformer_options": _tile_options(c, full, box),
                  **tile_conds(c, box, full, audio_t, counts)}
            if torch.is_tensor(c.get("denoise_mask")):
                ct["denoise_mask"] = c["denoise_mask"][..., y0:y1, x0:x1]
            raw = run(apply_model, xt, t, ct, args)
            # A single invalid prediction can spoil every subsequent denoising step.
            # Only materialise per-frame masks on a damaged tile, never clamp normal detail.
            lo, hi = torch.aminmax(raw)
            damaged = not bool(torch.isfinite(lo) & torch.isfinite(hi))
            if damaged:
                log.warning("H3 Tiled Refine: non-finite prediction in %s, using valid neighbours or input", box)
            for i, pred in enumerate(unpack_latents(raw, tshapes)):
                view = (..., slice(y0, y1), slice(x0, x1)) if i == 0 else (...,)
                if damaged:
                    invalid = ~torch.isfinite(pred).all(dim=1, keepdim=True)
                    if missing[i] is None:
                        missing[i] = torch.zeros_like(outputs[i][:, :1])
                    missing[i][view].add_(invalid * wt if i == 0 else invalid)
                    pred = pred.masked_fill(invalid, 0)
                if i == 0:
                    outputs[i][view].addcmul_(pred, wt)
                else:
                    outputs[i].add_(pred)
            del pred, raw, xt, ct
        report()
        for i, (out, lost) in enumerate(zip(outputs, missing)):
            if lost is not None:
                remaining = (1 if i == 0 else len(plan)) - lost
                out.div_(remaining.clamp_min(1e-6))
                torch.where(remaining > 1e-6, out, streams[i].float(), out=out)
            elif i:
                out.div_(len(plan))
        return result.to(x.dtype)

    return wrapper


class H3TiledRefine(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Arbor_H3TiledRefine", "Tiled Refine for MiniMax H3", CAT_SAMPLING,
            "Lower an H3 step's memory by sampling the video in overlapping spatial tiles, blended at every "
            "step. Each tile keeps all reference pictures and all frames in the current window. Guides, "
            "denoise masks and synchronized video references are cropped to each tile. Connect the upscaled "
            "AV latent to the sampler for low-denoise refinement. Set both axes to 1 to disable tiling.",
            [IO.Model.Input("model", tooltip="A MiniMax H3 model (after LoRAs and attention patches)"),
             IO.Int.Input("tiles_x", default=0, min=0, max=6,
                          tooltip="Tiles across. Set both axes to 0 for automatic sizing. Sparse attention can use "
                                  "fewer tiles with reference pictures or one synchronized video."),
             IO.Int.Input("tiles_y", default=0, min=0, max=6, tooltip="Tiles down; 0 = auto"),
             IO.Int.Input("overlap", default=128, min=0, max=1024, step=32,
                          tooltip="Shared pixels. Blend across the actual overlap on the H3 patch grid. Start at 128."),
             IO.Mask.Input("guide_mask", optional=True,
                           tooltip="Where the guide counts, frame by frame. Only the guide tokens inside it go in: "
                                   "the masked area follows the guide, the rest is redrawn freely (how freely "
                                   "depends on the start noise), and fewer tokens run faster. Not connected: the "
                                   "whole guide. Grow it with Grow Mask for more margin")],
            [IO.Model.Output(display_name="model")],
            ["h3 tiled", "tiled diffusion", "multidiffusion", "tiled sampling", "low vram", "refine", "upscale"],
            input_list=False)

    @classmethod
    def execute(cls, model, tiles_x, tiles_y, overlap, guide_mask=None) -> IO.NodeOutput:
        if type(model.model).__name__ != "MiniMaxH3":
            raise ValueError(f"Tiled Refine for MiniMax H3: needs a MiniMax H3 model, got {type(model.model).__name__}")
        ov = max(0, int(overlap) // 16)
        ov += ov % 2
        if (tiles_x != 1 or tiles_y != 1) and not getattr(model, "is_dynamic", lambda: True)():
            log.warning("H3 Tiled Refine: dynamic VRAM is off, so every tile streams the weights again — "
                        "tiling saves memory but runs slower in this mode")
        m = model.clone()
        from comfy.patcher_extension import CallbacksMP, WrappersMP
        if not m.get_wrappers(WrappersMP.OUTER_SAMPLE, "arbor_h3_stats"):
            m.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "arbor_h3_stats", _sample_stats)
        previous = m.model_options.get("model_function_wrapper")
        mask = None if guide_mask is None else (guide_mask[None] if guide_mask.dim() == 2 else guide_mask).cpu()
        if mask is not None and not install_row_filter(m.model.diffusion_model):
            log.warning("H3 Tiled Refine: this H3 build can't take a guide mask; every tile keeps the whole guide")
            mask = None
        if not m.get_wrappers(WrappersMP.PREPARE_SAMPLING, "arbor_guide_mask"):
            m.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "arbor_guide_mask", _prepare_guide_windows)
        # Manual grids are exact. Only expand automatic tiles on the tested
        # CUDA dynamic-VRAM path with ComfyUI's native sparse attention patch.
        sparse_auto = (tiles_y == tiles_x == 0 and mask is None and getattr(m, "is_dynamic", lambda: False)()
                       and m.load_device.type == "cuda" and m.get_callbacks(CallbacksMP.ON_CLEANUP, "block_sparse_attention")
                       and torch.cuda.get_device_properties(m.load_device).total_memory >= 15 * 2**30)
        m.set_model_unet_function_wrapper(make_wrapper(int(tiles_y), int(tiles_x), ov, ov, previous, mask,
                                                       sparse_auto=bool(sparse_auto)))
        return IO.NodeOutput(m)


NODES = [H3TiledRefine, H3AddGuideFrames]
