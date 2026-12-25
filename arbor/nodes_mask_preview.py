"""Follow a mask in a video and return the same frames shown in the node."""

import math
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F

from . import media, nodes_region as region
from .common import CAT_MEDIA, IO, schema


def _bounds(masks, height, width, check):
    """Use the redraw node's speckle rejection, keeping all subjects in one box."""
    mh, mw = masks.shape[1:]
    boxes, tiny = {}, {}
    step = region.at_once(mh, mw)
    for start in range(0, len(masks), step):
        check()
        batch = masks[start:start + step]
        # Use the same half-strength cutoff even for entirely translucent masks.
        active = batch > batch.amax(dim=(1, 2), keepdim=True) * .5
        _, regions = region.split_regions(active, height, width, label_mode="none")
        for i in range(len(batch)):
            if i in regions:
                left, top, right, bottom = zip(*(box for _, box in regions[i]))
                boxes[start + i] = (min(left), min(top), min(width, max(right)), min(height, max(bottom)))
                continue
            # Preserve tiny selections if that is all the clip contains. Isolated
            # speckles during an occlusion must never reset a real track.
            if boxes:
                continue
            foreground = active[i].cpu().numpy()
            rows = np.flatnonzero(foreground.any(axis=1))
            if len(rows):
                cols = np.flatnonzero(foreground[rows[0]:rows[-1] + 1].any(axis=0))
                tiny[start + i] = (int(cols[0]) * width // mw, int(rows[0]) * height // mh,
                                   math.ceil((int(cols[-1]) + 1) * width / mw),
                                   math.ceil((int(rows[-1]) + 1) * height / mh))
    return boxes or tiny


def _canvas(boxes, height, width, context):
    """One stable aspect per IMAGE batch, based on typical mask proportions."""
    spans = [(r - l, b - t) for l, t, r, b in boxes.values()]
    widest, tallest = map(max, zip(*spans))
    ratio = median(w / h for w, h in spans)
    # Only relax the aspect if a real selection would otherwise be clipped.
    ratio = min(max(ratio, widest / height), width / tallest)
    side = min(height, width / ratio, context * max(tallest, widest / ratio))
    # Even outputs also work when sent directly to Create Video / Save Video.
    return 2 * math.ceil(round(side, 8) / 2), 2 * math.ceil(round(side * ratio, 8) / 2)


def _centered_origin(center, start, end, side, limit):
    """Let the smoothed track absorb jitter without spending the subject's margins."""
    middle = (start + end) / 2
    # Keep at least 80% of each available half-margin, unless at a source edge.
    room = max(0, side - (end - start)) * .1
    center = min(max(center, middle - room), middle + room)
    return region._origin_in_frame(center - side / 2, side, limit)


def _framing(images, masks, expand, check):
    """Track one mask sequence continuously, independent of changes in the source video."""
    n, h, w = images.shape[:3]
    boxes = _bounds(masks, h, w, check) if expand else {}
    if not boxes:
        return (h, w), [(0, 0, w, h)] * n

    context = 1 + 2 * expand
    shape = _canvas(boxes, h, w, context)
    ratio = shape[1] / shape[0]
    if len(masks) == 1:
        boxes = dict.fromkeys(range(n), boxes[0])
    frames = range(n)
    left, top, right, bottom = next(iter(boxes.values()))
    crop, _ = region._track_crop([region.Run(boxes)], frames, boxes, shape, (right - left, bottom - top),
                                 h, w, context=context, least=1, paste="mask", grow=0,
                                 feather=0, number=0)
    positions = []
    for f in frames:
        x, y, cw, ch = crop.pos[f]
        if f in boxes:
            left, top, right, bottom = boxes[f]
        # Redraw can trade context for sampling detail. Preview keeps the
        # requested padding through sudden changes of position and scale.
        fit = max(bottom - top, (right - left) / ratio)
        size = max(fit, min(h, w / ratio, max(ch, fit * context)))
        x = _centered_origin(x + cw / 2, left, right, size * ratio, w)
        y = _centered_origin(y + ch / 2, top, bottom, size, h)
        positions.append((x, y, size * ratio, size))
    return shape, positions


def _view(frame, box, shape):
    """Keep native pixels where possible, and use the same transform for image and alpha."""
    x, y, w, h = box
    if (h, w) == shape and x == int(x) and y == int(y):
        return frame[int(y):int(y + h), int(x):int(x + w)]
    return region.window(frame[None], box, shape)[0].clamp_(0, 1)


class MaskPreview(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Arbor_MaskPreview", "Mask Track Preview", CAT_MEDIA,
            "Preview a white mask over video frames and output the same view. Set opacity to zero for clean crops.",
            [IO.Image.Input("images", tooltip="A source image or video frames in playback order."),
             IO.Mask.Input("mask", tooltip="One mask per frame or one shared mask for the whole clip."),
             IO.Float.Input("opacity", default=0.5, min=0.0, max=1.0, step=0.05,
                            tooltip="At zero the mask still guides framing but stays invisible."),
             IO.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=1.0,
                            tooltip="Playback rate of the video preview."),
             IO.Float.Input("expand", default=0.0, min=0.0, max=3.0, step=0.01,
                            tooltip="0 shows the full frame. Positive values follow the mask's typical aspect "
                                    "ratio. 0.10 requests a 10% margin per side, where space permits.")],
            [IO.Image.Output(display_name="images", tooltip="The preview frames before video compression."),
             IO.Video.Output(display_name="video", tooltip="The silent preview MP4 at the selected frame rate.")],
            ["mask preview", "mask overlay", "track preview", "crop to mask", "SAM3"],
            input_list=False, is_output_node=True)

    @classmethod
    def execute(cls, images, mask, opacity=0.5, fps=24.0, expand=0.0, **_legacy_inputs):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        from comfy_api.latest import InputImpl

        if images.ndim != 4 or images.shape[-1] < 3 or not images.numel():
            raise ValueError("Mask Track Preview needs a nonempty RGB image batch.")
        masks = region.plain(mask)
        if masks.ndim != 3 or not masks.numel() or len(masks) not in (1, len(images)):
            raise ValueError(f"Mask Track Preview expected one mask or {len(images)} masks, got {tuple(mask.shape)}.")
        if not (0 <= opacity <= 1 and 1 <= fps <= 120 and 0 <= expand <= 3):
            raise ValueError("Expected opacity 0–1, fps 1–120 and expand 0–3.")
        check = mm.throw_exception_if_processing_interrupted
        shape, boxes = _framing(images, masks, expand, check)
        h, w = shape
        full = all(box == (0, 0, images.shape[2], images.shape[1]) for box in boxes)
        if full:
            output = region.output_frames(images) if opacity else images
        else:
            output = torch.empty((len(images), h, w, images.shape[-1]), dtype=images.dtype,
                                 device=mm.intermediate_device())
        white = output.new_ones(3)
        progress = ProgressBar(len(images))

        def frames():
            for i, box in enumerate(boxes):
                check()
                frame = output[i]
                if not full:
                    frame.copy_(_view(images[i], box, shape))
                rgb = frame[..., :3]
                if opacity:
                    weight = masks[0 if len(masks) == 1 else i]
                    if weight.shape != images.shape[1:3]:
                        weight = F.interpolate(weight[None, None].float(), size=images.shape[1:3],
                                               mode="bilinear", align_corners=False)[0, 0]
                    weight = _view(weight[..., None], box, shape).to(rgb).clamp(0, 1)
                    rgb.lerp_(white, weight.mul_(opacity))
                pixels = rgb.detach().mul(255).round_().clamp_(0, 255).byte().cpu().numpy()
                # H.264 in 4:2:0 needs even dimensions. Only the MP4 gets this border.
                if h % 2 or w % 2:
                    pixels = np.pad(pixels, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
                progress.update(1)
                yield pixels

        path, ref = media.temp_file("mask_preview", "mp4")
        try:
            media.encode_mp4(frames(), len(images), fps, w + w % 2, h + h % 2, None, path=path)
        except BaseException:
            Path(path).unlink(missing_ok=True)
            raise
        return IO.NodeOutput(output, InputImpl.VideoFromFile(path), ui={"images": [ref], "animated": [True]})


NODES = [MaskPreview]
