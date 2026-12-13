"""Video and audio helpers shared by Compare Viewer, Video Grid and the file nodes.

VIDEO values are comfy_api VideoInput objects (VideoFromFile / VideoFromComponents);
AUDIO values are dicts {"waveform": [batch, channels, samples], "sample_rate"}.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F

import folder_paths

BROWSER_EXTS = {".mp4", ".m4v", ".webm", ".mov"}  # played as they are; anything else is re-encoded
VIEW_CRF = 8  # H.264 quality for videos re-encoded only to be shown (lower = closer to the source)
VIEW_GOP = 12  # a keyframe every 12 frames in those videos (half a second at 24 fps)


def h3_frame_start(t: int) -> int:
    """Pixel-frame boundary of H3 latent t. Each group spans 1 + 4 + 4 + 4 + 4 frames."""
    groups, remainder = divmod(t, 5)
    return 17 * groups + (0, 1, 5, 9, 13)[remainder]


def is_video(v) -> bool:
    return hasattr(v, "save_to") and hasattr(v, "get_dimensions")


def is_audio(v) -> bool:
    return isinstance(v, dict) and isinstance(v.get("waveform"), torch.Tensor) and bool(v.get("sample_rate"))


def temp_file(prefix: str, ext: str) -> tuple[str, dict]:
    """A fresh file in temp/arbor and its /view reference."""
    sub = "arbor"
    d = os.path.join(folder_paths.get_temp_directory(), sub)
    os.makedirs(d, exist_ok=True)
    name = f"{prefix}_{uuid.uuid4().hex[:12]}.{ext}"
    return os.path.join(d, name), {"filename": name, "subfolder": sub, "type": "temp"}


def view_ref(path: str) -> dict | None:
    """/view reference for a file inside ComfyUI's output, input or temp folder, else None."""
    full = os.path.abspath(path)
    for kind, root in (("output", folder_paths.get_output_directory()), ("input", folder_paths.get_input_directory()),
                       ("temp", folder_paths.get_temp_directory())):
        try:
            rel = os.path.relpath(full, os.path.abspath(root))
        except ValueError:  # another drive
            continue
        if not rel.startswith(".."):
            sub, name = os.path.split(rel)
            return {"filename": name, "subfolder": sub, "type": kind}
    return None


def plain_file(v) -> str | None:
    """The file behind a video that is exactly that file (not trimmed, cropped or in memory)."""
    from comfy_api.latest import InputImpl
    if not isinstance(v, InputImpl.VideoFromFile):
        return None
    try:
        src = v.get_stream_source()
        start, duration = v.get_active_trim_window()
        crop = getattr(v, "get_active_crop_rect", None)
        if (crop() if crop else getattr(v, "_VideoFromFile__crop", None)) is not None:
            return None
    except Exception:
        return None
    if not isinstance(src, str) or start or duration:
        return None
    return src if os.path.isfile(src) else None


def video_info(v) -> dict:
    """Size, rate and length — whatever the video can tell without decoding."""
    path = plain_file(v)
    if path:
        # Comfy's getters each reopen the file. Some count frames by decoding
        # the entire clip when its container lacks frame-count metadata.
        import av
        try:
            with av.open(path) as container:
                stream = container.streams.video[0]
                info = {"w": stream.width, "h": stream.height}
                if container.duration is not None:
                    info["dur"] = container.duration / av.time_base
                elif stream.duration is not None and stream.time_base:
                    info["dur"] = float(stream.duration * stream.time_base)
                if stream.average_rate:
                    info["fps"] = float(stream.average_rate)
                if stream.frames:
                    info["frames"] = stream.frames
                elif stream.duration and stream.time_base and stream.average_rate:
                    info["frames"] = round(stream.duration * stream.time_base * stream.average_rate)
                return info
        except (av.error.FFmpegError, OSError, ValueError, IndexError):
            pass
    out = {}
    for key, get in (("wh", lambda: v.get_dimensions()), ("fps", lambda: float(v.get_frame_rate())),
                     ("dur", lambda: float(v.get_duration())), ("frames", lambda: int(v.get_frame_count()))):
        try:
            out[key] = get()
        except Exception:
            pass
    w, h = out.pop("wh", (0, 0))
    return {"w": int(w), "h": int(h), **out}


_COPIES: dict = {}  # (file, modified, size) -> (its copy in temp, the copy's /view reference)


def _copied(path: str, prefix: str) -> dict:
    """/view reference of a copy in temp of a file the page cannot reach where it is. One copy per file, for as
    long as the file stays as it is."""
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    copy, ref = _COPIES.get(key, ("", None))
    if not os.path.isfile(copy):
        copy, ref = temp_file(prefix, os.path.splitext(path)[1].lstrip(".").lower())
        shutil.copyfile(path, copy)
        _COPIES[key] = (copy, ref)
    return ref


def video_ref(v, prefix: str = "video") -> dict:
    """/view reference the browser can play: the file itself when it is one (a copy of it when it lies outside
    ComfyUI's folders), else an MP4 in temp."""
    path = plain_file(v)
    if path and os.path.splitext(path)[1].lower() in BROWSER_EXTS:
        return view_ref(path) or _copied(path, prefix)
    from comfy_api.latest import InputImpl, Types
    path, ref = temp_file(prefix, "mp4")
    if isinstance(v, InputImpl.VideoFromComponents):  # frames in memory, e.g. Create Video's output
        try:
            width, height = write_view_mp4(v, path)
            return {**ref, "w": width, "h": height}
        except Exception:
            pass  # fall back to ComfyUI's own writer
    # near-lossless (ComfyUI's default is CRF 18): the viewer is for comparing, so a clip made in the
    # workflow should look like itself next to a picture or a saved file, not like a second encode
    try:
        v.save_to(path, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO, crf=VIEW_CRF)
    except TypeError:  # a video type without the crf option
        v.save_to(path, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.AUTO)
    return ref


def write_view_mp4(v, path: str) -> tuple[int, int]:
    """An MP4 made for the viewer: near-lossless, a keyframe every VIEW_GOP frames and no B-frames.

    With ComfyUI's writer a clip has one keyframe and B-frames, so every seek decodes from the first frame and
    a picture a (hardware) decoder gets wrong stays wrong until the clip is reloaded. Short GOPs make seeking
    cheap and exact, and any such error clears within half a second. Frames and audio as ComfyUI writes them.
    """
    import math
    import av
    from comfy_api.latest._input_impl import video_types as vt

    comp = v.get_components()
    images = comp.images
    n, h, w = images.shape[0], images.shape[1], images.shape[2]
    if min(n, w, h) == 0:
        raise ValueError("cannot preview an empty video")
    pad_w, pad_h = w % 2, h % 2
    rate = Fraction(round(float(comp.frame_rate) * 1000), 1000)
    try:
        color = v.get_color_space()
    except Exception:
        color = "sRGB"
    with av.open(path, mode="w", format="mp4", options={"movflags": "use_metadata_tags+faststart"}) as out:
        vs = out.add_stream("libx264", rate=rate)
        vs.width, vs.height, vs.pix_fmt = w + pad_w, h + pad_h, "yuv420p"
        vs.options = {"crf": str(VIEW_CRF), "g": str(VIEW_GOP), "keyint_min": str(VIEW_GOP), "bf": "0", "preset": "fast"}
        if color in getattr(vt, "VIDEO_COLOR_TRANSFERS", {}):
            vt.set_video_color_properties(vs.codec_context, color)
        audio = comp.audio
        astream = None
        if audio:
            sr = int(audio["sample_rate"])
            wave = audio_batch(audio)[0, :, :math.ceil(sr / rate * n)]
            layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(wave.shape[0], "stereo")
            if layout == "stereo":
                wave = wave[:2]
            astream = out.add_stream("aac", rate=sr, layout=layout)
        for img in images:
            rgb = img[..., :3].detach().mul(255).clamp_(0, 255).byte().cpu().numpy()
            if pad_w or pad_h:
                # yuv420p needs pairs of pixels. Extend the last row/column without resampling the crop.
                rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame = frame.reformat(format="yuv420p", dst_colorspace=getattr(vt, "BT709_NCL", None))
            if color in getattr(vt, "VIDEO_COLOR_TRANSFERS", {}):
                vt.set_video_color_properties(frame, color)
            out.mux(vs.encode(frame))
        out.mux(vs.encode(None))
        if astream is not None:
            _mux_audio(out, astream, wave, sr, layout)
    return w + pad_w, h + pad_h


# ------------------------------------------------------------------ audio

def _mux_audio(container, stream, waveform: torch.Tensor, rate: int, layout: str):
    """Feed planar audio in bounded chunks with sample-accurate timestamps."""
    import av
    step = 65536
    for offset in range(0, waveform.shape[-1], step):
        samples = waveform[:, offset:offset + step].detach().to(device="cpu", dtype=torch.float32)
        frame = av.AudioFrame.from_ndarray(samples.contiguous().numpy(), format="fltp", layout=layout)
        frame.sample_rate, frame.pts = rate, offset
        container.mux(stream.encode(frame))
    container.mux(stream.encode(None))


def write_flac(waveform: torch.Tensor, rate: int, path: str, meta: dict | None = None):
    """One clip ([channels, samples]) as FLAC, the way ComfyUI's audio saving writes it."""
    import av
    if waveform.dim() == 1:
        waveform = waveform[None]
    if waveform.shape[0] > 2:  # FLAC layouts here: mono or stereo
        waveform = waveform[:2]
    layout = "mono" if waveform.shape[0] == 1 else "stereo"
    with av.open(path, mode="w", format="flac") as container:
        for k, v in (meta or {}).items():
            container.metadata[k] = json.dumps(v)
        stream = container.add_stream("flac", rate=rate, layout=layout)
        _mux_audio(container, stream, waveform, rate, layout)


def peaks(waveform: torch.Tensor, n: int = 480) -> list[float]:
    """n loudness peaks (0..1) of a clip ([channels, samples]) for drawing its waveform."""
    samples = waveform.detach().float().cpu().numpy()
    if not samples.size:
        return []
    length = samples.shape[-1]
    n = max(1, min(n, length))
    edges = torch.linspace(0, length, n + 1, device="cpu")[:-1].long().numpy()
    # Reduce each channel directly into bins. Avoid a full stereo abs() and mono copy.
    hi = np.maximum.reduceat(samples, edges, axis=-1)
    lo = np.minimum.reduceat(samples, edges, axis=-1)
    out = np.maximum(hi, -lo).reshape(-1, n).max(axis=0).tolist()
    top = max(out) or 1.0
    return [round(min(1.0, p / top), 3) for p in out]


def audio_batch(a: dict) -> torch.Tensor:
    """View an AUDIO input as [batch, channels, samples] without unbinding clips."""
    w = a["waveform"]
    return w[None, None] if w.dim() == 1 else (w[None] if w.dim() == 2 else w)


def audio_clips(a: dict) -> list[tuple[torch.Tensor, int]]:
    """Every clip of an AUDIO batch as ([channels, samples], rate)."""
    rate = int(a["sample_rate"])
    return [(clip, rate) for clip in audio_batch(a)]


def audio_ref(waveform: torch.Tensor, rate: int, prefix: str = "audio") -> dict:
    path, ref = temp_file(prefix, "flac")
    write_flac(waveform, rate, path)
    return ref


def _file_audio(path) -> tuple[torch.Tensor, int] | None:
    """Optional sound track of a grid cell backed by a file."""
    from .nodes_files import load_audio
    try:
        a = load_audio(path)
    except Exception:
        return None
    return a["waveform"][0], int(a["sample_rate"])


def mix(tracks: list[tuple[torch.Tensor, int]], rate: int = 48000) -> torch.Tensor | None:
    """Mix clips into one stereo track at `rate` ([2, samples]); louder than 1 is scaled down."""
    tracks = [t for t in tracks if t is not None and t[0].numel()]
    if not tracks:
        return None
    lengths = [max(1, round(w.shape[1] * rate / r)) for w, r in tracks]
    out = torch.zeros(2, max(lengths), device="cpu", dtype=torch.float32)
    for (w, r), length in zip(tracks, lengths):
        w = w[:2].detach().to(device="cpu", dtype=torch.float32)
        if r != rate:
            w = F.interpolate(w[None], size=length, mode="linear", align_corners=False)[0]
        out[:, :length].add_(w)  # mono broadcasts to both channels
    peak = float(out.abs().max())
    return out.div_(peak) if peak > 1 else out


# ------------------------------------------------------------------ frames

def _resize(frames: torch.Tensor, w: int, h: int):
    """Yield RGB frames in small batches. Bound temporary float buffers for large cells."""
    batch = max(1, min(16, 2_000_000 // max(w * h, frames.shape[1] * frames.shape[2])))
    for k in range(0, frames.shape[0], batch):
        x = frames[k:k + batch, ..., :3].detach().float().movedim(-1, 1)
        if x.shape[-2:] != (h, w):
            x = F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
        rgb = x.clamp(0, 1).mul_(255).round_().byte().movedim(1, -1).cpu().numpy()
        del x
        yield from rgb


def clip_frames(v, size, crop=None, *, path, stack, threads, include_audio=False):
    """Return a forward-only reader, fps and optional audio. Count actual decoded frames."""
    from comfy_api.latest import InputImpl

    track = None

    def cut(frame):
        if crop is None:
            return frame
        h, w = frame.shape[:2]
        cw, ch = min(crop[0], w), min(crop[1], h)
        x, y = (w - cw) // 2, (h - ch) // 2
        return frame[y:y + ch, x:x + cw]

    if path:
        import av

        def decode():
            for frame in container.decode(stream):
                tw, th = size(frame.width, frame.height)
                yield cut(frame.reformat(width=tw, height=th, format="rgb24").to_ndarray())

        container = stack.enter_context(av.open(path))
        stream = container.streams.video[0]
        stream.thread_count = threads or 1
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or stream.guessed_rate or v.get_frame_rate())
        frames = decode()
        if not threads:
            # Extra files beyond the live decoder limit are decoded one at a time.
            frames = iter([f.copy() for f in frames])
            container.close()
        if include_audio:
            track = _file_audio(path)
    else:
        if isinstance(v, torch.Tensor):
            images, fps = v, 0.0
        else:
            comps = v.get_components()
            images, fps = comps.images, float(comps.frame_rate)
            if include_audio and is_audio(getattr(comps, "audio", None)):
                track = audio_batch(comps.audio)[0], int(comps.audio["sample_rate"])
        tw, th = size(int(images.shape[2]), int(images.shape[1]))
        frames = map(cut, _resize(images, tw, th))
        if not isinstance(v, (torch.Tensor, InputImpl.VideoFromComponents)):
            # Trimmed or composite sources materialize a full temporary tensor. Release it before the next clip.
            frames = iter([f.copy() for f in frames])

    index, current = -1, None

    def read(target):
        nonlocal index, current
        while index < target:
            frame = next(frames, None)
            if frame is None:
                break
            index, current = index + 1, frame
        return current, index

    return read, fps, track


def encode_mp4(frames, count: int | None, fps: float, width: int, height: int, audio: torch.Tensor | None,
               rate: int = 48000, path: str | None = None) -> str:
    """Encode up to `count` frames (None for all) from `frames` (uint8 [height, width, 3]) as H.264 MP4,
    with an optional stereo track ([2, samples] at `rate`). Returns the file path (temp by default)."""
    import av
    from itertools import islice
    if path is None:
        path, _ = temp_file("video_grid", "mp4")
    rate_q = Fraction(fps).limit_denominator(1001)
    with av.open(path, mode="w") as c:
        vs = c.add_stream("libx264", rate=rate_q)
        vs.width, vs.height, vs.pix_fmt = width, height, "yuv420p"
        vs.options = {"crf": "19", "preset": "medium"}
        aus = None
        if audio is not None:
            aus = c.add_stream("aac", rate=rate, layout="stereo")
        written = 0
        for arr in islice(frames, count):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = written
            frame.time_base = 1 / rate_q
            c.mux(vs.encode(frame))
            written += 1
        c.mux(vs.encode(None))
        if aus is not None:
            _mux_audio(c, aus, audio[:, :round(written / fps * rate)], rate, "stereo")
    return path
