"""Split H3 clips in pixel frames and restore processed lists on the original timeline."""

from bisect import bisect_right
import logging
from time import perf_counter

import torch
from comfy.nested_tensor import NestedTensor

from .common import IO, schema, unwrap
from .media import h3_frame_start
from .nodes_sampling import CAT_SAMPLING

log = logging.getLogger("Arbor")


def _streams(value):
    return tuple(value.unbind()) if isinstance(value, NestedTensor) else (value,)


def _pack(parts):
    return parts[0] if len(parts) == 1 else NestedTensor(parts)


def _layout(item):
    if torch.is_tensor(item) and item.ndim == 4:
        return (0,)
    if not isinstance(item, dict) or "samples" not in item:
        raise ValueError("H3: connect IMAGE or LATENT batches.")
    parts = _streams(item["samples"])
    if len(parts) not in (1, 2) or not all(torch.is_tensor(p) for p in parts):
        raise ValueError("H3: expected a latent tensor or a video/audio pair.")
    video = parts[0]
    if len(parts) == 1 and video.ndim == 4:
        return (0,)
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError("H3: expected a MiniMax H3 video latent [B,24,T,H,W].")
    if len(parts) == 1:
        return (2,)
    audio = parts[1]
    if audio.ndim != 4 or audio.shape[1:3] != (32, 2) or audio.shape[0] != video.shape[0]:
        raise ValueError("H3: H3 audio must be [B,32,2,A] with the same batch size as the video.")
    return (2, 3)


def _slice_mask(mask, sample, dim, start, end):
    if not torch.is_tensor(mask):
        raise ValueError("H3: invalid noise_mask.")
    # ComfyUI interprets a lower-rank video mask as one timeline shared across B.
    if sample.ndim == 5 and mask.ndim < 5:
        mask = mask.reshape(1, 1, -1, *mask.shape[-2:])
    elif mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim <= dim:
        raise ValueError("H3: noise_mask has no matching axis.")
    if mask.shape[dim] == 1:
        return mask
    if mask.shape[dim] != sample.shape[dim]:
        raise ValueError("H3: noise_mask must match the selected latent axis or be shared (length 1).")
    return mask.narrow(dim, start, end - start)


def _slice(item, dims, spans, offset=0):
    start, end = spans[0]
    parts = _streams(item["samples"])
    out = item.copy()
    out["samples"] = _pack([x.narrow(d, a, b - a) for x, d, (a, b) in zip(parts, dims, spans)])
    if item.get("noise_mask") is not None:
        masks = _streams(item["noise_mask"])
        if len(masks) > len(parts):
            raise ValueError("H3: too many noise_mask streams.")
        out["noise_mask"] = _pack([_slice_mask(m, x, d, a, b)
                                   for m, x, d, (a, b) in zip(masks, parts, dims, spans)])
    if dims[0] == 0:
        indices = item.get("batch_index", range(offset, offset + parts[0].shape[0]))
        if len(indices) != parts[0].shape[0]:
            raise ValueError("H3: batch_index must have one entry per sample.")
        out["batch_index"] = list(indices[start:end])
    return out


def _runs(starts, ends, blend):
    """Cover the output once. Only intervals with multiple contributors need arithmetic."""
    if not blend:
        # The largest pyramid weight switches at the overlap midpoint. Earlier wins ties.
        cuts = [0, *((a + b + 1) // 2 for a, b in zip(ends, starts[1:])), ends[-1]]
        for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
            yield start, end, range(i, i + 1)
        return
    edges = sorted(set(starts + ends))
    for start, end in zip(edges, edges[1:]):
        yield start, end, range(bisect_right(ends, start), bisect_right(starts, start))


def _render(tensors, dim, starts, ends, start, end, active, dst=None):
    """Copy a single source or blend into the final destination, without a full-frame scratch buffer."""
    length = end - start
    i = active.start
    first = tensors[i].narrow(dim, start - starts[i], length)
    if len(active) == 1:
        return first if dst is None else dst.copy_(first)
    if dst is None:
        dst = first.new_empty(first.shape)
    shape = [1] * first.ndim
    shape[dim] = -1
    pos = torch.arange(start, end, device=first.device, dtype=torch.float32)
    weights = torch.minimum(pos - starts[i] + 1, ends[i] - pos)
    for j in active[1:]:
        w = torch.minimum(pos - starts[j] + 1, ends[j] - pos)
        weights.add_(w)
        alpha = (w / weights).to(first.dtype).view(shape)
        other = tensors[j].narrow(dim, start - starts[j], length)
        torch.lerp(first, other, alpha, out=dst)
        first = dst
    return dst


def _mapped_images(tensors, shape, starts, ends, blend):
    """Use Comfy's own temporary volume only when a large CPU output would exhaust RAM."""
    from comfy import model_management as mm
    import folder_paths
    from .region_frame_storage import mapped_frame_chunks

    first = tensors[0]
    frame_bytes = first[0].nbytes
    size = frame_bytes * shape[0]
    if mm.get_free_memory(first.device) >= size + (1 << 30):
        return None
    step = max(1, (32 << 20) // frame_bytes)

    def chunks():
        for start, end, active in _runs(starts, ends, blend):
            for a in range(start, end, step):
                yield _render(tensors, 0, starts, ends, a, min(a + step, end), active)

    result = mapped_frame_chunks(shape, first.dtype, chunks, folder_paths.get_temp_directory(),
                                 check_interrupt=mm.throw_exception_if_processing_interrupted)
    if result is None:
        log.warning("H3 Split and Merge: insufficient RAM and temporary storage for %.2f GiB of frames. "
                    "Merge video latents before VAE Decode to lower peak memory.", size / 2**30)
    else:
        log.info("H3 Split and Merge: using temporary storage for %.2f GiB of frames.", size / 2**30)
    return result


def _combine(tensors, dim, name, offsets=None, blend=True):
    first = tensors[0]
    for x in tensors[1:]:
        if (x.shape[:dim] + x.shape[dim + 1:] != first.shape[:dim] + first.shape[dim + 1:]
                or x.dtype != first.dtype or x.device != first.device):
            raise ValueError(f"H3: {name} must match outside axis {dim}, including dtype and device. "
                             f"Got {tuple(first.shape)} and {tuple(x.shape)}.")
    if offsets is None:
        return torch.cat(tensors, dim=dim) if len(tensors) > 1 else first
    ends = [start + x.shape[dim] for x, start in zip(tensors, offsets)]
    if offsets[0] or any(not 0 <= a < b <= c < d for a, b, c, d in
                         zip(offsets, offsets[1:], ends, ends[1:])):
        raise ValueError(f"H3: invalid {name} window boundaries.")
    shape = list(first.shape)
    shape[dim] = ends[-1]
    # Untouched slices of one source can be reunited as a single view. Never
    # infer this from shapes alone, or write into cached inputs shared by other branches.
    ptr = first.untyped_storage().data_ptr()
    if all(x.untyped_storage().data_ptr() == ptr and x.stride() == first.stride()
           and x.storage_offset() == first.storage_offset() + start * first.stride(dim)
           and x.is_neg() == first.is_neg() and x.is_conj() == first.is_conj()
           for x, start in zip(tensors[1:], offsets[1:])):
        return first.as_strided(shape, first.stride())
    blend = blend and first.is_floating_point()
    images = dim == 0 and first.ndim == 4
    if images and first.device.type == "cpu" and first[0].nbytes * shape[0] >= 1 << 30:
        mapped = _mapped_images(tensors, shape, offsets, ends, blend)
        if mapped is not None:
            return mapped
    # H3 VAE returns [C,T,H,W] viewed as [T,H,W,C]. Preserve its channel
    # planes instead of interleaving billions of pixels just to join time slices.
    if images and first.stride(2) == 1 and first.stride(-1) > 1:
        out = first.new_empty((shape[-1], *shape[:-1])).movedim(0, -1)
    else:
        out = first.new_empty(shape)
    for start, end, active in _runs(offsets, ends, blend):
        _render(tensors, dim, offsets, ends, start, end, active, out.narrow(dim, start, end - start))
    return out


def _join_masks(masks, samples, dim, offsets, blend):
    # Keep one shared mask compact. Mixed masked / unmasked clips follow
    # ComfyUI's sampler convention: missing mask means fully denoisable.
    template = next(m for m in masks if m is not None)
    if template.shape[dim] == 1 and all(m is template for m in masks):
        return template
    expanded = []
    for mask, sample in zip(masks, samples):
        if mask is None:
            mask = template.new_ones([1 if d == dim else n for d, n in enumerate(template.shape)])
        shape = list(mask.shape)
        shape[dim] = sample.shape[dim]
        expanded.append(mask.expand(shape))
    return _combine(expanded, dim, "noise masks", offsets, blend)


def _join(items, dims, offsets=None, blend=True):
    offsets = offsets or [None] * len(dims)
    if torch.is_tensor(items[0]):
        return _combine(items, 0, "images", offsets[0], blend)
    out = items[0].copy()
    # Per-clip fields have no unambiguous representation in one LATENT.
    special = {"samples", "noise_mask"}
    if dims[0] == 0:
        special.add("batch_index")
        out["batch_index"] = [index for item in items for index in item["batch_index"]]
    for item in items[1:]:
        for key in (out.keys() | item.keys()) - special:
            a, b = out.get(key), item.get(key)
            if a is b:
                continue
            same = torch.equal(a, b) if torch.is_tensor(a) and torch.is_tensor(b) else a == b
            if not isinstance(same, bool) or not same:
                raise ValueError(f"H3: latent metadata differs for '{key}'.")
    streams = list(zip(*(_streams(item["samples"]) for item in items)))
    out["samples"] = _pack([_combine(xs, d, "latents", starts, blend)
                            for xs, d, starts in zip(streams, dims, offsets)])
    masks = [_streams(item["noise_mask"]) if item.get("noise_mask") is not None else () for item in items]
    if any(masks):
        joined = []
        for i in range(max(map(len, masks))):
            joined.append(_join_masks([ms[i] if i < len(ms) else None for ms in masks],
                                      streams[i], dims[i], offsets[i], blend))
        out["noise_mask"] = _pack(joined)
    return out


def _image_latents(items, size):
    """4D latents are independent samples. They have no overlapping video timeline."""
    if len(items) == 1:
        n = items[0]["samples"].shape[0]
        if n <= size:
            return items
        return [_slice(items[0], (0,), [(i, min(i + size, n))]) for i in range(0, n, size)]
    pieces, offset = [], 0
    for item in items:
        n = item["samples"].shape[0]
        pieces.append(_slice(item, (0,), [(0, n)], offset))
        offset += n
    return [_join(pieces, (0,))]


def _frames(item):
    if torch.is_tensor(item):
        if not len(item):
            raise ValueError("H3: the image batch is empty.")
        return len(item)
    t = _streams(item["samples"])[0].shape[2]
    if t % 5 != 2:
        raise ValueError(f"H3: expected a complete H3 clip (5k+2 video steps), got {t}.")
    return h3_frame_start(t)


def _split(item, dims, size, overlap):
    frames = _frames(item)
    if frames <= size:
        # Comfy represents a single batch and a one-element list identically.
        return [item]
    audio = _streams(item["samples"])[1].shape[3] if len(dims) == 2 else None
    pieces = []
    # Keep the stride constant, including at the tail. The last window's real
    # length makes the split reversible after a VAE or sampler replaces the tensors.
    for start in range(0, frames - overlap, size - overlap):
        end = min(start + size, frames)
        if torch.is_tensor(item):
            pieces.append(item[start:end])
        else:
            spans = [(start // 17 * 5, end // 17 * 5 + 2)]
            if audio is not None:
                spans.append((round(start * audio / frames), round(end * audio / frames)))
            pieces.append(_slice(item, dims, spans))
    return pieces


def _merge(items, dims, size, overlap, blend):
    lengths = [_frames(item) for item in items]
    for i, length in enumerate(lengths):
        if length != size and (i != len(items) - 1 or not overlap < length < size):
            raise ValueError(f"H3: segment {i + 1} has {length} frames. Expected {size} frames per window "
                             f"and {overlap + 1} to {size} in the last one. Use the same context length "
                             "and overlap for splitting and merging, and preserve frame counts.")
    starts = [i * (size - overlap) for i in range(len(items))]
    if torch.is_tensor(items[0]):
        return _join(items, dims, [starts], blend)

    offsets = [[start // 17 * 5 for start in starts]]
    if len(dims) == 2:
        # Native H3 uses 40 audio steps/s at 24 video frames/s. Recover the
        # whole timeline first so rounding never accumulates across windows.
        frames = starts[-1] + lengths[-1]
        audio = round(frames * 40 / 24)
        audio_offsets = []
        for i, (item, start, length) in enumerate(zip(items, starts, lengths)):
            n = _streams(item["samples"])[1].shape[3]
            end = round((start + length) * audio / frames)
            expected = end - round(start * audio / frames)
            # Independently encoded windows may round one step differently.
            # Anchor the first at zero and the others at their absolute end.
            if n != expected and (abs(n - expected) > 1 or n != round(length * 40 / 24)):
                raise ValueError(f"H3: segment {i + 1} expected {expected} audio steps, got {n}. "
                                 "Check the context length, overlap and audio duration.")
            audio_offsets.append(end - n if i else 0)
        offsets.append(audio_offsets)
    return _join(items, dims, offsets, blend)


def _grid(value, minimum):
    # Same flooring and maximum overlap as MiniMaxH3ContextWindows.execute.
    return max(minimum, (int(unwrap(value)) - 5) // 17 * 17 + 5)


class Rebatch(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        import nodes

        kind = IO.MatchType.Template("media", [IO.Image, IO.Latent])
        return schema(
            "Arbor_Rebatch", "Split and Merge for MiniMax H3", CAT_SAMPLING,
            "One batch splits into H3 windows. A list of windows merges using the same length and overlap.",
            [IO.MatchType.Input("media", template=kind, display_name="input"),
             IO.Int.Input("context_length", default=124, min=22, max=nodes.MAX_RESOLUTION, step=17,
                          tooltip="Window length in frames, on the H3 grid (17n + 5)."),
             IO.Int.Input("context_overlap", default=39, min=5, step=17,
                          tooltip="Shared frames between windows. Use the same value to split and merge."),
             IO.Boolean.Input("blend", default=True, advanced=True,
                              tooltip="Merge with pyramid weights. Turn off to cut between windows without ghosting.")],
            [IO.MatchType.Output(template=kind, display_name="batches", is_output_list=True)],
            ["H3", "rebatch", "context windows", "split video", "join latents", "AV", "重设批次", "分段合并"])

    @classmethod
    def execute(cls, media, context_length=124, context_overlap=39, blend=True) -> IO.NodeOutput:
        if not media:
            raise ValueError("H3: connect an image batch or a latent.")
        dims = _layout(media[0])
        images = torch.is_tensor(media[0])
        if any(torch.is_tensor(x) != images or _layout(x) != dims for x in media[1:]):
            raise ValueError("H3: use the same kind of media throughout the list.")
        length = _grid(context_length, 22)
        overlap = min(_grid(context_overlap, 5), length - 17)
        if not images and dims == (0,):
            return IO.NodeOutput(_image_latents(media, length))
        if len(media) == 1:
            pieces = _split(media[0], dims, length, overlap)
            if len(pieces) > 1:
                log.info("H3 split: %d frames -> %d windows (%d frames, overlap %d, last %d).",
                         _frames(media[0]), len(pieces), length, overlap, _frames(pieces[-1]))
            return IO.NodeOutput(pieces)
        start = perf_counter()
        merged = _merge(media, dims, length, overlap, unwrap(blend))
        data = (merged,) if images else _streams(merged["samples"])
        log.info("H3 merge: %d windows -> %d frames, %s %.1f MiB in %.2fs.",
                 len(media), _frames(merged), "IMAGE" if images else "LATENT",
                 sum(x.nbytes for x in data) / 2**20, perf_counter() - start)
        return IO.NodeOutput([merged])


NODES = [Rebatch]
