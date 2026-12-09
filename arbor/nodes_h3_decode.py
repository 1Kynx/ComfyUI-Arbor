"""Stream MiniMax H3 latents through ComfyUI's video encoder without a full RGB batch."""

from contextlib import closing
from fractions import Fraction
import logging
import os
from time import perf_counter

import torch
from comfy_api.latest import InputImpl, Types
from comfy.nested_tensor import NestedTensor

from . import media
from .common import IO, schema, unwrap
from .nodes_sampling import CAT_SAMPLING

log = logging.getLogger("Arbor")
OVERLAP = 5
HAS_CHROMA = hasattr(InputImpl.VideoFromComponents, "get_chroma_subsampling")


def _native_mt(vae):
    """Only take the raw-pixel path for the stock H3 temporal layout we know."""
    model = getattr(vae, "first_stage_model", None)
    if model is None:
        return False
    try:
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from comfy.sd import VAE
    except ImportError:
        return False

    if type(vae) is not VAE or type(model) is not MiniMaxH3VideoVAE or getattr(model, "noncausal", False):
        return False
    # Respect per-instance decode patches and custom postprocessing via vae.decode.
    identity = (lambda x: x).__code__
    transform = getattr(vae.process_output, "__code__", None)
    if (getattr(vae.decode, "__func__", None) is not VAE.decode
            or "decode" in vars(model) or "decode_temporal" in vars(model)
            or transform is None or transform.co_code != identity.co_code or transform.co_consts != identity.co_consts):
        return False
    layout = ("tokens_chunk_size", "token_overlap", "vae_ratio_t", "frame_pre_padding", "frame_overlap")
    return (all(hasattr(model, attr) for attr in ("_adaptive_decode", "_finalize_pixels", "blend"))
            and tuple(getattr(model, key, None) for key in layout) == (5, 2, 4, 3, 5))


def _mt_blocks(video, vae, stride):
    """Match MiniMaxH3VideoVAE.decode_temporal, retaining the raw tail across transfers."""
    import comfy.model_management as mm
    from comfy.model_prefetch import pause_malloc_graph

    model = vae.first_stage_model
    vae.throw_exception_if_invalid()
    with mm.cuda_device_context(vae.device):
        required = vae.memory_used_decode(video[:, :, :stride + 2].shape, vae.vae_dtype)
        with pause_malloc_graph():
            mm.load_models_gpu([vae.patcher], memory_required=required, force_full_load=vae.disable_offload)
        carry = None
        for start in range(0, video.shape[2] - 2, stride):
            z = video[:, :, start:start + stride + 2].to(device=vae.device, dtype=vae.vae_dtype)
            z = z * model.latents_std.view(1, -1, 1, 1, 1).to(z) + model.latents_mean.view(1, -1, 1, 1, 1).to(z)
            for i in range(0, z.shape[2] - 2, 5):
                mm.throw_exception_if_processing_interrupted()
                # A 7-step H3 group produces 17 frames and 5 shared frames.
                # Remove the three padding frames from each part as in the VAE.
                raw = model._adaptive_decode(z[:, :, i:i + 7])
                part = raw[:, :, 3:20]
                if carry is not None:
                    part = model.blend(carry, part, OVERLAP, dim=-3)
                carry = raw[:, :, 23:28].contiguous()
                del raw
                pixels = model._finalize_pixels(part).to(device="cpu", dtype=vae.vae_output_dtype())
                del part
                yield pixels[0].movedim(0, -1)
                del pixels
            del z
        yield model._finalize_pixels(carry).to(device="cpu", dtype=vae.vae_output_dtype())[0].movedim(0, -1)


def _window_blocks(video, vae, stride):
    """Public VAE fallback, including Sol whose attention spans the entire input."""
    from comfy.model_management import throw_exception_if_processing_interrupted as check_interrupt

    carry = None
    for start in range(0, max(1, video.shape[2] - 2), stride):
        check_interrupt()
        end = min(start + stride + 2, video.shape[2])
        length = media.h3_frame_start(end - start)
        last = end == video.shape[2]
        decoded = vae.decode(video[:, :, start:end])
        if decoded.ndim == 5 and decoded.shape[0] == 1:
            decoded = decoded[0]
        if decoded.ndim != 4 or len(decoded) != length:
            raise ValueError(f"H3 Stream Decode expected {length} RGB frames. Connect the matching H3 video VAE.")
        offset = 0
        if carry is not None:
            # A decoder may return a view with shared storage. Never write into it.
            weights = torch.arange(OVERLAP, device=decoded.device, dtype=decoded.dtype) / OVERLAP
            yield torch.lerp(carry.to(decoded), decoded[:OVERLAP], weights[:, None, None, None])
            carry = None
            offset = OVERLAP
        if not last:
            carry = decoded[-OVERLAP:].to(device="cpu", copy=True)
        yield decoded[offset:] if last else decoded[offset:-OVERLAP]
        del decoded


def _frames(video, vae, block, count, height, width):
    from comfy.model_management import throw_exception_if_processing_interrupted as check_interrupt
    from comfy.utils import ProgressBar

    progress = ProgressBar(count)
    stride = (block - OVERLAP) // 17 * 5
    source = _mt_blocks if video.shape[2] > 2 and _native_mt(vae) else _window_blocks
    written = 0
    with closing(source(video, vae, stride)) as blocks:
        for pixels in blocks:
            if tuple(pixels.shape[1:]) != (height, width, 3) or written + len(pixels) > count:
                raise ValueError(f"H3 Stream Decode expected {width}x{height} RGB frames, got {tuple(pixels.shape)}.")
            for i in range(len(pixels)):
                check_interrupt()
                # The encoder may still reference its last input when requesting the next block.
                yield pixels[i].to(device="cpu", copy=(i == len(pixels) - 1))
            written += len(pixels)
            progress.update(len(pixels))
            del pixels
    if written != count:
        raise ValueError(f"H3 Stream Decode expected {count} frames, got {written}.")


class _FrameStream:
    """The native VideoFromComponents writer reads shape and iterates images once."""

    def __init__(self, frames, count, height, width):
        self.shape = (count, height, width, 3)
        self.frames = frames

    def __iter__(self):
        return self.frames


class H3StreamDecode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Arbor_H3StreamDecode", "Streaming Decode for MiniMax H3", CAT_SAMPLING,
            "Decode a merged H3 video latent in short blocks directly to a video file.",
            [IO.Latent.Input("samples", tooltip="One H3 video or AV latent. Merge sampled windows first."),
             IO.Vae.Input("vae", tooltip="The matching MiniMax H3 video VAE."),
             IO.Audio.Input("audio", optional=True, tooltip="Optional full-length audio from the audio decoder."),
             IO.Int.Input("decode_frames", default=39, min=22, max=124, step=17,
                          tooltip="Frames per input block. Try 22 for lower peak memory."),
             IO.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=1.0, optional=True,
                            tooltip="Playback rate. Changes duration without interpolating frames or retiming audio."),
             IO.Combo.Input("bit_depth", options=["auto", 8, 10], default="auto", advanced=True, optional=True),
             IO.Combo.Input("color_space", options=["sRGB", "HDR", "HDR PQ"], default="sRGB", advanced=True, optional=True),
             IO.Combo.Input("chroma_subsampling", options=["auto", "444", "422", "420", "none"] if HAS_CHROMA
                            else ["auto", "420", "none"],
                            default="auto", advanced=True, optional=True),
             IO.Combo.Input("codec", options=Types.VideoCodec.as_input(), default="auto", advanced=True, optional=True,
                            tooltip="Auto encodes H.264. Choose MOV in Save Video for ProRes."),
             IO.Int.Input("crf", default=18, min=0, max=63, advanced=True, optional=True,
                          tooltip="Lower values retain more detail. H.264 accepts 0–51, AV1 0–63. Ignored for ProRes.")],
            [IO.Video.Output(display_name="video")],
            ["H3", "VAE decode", "long video", "streaming", "low memory", "流式解码"])

    @classmethod
    def execute(cls, samples, vae, audio=None, decode_frames=39, crf=18, fps=24.0, bit_depth="auto",
                color_space="sRGB", chroma_subsampling="auto", codec="auto") -> IO.NodeOutput:
        if len(samples) != 1:
            raise ValueError("H3 Stream Decode needs one clip. Use Split and Merge for MiniMax H3 "
                             "with the sampling length and overlap to merge the LATENT list first.")
        video = samples[0]["samples"]
        if isinstance(video, NestedTensor):
            video = video.unbind()[0]
        if (not torch.is_tensor(video) or video.ndim != 5 or video.shape[:2] != (1, 24)
                or video.shape[2] % 5 != 2 or min(video.shape[-2:]) < 1):
            raise ValueError("H3 Stream Decode expects one H3 video latent [1,24,5n+2,H,W].")
        count = media.h3_frame_start(video.shape[2])
        height, width = (x * 16 for x in video.shape[-2:])
        block = int(unwrap(decode_frames))
        if not 22 <= block <= 124 or block % 17 != 5:
            raise ValueError("H3 Stream Decode: choose 22, 39, 56, 73, 90, 107 or 124 decode frames.")
        if isinstance(vae, list) and len(vae) != 1:
            raise ValueError("H3 Stream Decode needs one video VAE.")
        fps = float(unwrap(fps))
        if not 1 <= fps <= 120:
            raise ValueError("H3 Stream Decode requires a playback rate from 1 to 120 fps.")
        codec = Types.VideoCodec(unwrap(codec))
        crf = int(unwrap(crf))
        limit = 63 if codec == Types.VideoCodec.AV1 else 51
        if codec.value != "prores" and not 0 <= crf <= limit:
            raise ValueError(f"H3 Stream Decode requires CRF 0–{limit} for the selected codec.")
        color = unwrap(color_space)
        depth = unwrap(bit_depth)
        if depth == "auto":
            depth = 8 if color == "sRGB" else 10
        chroma = unwrap(chroma_subsampling)
        # ComfyUI 0.42–0.43 supports only 4:2:0 and has no chroma keyword.
        options = {}
        if chroma not in ("auto", "none"):
            if HAS_CHROMA:
                options["chroma_subsampling"] = chroma
            elif chroma != "420":
                raise ValueError("This ComfyUI version supports only 4:2:0. Choose auto or update ComfyUI.")
        track = None
        if unwrap(audio) is not None:
            if isinstance(audio, list) and len(audio) != 1:
                raise ValueError("H3 Stream Decode needs one full-length audio track.")
            clips = media.audio_clips(unwrap(audio))
            if len(clips) != 1:
                raise ValueError("H3 Stream Decode expects one mono or stereo audio track.")
            wave, rate = clips[0]
            if wave.ndim != 2 or wave.shape[0] not in (1, 2) or not wave.shape[1] or rate <= 0:
                raise ValueError("H3 Stream Decode needs nonempty mono or stereo audio with a positive sample rate.")
            track = {"waveform": wave.detach().cpu().unsqueeze(0), "sample_rate": rate}
            if fps != 24:
                log.warning("H3 playback rate is %g fps. Audio plays at its original speed.", fps)
        start = perf_counter()
        log.info("H3 stream decode: %d frames at %dx%d, %g fps, %d-frame input blocks.",
                 count, width, height, fps, block)
        from comfy.model_management import throw_exception_if_processing_interrupted as check_interrupt

        check_interrupt()
        ext = "mov" if codec.value == "prores" else "mp4"
        path, _ = media.temp_file("h3_decode", ext)
        try:
            with closing(_frames(video, unwrap(vae), block, count, height, width)) as frames:
                images = _FrameStream(frames, count, height, width)
                components = Types.VideoComponents(images=images, audio=track, frame_rate=Fraction(fps))
                writer = InputImpl.VideoFromComponents(components, bit_depth=int(depth), color_space=color, **options)
                writer.save_to(path, format=Types.VideoContainer(ext), codec=codec, crf=crf)
            check_interrupt()
            result = InputImpl.VideoFromFile(path)
        except BaseException:
            # Comfy's cancellation exception also inherits directly from BaseException.
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                log.warning("Could not remove incomplete H3 video %s: %s", path, exc)
            raise
        log.info("H3 stream decode: wrote %d frames in %.2fs.", count, perf_counter() - start)
        return IO.NodeOutput(result)


NODES = [H3StreamDecode]
