"""Source dialogue on H3's 24 fps video / 40 Hz audio timeline."""

import math

import torch


def _step(frame):
    # Round absolute boundaries, never the running sum of window lengths.
    return round(frame * 40 / 24)


def _check_audio(z):
    if (not torch.is_tensor(z) or z.ndim != 4 or z.shape[:3] != (1, 32, 2) or not z.shape[-1]
            or not z.is_floating_point()):
        raise ValueError("Region Redraw: expected a MiniMax H3 audio latent [1,32,2,T] or an H3 AV latent.")
    return z.detach().cpu()


def _encode(audio, vae, frames):
    from comfy.audio import resample
    from comfy.model_management import throw_exception_if_processing_interrupted

    if vae is None or getattr(vae, "audio_sample_rate", 32000) != 32000:
        raise ValueError("Region Redraw: connect the MiniMax H3 audio VAE to audio_vae for an AUDIO input.")
    wave, sr = audio.get("waveform"), audio.get("sample_rate")
    if (not torch.is_tensor(wave) or wave.ndim != 3 or wave.shape[0] != 1 or wave.shape[1] not in (1, 2)
            or not wave.shape[-1] or not isinstance(sr, int) or sr <= 0):
        raise ValueError("Region Redraw: supply one mono or stereo AUDIO track with a positive sample rate.")
    wave = wave[..., :math.ceil(frames * sr / 24)].detach().cpu()
    if sr != 32000:
        wave = resample(wave, sr, 32000)
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2, -1)

    # Keep the audio VAE working set independent of movie length. Chunk boundaries
    # are multiples of the 800-sample hop. Discard one second of context on each
    # internal side and reuse the resulting track across all speakers and crops.
    total = math.ceil(wave.shape[-1] / 800)
    block, context = 12 * 40, 40
    parts = []
    for start in range(0, total, block):
        throw_exception_if_processing_interrupted()
        end = min(start + block, total)
        lo, hi = max(0, start - context), min(total, end + context)
        z = _check_audio(vae.encode(wave[..., lo * 800:hi * 800].movedim(1, -1)))
        if z.shape[-1] != hi - lo:
            raise ValueError("Region Redraw: expected 40 audio steps/s from the MiniMax H3 audio VAE.")
        parts.append(z[..., start - lo:end - lo])
    return torch.cat(parts, dim=-1)


def dialogue_window(samples, first, count):
    """Align the same soundtrack to every crop using the source frame numbers."""
    return samples[..., _step(first):_step(first + count)]


def prepare_dialogue(audio, audio_vae, frames):
    from comfy.nested_tensor import NestedTensor

    if not isinstance(audio, dict):
        raise ValueError("Region Redraw: connect AUDIO or a MiniMax H3 audio/AV latent.")
    if "samples" in audio:
        z = audio["samples"]
        if isinstance(z, NestedTensor):
            parts = z.unbind()
            if len(parts) != 2 or parts[0].ndim != 5 or parts[0].shape[:2] != (1, 24):
                raise ValueError("Region Redraw: expected one MiniMax H3 AV pair.")
            z = parts[1]
        samples = _check_audio(z)
    else:
        samples = _encode(audio, audio_vae, frames)
    report = "Locked source audio for all regions (24 fps)."
    if samples.shape[-1] < _step(frames):
        report += f"\nAudio ends at {samples.shape[-1] / 40:.3f}s. Remaining frames have no audio guidance."
    return samples, report
