"""Local H3 crop codecs. Never change a VAE shared by other workflow nodes."""

import copy

import torch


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


def _tile_work(hw, tile, overlap):
    """Pixels processed across all tiles, including repeated overlap."""
    def axis(size):
        if size <= tile:
            return size
        stride = tile - overlap
        return tile * (1 + (size - tile + stride - 1) // stride)

    return axis(hw[0]) * axis(hw[1])


def crop_tiles(vae, hw):
    """Select the spatial grid for one prepared native encoder or decoder."""
    coder = vae.first_stage_model
    if (vae.device.type != "cuda" or vae.vae_dtype != torch.float16
            or not vae.handles_tiling or not getattr(coder, "tiling", False)
            or getattr(coder, "noncausal", True) or not getattr(coder, "comfy_has_chunked_io", False)
            or (coder.tile_size, coder.tile_overlap_min, coder.vae_ratio) != (256, 64, 16)
            or any(name in vars(coder) for name in ("encode", "decode", "tiled_encode", "tiled_decode", "split_tiles"))
            or any(getattr(vae.patcher, key, None) for key in ("object_patches", "patches", "injections", "wrappers"))):
        return vae

    # One extra latent cell lets two tiles cover 480 instead of 448 pixels.
    # Require at least 20% less work; a larger tile alone is not beneficial.
    tile = coder.tile_size + coder.vae_ratio
    if _tile_work(hw, tile, 64) > .8 * _tile_work(hw, coder.tile_size, 64):
        return vae

    local = copy.copy(vae)
    local.first_stage_model = copy.copy(coder)
    local.first_stage_model.tile_size = tile
    factor = (tile / coder.tile_size) ** 2
    local.memory_used_encode = lambda shape, dtype: int(vae.memory_used_encode(shape, dtype) * factor)
    local.memory_used_decode = lambda shape, dtype: int(vae.memory_used_decode(shape, dtype) * factor)

    # Comfy calls these on OOM with channel-first tensors. Retry the original
    # 256 grid through its chunked entry points. The encoder input is already
    # normalized, and each reel has exactly one video in its batch.
    local._encode_tiled_owned = lambda x, **kw: vae.encode(x[0].movedim(0, -1))
    local._decode_tiled_owned = lambda z, **kw: vae.decode(z).movedim(-1, 1)
    return local
