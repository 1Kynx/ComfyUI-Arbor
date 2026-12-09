r"""Exercise Arbor tiles and native H3 windows on CPU, without loading model weights.

    python_embeded\python.exe tests\test_h3_windows.py <path-to-ComfyUI>
"""
import gc
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
if __name__ == "__main__" and len(sys.argv) > 1:
    sys.path.insert(0, sys.argv.pop(1))
from comfy.cli_args import args
args.cpu = True

import torch
import nodes
import comfy.model_base as mb
import comfy.model_patcher as mp
import comfy.samplers as sm
import comfy.sampler_helpers as helpers
import comfy.utils as utils
from comfy.nested_tensor import NestedTensor
from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode as Win
from arbor.nodes_sampling import H3TiledRefine as Tile

logging.getLogger("Arbor").setLevel(logging.INFO)
torch.manual_seed(55)
torch.set_num_threads(1)
video = torch.randn(1, 24, 17, 12, 16)  # 56 real frames
audio = torch.randn(1, 32, 2, 93)
av = NestedTensor([video, audio])
masks = NestedTensor([torch.full_like(video, .5), torch.zeros_like(audio)])
guide = [{"resolved_frame_index": 35, "latent": video[:, :, 10:11]}]
mask = torch.zeros(56, 12, 16)
mask[35] = 1
calls = []


def forward(z, t, **c):
    v, a = utils.unpack_latents(z, c["latent_shapes"])
    window = c["transformer_options"].get("context_window")
    assert v.shape[2:] == (7, 8, 10), v.shape
    assert a.shape[-1] in (36, 37), a.shape
    assert c["denoise_mask"].shape[2:] == (7, 8, 10)
    assert c["audio_denoise_mask"].shape[-1] == a.shape[-1]
    kfs = c["minimax_payload"].get("keyframes") or []
    for kf in kfs:
        assert kf["latent"].shape[-2:] == (8, 10)
    calls.append((window.index_list[0] if window else None,
                  [kf["resolved_frame_index"] for kf in kfs]))
    return z


# Keep the real H3 window-to-modality map, conditioning, mask pooling, layout,
# model patcher, sampler wrappers, CFGGuider and calc_cond_batch. Skip the weights.
model = mb.MiniMaxH3.__new__(mb.MiniMaxH3)
torch.nn.Module.__init__(model)
model.current_patcher = None
model.concat_keys = ()
model.manual_cast_dtype = None
model.latent_format = SimpleNamespace(temporal_downscale_ratio=3.4, process_in=lambda x: x, process_out=lambda x: x)
model.model_sampling = SimpleNamespace(noise_scaling=lambda sigma, noise, latent: latent + sigma * noise,
                                       inverse_noise_scaling=lambda sigma, state: state)
model.diffusion_model = SimpleNamespace(_cond_video_rows=lambda payload, device: None,
                                        patch_size=(1, 2, 2), dtype=torch.float32, preprocess_text_embeds=lambda x: x)
model.memory_required = lambda *a, **k: 0
model.apply_model = forward
base = mp.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"), size=1)


class IdentitySampler:
    def sample(self, guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar):
        out = sm.calc_cond_batch(guider.inner_model, [guider.conds["positive"]], latent_image,
                                 sigmas[:1], extra_args["model_options"])[0]
        if callback is not None:
            callback(0, out, out, 1)
        return out


def run(tile_first, sequential, mode):
    calls.clear()
    guide_mask = {"none": None, "keep": mask, "drop": 1.0 - mask}[mode]

    def tile(p):
        return Tile.execute(p, 2, 2, 32, guide_mask=guide_mask).result[0]

    def window(p):
        return Win.execute(p, 22, 5, "pyramid", False, sequential_steps=int(sequential)).result[0]

    patcher = window(tile(base)) if tile_first else tile(window(base))
    guider = sm.CFGGuider(patcher)
    guider.inner_set_conds({"positive": [[torch.ones(1, 4, 8), {"minimax_keyframes": guide}]]})
    # Replace only the *inner* model loader, leaving PREPARE_SAMPLING hooks active.
    with patch.object(helpers, "_prepare_sampling", lambda p, shape, conds, **kw: (p.model, conds, [])):
        result = guider.sample(av, av, IdentitySampler(), torch.tensor([1., 0.]),
                               denoise_mask=masks, seed=123, disable_pbar=True)
    differences = []
    for source, actual in zip(av.unbind(), result.unbind(), strict=True):
        torch.testing.assert_close(source, actual)
        differences.append((actual - source).abs().max().item())
    assert not patcher.model_options["context_handler"].callbacks, "callbacks leaked into the shared model"
    assert len(calls) == 12, calls
    assert all(calls[i:i + 4] == [calls[i]] * 4 for i in [0, 4, 8])
    positions = [f for win, f in calls[::4]]
    windows = [win for win, f in calls[::4]]
    correct = positions == ([[], [], []] if mode == "drop" else [[], [18], [1]])
    print("tiles-first" if tile_first else "windows-first", "warmup" if sequential else "joint",
          "mask", mode, "calls", len(calls), "window starts", windows,
          "local guides", positions, "max error", max(differences), "PASS" if correct else "FAIL", flush=True)
    return correct


if __name__ == "__main__":
    results = [run(t, s, g) for s in (False, True) for g in ("none", "keep", "drop") for t in (False, True)]
    del base, model
    gc.collect()
    assert all(results), "Missing or misaligned guide frames in some windows"
