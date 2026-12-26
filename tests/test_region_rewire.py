"""Run with the embedded Python and the ComfyUI directory as the only argument."""

import asyncio
import sys
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()

import execution
import folder_paths
import nodes
from comfy_api.latest import ComfyAPI
from comfy.nested_tensor import NestedTensor
from comfy_execution import caching
from comfy_execution.graph_utils import ExecutionBlocker
from comfy_execution.utils import current_prompt_id
from server import PromptServer
from arbor import nodes_region as region
from arbor.region_clip_cache import RegionClipCache
from arbor.region_sam_prompt import register, with_region_outputs


@contextmanager
def prompt_cache_context(prompt_id):
    # Native caches resolve node IDs through the prompt bound to this execution context.
    token = current_prompt_id.set(prompt_id)
    try:
        yield
    finally:
        current_prompt_id.reset(token)


class Source:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("IMAGE", "MASK", "MODEL", "CLIP", "VAE", "SAMPLER", "SIGMAS")
    FUNCTION = "load"

    def load(self):
        images = (torch.arange(7).float() / 64 + 0.25).view(-1, 1, 1, 1).expand(-1, 48, 64, 3).clone()
        mask = torch.zeros(images.shape[:3])
        mask[:, 12:28, 22:36] = 1
        clip = SimpleNamespace(tokenize=str, encode_from_tokens_scheduled=lambda prompt: [prompt])
        return images, mask, object(), clip, object(), object(), torch.tensor([1., 0.])


def evict_native_outputs(runner, *ids):
    # Force ComfyUI's active-node pressure path. Stop eviction as soon as the tracked entries disappear.
    cache = runner.caches.outputs
    assert isinstance(cache, caching.RAMPressureCache)
    assert all(cache.get_local(key) is not None for key in ids)

    def available():
        return int(all(cache.get_local(key) is None for key in ids))

    with patch.object(caching, "virtual_memory_available", available):
        assert cache.ram_release(target=1, free_active=True) > 0
    assert all(cache.get_local(key) is None for key in ids)


def image_reader(received):
    class ReadClip:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"images": ("IMAGE",), "name": ("STRING",)}}

        RETURN_TYPES = ()
        FUNCTION = "read"
        OUTPUT_NODE = True

        def read(self, images, name):
            received[name].append(images.clone())
            return ()

    return ReadClip


def test_full_schedule_and_legacy_strengths():
    schedule = torch.tensor([.7, .45, .2, .1, 0.])
    recorded = []

    class ScheduledSource(Source):
        RETURN_TYPES = Source.RETURN_TYPES + ("FLOAT",)

        def load(self):
            return (*super().load()[:-1], schedule, .5)

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        recorded.append(sigmas)
        return [clip.pixels for clip in clips]

    for node in (region.H3RegionRedraw, region.H3RegionRun):
        assert "denoise" not in {i.id for i in node.define_schema().inputs}
    settings = dict(prompt="detail", seed=0, refine_size=384, context=2., max_size=480,
                    group_size=0, paste="mask", grow=0., feather=0., temporal_blend=0)
    for i, key in enumerate(("images", "masks", "model", "clip", "vae", "sampler", "sigmas")):
        settings[key] = ["source", i]
    types = {cls.define_schema().node_id: cls for cls in (region.H3RegionRedraw, *region.EXECUTION_NODES)}
    types.update(ScheduledSource=ScheduledSource, ReadSchedule=image_reader(defaultdict(list)))
    server = SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *args: None)
    runner = execution.PromptExecutor(server, cache_type=execution.CacheType.RAM_PRESSURE,
                                      cache_args={"ram": 0, "ram_inactive": 0})
    with patch.dict(nodes.NODE_CLASS_MAPPINGS, types), patch.object(region, "redraw_batch", redraw):
        for case, strength in enumerate((None, .5, ["source", 7], 1., 0.)):
            recorded.clear()
            inputs = dict(settings)
            if strength is not None:
                inputs["denoise"] = strength
            graph = {
                "source": {"class_type": "ScheduledSource", "inputs": {}},
                "region": {"class_type": "Arbor_H3RegionRedraw", "inputs": inputs},
                "read": {"class_type": "ReadSchedule", "inputs": {"images": ["region", 0], "name": "output"}},
            }
            prompt_id = f"schedule-{case}"
            prompt = with_region_outputs({"prompt": graph})["prompt"]
            valid, error, outputs, errors = asyncio.run(execution.validate_prompt(prompt_id, prompt, None))
            assert valid and not errors, (error, errors)
            result = runner.execute(prompt, prompt_id, execute_outputs=outputs)
            assert result.success, result.status_messages
            if strength == 0:
                assert not recorded
            elif strength in (None, 1.):
                assert len(recorded) == 1 and recorded[0] is schedule
            else:
                assert len(recorded) == 1 and torch.equal(recorded[0], schedule[2:])


def test_paste_feather_reuses_sampled_clips():
    sampled, encoded, received = [], [], defaultdict(list)

    class DialogueSource(Source):
        RETURN_TYPES = Source.RETURN_TYPES + ("AUDIO", "VAE", "LATENT")

        def load(self):
            latent = torch.ones(1, 32, 2, 12)

            def encode(wave):
                encoded.append(wave.shape)
                return latent

            audio = {"waveform": torch.zeros(1, 2, 9334), "sample_rate": 32000}
            av = {"samples": NestedTensor((torch.zeros(1, 24, 2, 2, 2), 2 * latent))}
            return (*super().load(), audio, SimpleNamespace(audio_sample_rate=32000, encode=encode), av)

    class Width:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("FLOAT",)}}

        RETURN_TYPES = ("FLOAT",)
        FUNCTION = "read"

        def read(self, value):
            return (value,)

    def redraw(model, vae, clips, *args, **kwargs):
        item, = clips
        assert item.audio.shape[-1] == 12
        sampled.append((item.seed, float(item.audio.mean())))
        return [(item.pixels + item.area[..., None] * .25).half()]

    settings = dict(prompt="detail", seed=0, denoise=1., refine_size=384, context=2., max_size=480,
                    group_size=0, paste="mask", grow=0., feather=0., temporal_blend=0, image_feather=.05)
    for i, key in enumerate(("images", "masks", "model", "clip", "vae", "sampler", "sigmas", "audio", "audio_vae")):
        settings[key] = ["source", i]
    graph = {
        "source": {"class_type": "DialogueSource", "inputs": {}},
        "region": {"class_type": "Arbor_H3RegionRedraw", "inputs": settings},
        "raw": {"class_type": "ReadResult", "inputs": {"images": ["region", 2], "name": "raw"}},
    }
    server = SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *args: None)
    runner = execution.PromptExecutor(server, cache_type=execution.CacheType.RAM_PRESSURE,
                                      cache_args={"ram": 0, "ram_inactive": 0})

    def submit(prompt_id):
        prompt = with_region_outputs({"prompt": deepcopy(graph)})["prompt"]
        assert "image_feather" not in prompt["region"]["inputs"]
        valid, error, outputs, node_errors = asyncio.run(execution.validate_prompt(prompt_id, prompt, None))
        assert valid and not node_errors, (error, node_errors)
        result = runner.execute(prompt, prompt_id, execute_outputs=outputs)
        assert result.success, result.status_messages
        return next(key for key, node in prompt.items() if node["class_type"] == "Arbor_H3RegionClips")

    types = {cls.define_schema().node_id: cls for cls in (region.H3RegionRedraw, *region.EXECUTION_NODES)}
    types.update(DialogueSource=DialogueSource, ReadResult=image_reader(received), FeatherWidth=Width)
    api, provider = ComfyAPI().caching, RegionClipCache()
    with patch.dict(nodes.NODE_CLASS_MAPPINGS, types), patch.object(region, "redraw_batch", redraw), \
            patch.object(region, "put_back", wraps=region.put_back) as paste:
        asyncio.run(api.register_provider(provider))
        try:
            submit("crop-only")
            paste.assert_not_called()
            assert len(received["raw"]) == 1 and sampled == [(0, 1.)]
            graph["full"] = {"class_type": "ReadResult", "inputs": {"images": ["region", 0], "name": "full"}}
            clips_id = submit("soft")
            with prompt_cache_context("soft"):
                evict_native_outputs(runner, "region", clips_id)

            settings["image_feather"] = 0.
            submit("hard-after-eviction")
            settings["image_feather"] = ["width", 0]
            graph["width"] = {"class_type": "FeatherWidth", "inputs": {"value": .2}}
            submit("linked-width")
            soft, hard, wide = received["full"]
            assert not torch.equal(soft, hard) and not torch.equal(soft, wide)
            assert torch.equal(hard[:, 0], wide[:, 0])
            assert sampled == [(0, 1.)] and len(encoded) == 1 and paste.call_count == 3

            settings["feather"] = .1
            submit("sampling-feather")
            settings["seed"] = 7
            submit("seed")
            assert sampled == [(0, 1.), (0, 1.), (7, 1.)] and len(encoded) == 3
            settings["audio"] = ["source", 9]
            del settings["audio_vae"]
            clips_id = submit("av-latent")
            assert sampled[-1] == (7, 2.) and len(sampled) == 4 and len(encoded) == 3
            provider.clear()
            with prompt_cache_context("av-latent"):
                evict_native_outputs(runner, "region", clips_id)
            settings["image_feather"] = .15
            submit("after-clear")
            assert sampled[-1] == (7, 2.) and len(sampled) == 5
        finally:
            asyncio.run(api.unregister_provider(provider))


def test_rewire_cached_redraw():
    received = defaultdict(list)
    sampled = []

    def fake_h3(model, vae, clips, sampler, sigmas, progress, *, stream):
        clip, = clips
        raw = (clip.pixels + (clip.seed + 1) / 16 + clip.area[..., None] / 8).half()
        sampled.append((clip.seed, clip.pixels.clone(), raw.clone()))
        return [raw]

    settings = dict(prompt="detail", seed=0, denoise=1., refine_size=384, context=2., max_size=480,
                    group_size=0, paste="mask", grow=0., feather=0., temporal_blend=0)
    for i, name in enumerate(("images", "masks", "model", "clip", "vae", "sampler", "sigmas")):
        settings[name] = ["source", i]
    graph = {
        "source": {"class_type": "RewireTestSource", "inputs": {}},
        "region": {"class_type": "Arbor_H3RegionRedraw", "inputs": settings},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["region", 0], "filename_prefix": "full"}},
    }
    server = SimpleNamespace(client_id=None, last_node_id=None, send_sync=lambda *args: None, on_prompt_handlers=[])
    server.add_on_prompt_handler = server.on_prompt_handlers.append
    runner = execution.PromptExecutor(server, cache_type=execution.CacheType.RAM_PRESSURE,
                                      cache_args={"ram": 0, "ram_inactive": 0})
    provider = RegionClipCache()
    recovered = []
    lookup = provider.on_lookup

    async def record_lookup(context):
        result = await lookup(context)
        if result is not None:
            recovered.append((context.class_type, context.cache_key_hash))
        return result

    def submit(prompt_id, targets=None):
        payload = {"prompt": deepcopy(graph)}
        if targets is not None:
            payload["partial_execution_targets"] = targets
        for handler in server.on_prompt_handlers:
            payload = handler(payload)
        prompt = payload["prompt"]
        clip_ids = {key for key, node in prompt.items() if node["class_type"] == "Arbor_H3RegionClips"}
        assert len(clip_ids) == 1
        valid, error, outputs, node_errors = asyncio.run(execution.validate_prompt(prompt_id, prompt, targets))
        assert valid and not node_errors, (error, node_errors)
        run = runner.execute(prompt, prompt_id, execute_outputs=outputs)
        assert run.success, run.status_messages
        return next(iter(clip_ids))

    types = {cls.define_schema().node_id: cls for cls in
             (region.H3RegionRedraw, region.H3RegionRun, region.H3RegionClips, region.H3RegionVideo)}
    types.update(RewireTestSource=Source, RewireTestRead=image_reader(received))
    with TemporaryDirectory() as directory, patch.object(folder_paths, "get_output_directory", return_value=directory), \
         patch.dict(nodes.NODE_CLASS_MAPPINGS, types), patch.object(PromptServer, "instance", server, create=True), \
         patch.object(region, "redraw_batch", fake_h3), patch.object(provider, "on_lookup", record_lookup):
        register()
        api = ComfyAPI().caching
        asyncio.run(api.register_provider(provider))
        try:
            clips_id = submit("finished-only")
            saved = set(Path(directory).glob("full_*.png"))
            assert len(saved) == 7 and len(sampled) == 1
            with prompt_cache_context("finished-only"):
                evict_native_outputs(runner, "region", clips_id)

            graph["refined"] = {"class_type": "RewireTestRead", "inputs": {"images": ["region", 2], "name": "refined"}}
            submit("new-refined-wire")
            assert recovered and {kind for kind, _ in recovered} == {"Arbor_H3RegionClips"}
            graph["original"] = {"class_type": "RewireTestRead", "inputs": {"images": ["region", 1], "name": "original"}}
            submit("new-original-wire", ["original"])
            submit("repeat-refined", ["refined"])
            submit("repeat-all")

            assert len(sampled) == 1, "connecting the other outputs resampled an unchanged region"
            assert set(Path(directory).glob("full_*.png")) == saved, "connecting clips wrote the finished frames again"
            for i, name in enumerate(("original", "refined"), 1):
                clip, = received[name]
                assert clip.dtype == torch.float16 and clip.device.type == "cpu"
                assert torch.equal(clip, sampled[0][i]), name

            with prompt_cache_context("repeat-all"):
                evict_native_outputs(runner, clips_id)
            hits = len(recovered)
            del graph["save"], graph["original"]
            graph["refined"]["inputs"]["name"] = "raw_only"
            submit("only-refined-wire")
            assert len(recovered) > hits and len(sampled) == 1
            assert torch.equal(received["raw_only"][0], sampled[0][2])

            settings["seed"] = 1
            submit("changed-seed", ["refined"])
            assert [seed for seed, _, _ in sampled] == [0, 1]
            assert len(received["raw_only"]) == 2 and torch.equal(received["raw_only"][-1], sampled[1][2])
            assert not torch.equal(received["raw_only"][0], received["raw_only"][1])
            assert set(Path(directory).glob("full_*.png")) == saved
        finally:
            asyncio.run(api.unregister_provider(provider))


def test_empty_or_legacy_clip_outputs_do_not_block_the_video():
    class MaskSource(Source):
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"empty": ("BOOLEAN",)}}

        def load(self, empty):
            images, mask, *rest = super().load()
            if empty:
                mask.zero_()
            return (images, mask, *rest)

    class ReadVideoAndReport:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"video": ("IMAGE",), "report": ("STRING",)}}

        RETURN_TYPES = ()
        FUNCTION = "read"
        OUTPUT_NODE = True

        def read(self, video, report):
            seen["video"].append(video)
            seen["report"].append(report)
            return ()

    class ReadCrop:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"crop": ("IMAGE",), "name": ("STRING",)}}

        RETURN_TYPES = ()
        FUNCTION = "read"
        OUTPUT_NODE = True

        def read(self, crop, name):
            seen[name].append(crop)
            return ()

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        clip, = clips
        raw = (clip.pixels + 0.0625 + 0.25 * clip.area[..., None]).half()
        predictions.append(raw.clone())
        return [raw]

    source = Source().load()[0]
    types = {cls.define_schema().node_id: cls for cls in (region.H3RegionRedraw, *region.EXECUTION_NODES)}
    types.update(EdgeSource=MaskSource, EdgeResults=ReadVideoAndReport, EdgeCrop=ReadCrop)
    with patch.dict(nodes.NODE_CLASS_MAPPINGS, types), patch.object(region, "redraw_batch", redraw):
        for case in ("no-mask-wire", "all-zero-mask", "denoise-zero", "legacy-compare-off"):
            seen, predictions, errors = defaultdict(list), [], []

            def send(event, data, *_):
                if event == "execution_error":
                    errors.append(data)

            server = SimpleNamespace(send_sync=send, client_id=None, last_node_id=None)
            runner = execution.PromptExecutor(server, cache_type=execution.CacheType.RAM_PRESSURE,
                                              cache_args={"ram": 0, "ram_inactive": 0})
            settings = dict(prompt="detail", seed=0, denoise=0. if case == "denoise-zero" else 1.,
                            refine_size=384, context=2., max_size=480, group_size=0, paste="mask",
                            grow=0., feather=0., temporal_blend=0)
            for i, name in enumerate(("images", "masks", "model", "clip", "vae", "sampler", "sigmas")):
                if name != "masks" or case != "no-mask-wire":
                    settings[name] = ["source", i]
            if case == "legacy-compare-off":
                settings["compare"] = False
            graph = {
                "source": {"class_type": "EdgeSource", "inputs": {"empty": case == "all-zero-mask"}},
                "region": {"class_type": "Arbor_H3RegionRedraw", "inputs": settings},
                "results": {"class_type": "EdgeResults", "inputs": {"video": ["region", 0], "report": ["region", 2]}},
                "original": {"class_type": "EdgeCrop", "inputs": {"crop": ["region", 1], "name": "original"}},
                "refined": {"class_type": "EdgeCrop", "inputs": {"crop": ["region", 3], "name": "refined"}},
            }
            prompt = with_region_outputs({"prompt": graph})["prompt"]
            valid, error, outputs, node_errors = asyncio.run(execution.validate_prompt(case, prompt, None))
            assert valid and not node_errors, (case, error, node_errors)
            run = runner.execute(prompt, case, execute_outputs=outputs)
            assert run.success, (case, run.status_messages)
            result, = seen["video"]
            report, = seen["report"]
            assert result.shape == source.shape and result.dtype == source.dtype
            clip_id, = [k for k, n in prompt.items() if n["class_type"] == "Arbor_H3RegionClips"]
            with prompt_cache_context(run.prompt_id):
                ready, originals, reports, refined = runner.caches.outputs.get_local(clip_id).outputs
            assert len(ready) == 1 and not isinstance(ready[0], ExecutionBlocker)
            assert reports == [report] and not seen["original"]
            assert len(originals) == 1 and isinstance(originals[0], ExecutionBlocker)
            if case == "legacy-compare-off":
                assert "turn compare on" in originals[0].message and "crop 1" in report
                assert [e["node_id"] for e in errors] == ["original"]
                assert len(predictions) == len(seen["refined"]) == 1
                assert torch.equal(seen["refined"][0], predictions[0]) and torch.equal(refined[0], predictions[0])
                assert not torch.equal(result, source)
            else:
                assert torch.equal(result, source) and not predictions and not seen["refined"] and not errors
                assert originals[0].message is None and len(refined) == 1
                assert isinstance(refined[0], ExecutionBlocker) and refined[0].message is None
                if case == "denoise-zero":
                    assert "denoise 0 leaves everything as it was" in report
                else:
                    assert report == "nothing in the masks"


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_full_schedule_and_legacy_strengths()
    test_paste_feather_reuses_sampled_clips()
    test_rewire_cached_redraw()
    test_empty_or_legacy_clip_outputs_do_not_block_the_video()
    print("Region Redraw output rewiring: OK")
