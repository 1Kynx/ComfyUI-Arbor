"""CPU regression for a single native SAM3 Track to Mask link into Region Redraw."""

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()

from arbor import nodes_region as region
from arbor.region_sam_prompt import with_sam_tracks
from comfy.ldm.sam3.tracker import pack_masks
from comfy_extras.nodes_sam3 import SAM3_TrackToMask


def prompt(indices="5,9", group=0, source=("6", 0)):
    return {
        "prompt": {
            "1": {"class_type": "Arbor_H3RegionRedraw", "inputs": {"masks": list(source), "group_size": group}},
            "4": {"class_type": "SAM3_VideoTrack", "inputs": {}},
            "6": {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": ["4", 0], "object_indices": indices}},
            "7": {"class_type": "GrowMask", "inputs": {"mask": ["6", 0]}},
            "8": {"class_type": "PrimitiveString", "inputs": {}},
            "9": {"class_type": "PrimitiveInt", "inputs": {}},
        },
        "extra_data": {"extra_pnginfo": {"workflow": {"links": [[31, 6, 0, 1, 4, "MASK"]]}}},
    }


def test_prompt_routing():
    for indices in ("5,9", "9, 9,invalid,5", "", "  ", ["8", 0]):
        for group in (0, ["9", 0]):
            payload = prompt(indices, group)
            expected = deepcopy(payload)
            expected["prompt"]["1"]["inputs"].update(_sam3_track=["4", 0], _sam3_indices=indices)
            enriched = with_sam_tracks(payload)
            assert enriched == expected
            assert with_sam_tracks(enriched) == expected
            assert payload == prompt(indices, group)

    for payload in (prompt("5"), prompt("05,5"), prompt("-1,foo"), prompt(group=128),
                    prompt(source=("7", 0)), prompt(source=("6", 1))):
        expected = deepcopy(payload)
        assert with_sam_tracks(payload) == expected
        # A resubmission may carry stale hidden links from a previous run.
        payload["prompt"]["1"]["inputs"].update(_sam3_track=["4", 0], _sam3_indices="5,9")
        assert with_sam_tracks(payload) == expected

    payload = prompt()
    del payload["prompt"]["6"]["inputs"]["track_data"]
    expected = deepcopy(payload)
    assert with_sam_tracks(payload) == expected


def track():
    # The hands touch, separate, then touch again. ID 9 enters after the first frame,
    # and oversized ID 0 checks that the ordinary region-size filter still applies.
    positions = [22, 22, 22, 25, 29, 33, 37, 37, 35, 32, 28, 25, 22, 22]
    bits = torch.zeros(len(positions), 10, 40, 72, dtype=torch.bool)
    bits[:, 0, 25:38, 8:52] = True
    bits[:, 5, 8:22, 10:24] = True
    for frame, x in enumerate(positions[1:], 1):
        bits[frame, 9, 10:20, x:x + 12] = True
        bits[frame, 9, 13:16, x + 5:x + 8] = False
    return {"packed_masks": pack_masks(bits), "orig_size": (77, 137), "n_frames": len(positions)}


def native_mask(data, i):
    return SAM3_TrackToMask.execute(data, str(i)).result[0] > 0.5


def test_lazy_mask_dependency():
    import nodes
    from comfy_execution.graph import DynamicPrompt, TopologicalSort

    data = track()
    # Both widgets arrive by link. Comfy must resolve their dependencies before asking
    # for the lazy MASK, otherwise TrackToMask allocates a full float mask unnecessarily.
    graph = with_sam_tracks(prompt(["8", 0], ["9", 0]))["prompt"]
    classes = {"Arbor_H3RegionRedraw": region.H3RegionRedraw, "SAM3_TrackToMask": SAM3_TrackToMask}
    check = region.H3RegionRedraw.check_lazy_status
    frames = range(data["n_frames"])
    with patch.dict(nodes.NODE_CLASS_MAPPINGS, classes):
        schedule = TopologicalSort(DynamicPrompt(graph))
        schedule.add_node("1")
        assert set(schedule.get_ready_nodes()) == {"4", "8", "9"}
        for upstream in ("4", "8", "9"):
            schedule.pop_node(upstream)
        assert schedule.get_ready_nodes() == ["1"]
        assert not check(0, frames, data, "5,9", masks=None)
        assert not check(0, frames, data, "", masks=None)
        for group, selector in ((0, "5,99"), (0, "9,9"), (0, "invalid"), (128, "5,9")):
            assert check(group, frames, data, selector, masks=None) == ["masks"]
        assert check(0, frames, masks=None) == ["masks"]
        assert not check(0, frames)  # only explicit subject masks are wired
        assert not check(0, frames, masks=torch.zeros(1))
        schedule.make_input_strong_link("1", "masks")
        assert "6" in schedule.pendingNodes


def test_masks_and_selection():
    data = track()
    n = data["n_frames"]
    selected = region.sam_object_masks(data, "9, 5,9, 0, invalid, -1, 99", n)
    assert set(selected) == {0, 5, 9}
    assert set(region.sam_object_masks(data, "", n)) == set(range(10))
    assert not region.sam_object_masks(data, "99,foo", n)
    assert not region.sam_object_masks({**data, "packed_masks": None}, "", n)
    for i, mask in selected.items():
        assert torch.equal(mask[1:-2], native_mask(data, i)[1:-2])
    runs, keep, report = region.select_regions({}, None, *data["orig_size"], [0], 45, sam_masks=selected,
                                               temporal_blend=4)
    assert keep is None and len(runs) == 2
    by_id = {run.sam_id: run for run in runs}
    assert set(by_id) == {5, 9} and all(r.subject == 0 for r in runs)
    assert set(by_id[5].boxes) == set(range(n)) and set(by_id[9].boxes) == set(range(1, n))
    assert not by_id[9].blend, "the first detection of a small SAM region must have full strength"
    assert len(region.group_runs(runs, 0)) == 2
    assert all(f"SAM ID {i}" in report for i in (0, 5, 9))
    runs, _, _ = region.select_regions({}, None, *data["orig_size"], [0], 500, sam_masks=selected)
    assert {run.sam_id for run in runs} == {0, 5, 9}
    subject = native_mask(data, 5)
    runs, keep, _ = region.select_regions({1: subject}, None, *data["orig_size"], [0], 45, sam_masks=selected)
    assert torch.equal(keep[:], subject)
    assert {(r.subject, r.sam_id) for r in runs} == {(1, None), (0, 9)}
    # A skipped subject still protects its native SAM mask from the other regions' grown paste.
    oversized = native_mask(data, 0)
    runs, keep, report = region.select_regions({2: oversized}, None, *data["orig_size"], [0], 45, sam_masks=selected)
    assert torch.equal(keep[:], oversized) and {(r.subject, r.sam_id) for r in runs} == {(0, 5), (0, 9)}
    assert "subject 2:" in report and "larger than max_size" in report and "SAM ID 0" not in report


def test_sparse_track_labels():
    from scipy import ndimage

    bits = torch.zeros(8, 40, 72, dtype=torch.bool)
    bits[2:5, :9, :12] = True
    bits[2:5, 10:19, 13:23] = True
    bits[3, -12:, -14:] = True
    track_mask = region.SAMObjectMask(pack_masks(bits), (75, 139))
    native = track_mask[:]
    read = region.SAMObjectMask.__getitem__
    def visible_only(mask, span):
        assert bits[span].any(), "empty tracker planes do not need a full-size resize"
        return read(mask, span)

    with patch.object(region.SAMObjectMask, "__getitem__", visible_only), patch.object(region, "at_once", return_value=1):
        labels, boxes = region.split_regions(track_mask, 75, 139, label_mode="cropped")
    assert sorted(boxes) == [2, 3, 4] and len(boxes[3]) == 2
    for f in boxes:
        mask = native[f].numpy()
        joined = ndimage.binary_dilation(mask, iterations=2)
        expected, _ = ndimage.label(joined, structure=torch.ones(3, 3).numpy())
        expected *= mask
        actual = labels.sample(f, torch.arange(75), torch.arange(139))
        assert torch.equal(actual.int(), torch.from_numpy(expected))


def test_separate_redraw_and_exact_paste():
    data = track()
    masks = {i: native_mask(data, i) for i in (5, 9)}
    assert (masks[5][1] & masks[9][1]).any() and not (masks[5][7] & masks[9][7]).any()
    images = torch.full((data["n_frames"], *data["orig_size"], 3), 0.25)
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
    pasted = {5: set(), 9: set()}
    paste = region.paste_crop

    def check_paste(output, crop, drawn, first, shift):
        run, = crop.group
        support = masks[run.sam_id]
        assert crop.source_mask is not None and torch.equal(crop.source_mask[:], support)
        before = output.clone()
        paste(output, crop, drawn, first, shift)
        changed = (before != output).any(-1)
        assert not changed[~support].any()
        pasted[run.sam_id].update(changed.flatten(1).any(1).nonzero().flatten().tolist())

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        return [job.pixels.float() + (0.25 + job.seed * 0.125) * job.area[..., None] for job in clips]

    with patch.object(region, "redraw_batch", redraw), patch.object(region, "paste_crop", check_paste):
        output, previews, report = region.H3RegionRedraw.execute(
            None, None, clip, images, None, torch.tensor([1., 0.]), 1., "p", 0, 96, 1.5, 45, 0, "mask", 0., 0.12,
            compare=True, temporal_blend=0, _sam3_track=data, _sam3_indices="5,9").result
    assert pasted == {5: set(range(14)), 9: set(range(1, 14))}
    assert [len(preview) for preview in previews] == [14, 13]
    assert all(f"SAM ID {i}" in report for i in (5, 9))
    outside = ~(masks[5] | masks[9])
    assert torch.equal(output[outside], images[outside])


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_prompt_routing()
    test_lazy_mask_dependency()
    test_masks_and_selection()
    test_sparse_track_labels()
    test_separate_redraw_and_exact_paste()
    print("SAM region track tests passed")
