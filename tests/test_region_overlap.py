"""CPU regression for long Region Redraw tracks. Run with embedded python and the ComfyUI path as argument."""

import sys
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


def crop_for(length, subject=0):
    frames = list(range(length))
    box = (0., 0., 16., 16.)
    run = region.Run(dict.fromkeys(frames, box), subject=subject)
    return region.Crop([run], frames, dict.fromkeys(frames, box), (16, 16))


def test_window_schedule():
    for length in (1, 242, 243, 244, 478, 479, 486, 487, 2048):
        crop = crop_for(length)
        for blend in (0, 1, 8, 32):
            spans = region.redraw_spans(crop, blend)
            assert spans[0][0] == 0
            previous_end = 0
            previous_hold = 0
            for start, count, hold in spans:
                assert 0 < count <= 243
                assert start == previous_end - previous_hold
                assert count > previous_hold + hold
                previous_end, previous_hold = start + count, hold
            assert previous_end == length and previous_hold == 0
            assert region.redraw_spans(crop_for(length, subject=1), blend) == spans
    crop = crop_for(294)
    crop.group[0].blend = [1.0] * 291 + [0.8, 0.4, 0.1]
    report = region.paste_report(crop, 8)
    assert "partial paste, source frames: 291-293" in report
    assert "overlaps, source frames: 143-150" in report


def test_same_frame_join():
    # A changing source makes it detectable if pixels from neighbouring times are accidentally mixed.
    n = 251
    frames = (torch.arange(n) % 5).float().view(-1, 1, 1, 1) / 32 + 0.25
    images = frames.expand(-1, 16, 16, 3).clone()
    crop = crop_for(n)
    crop.group[0].blend = [0., 0.25, 0.5, 0.75] + [1.] * (n - 4)
    crop.weights = torch.zeros((n, 16, 16), dtype=torch.uint8)
    crop.weights[:, 4:12, 4:12] = 128  # double-pasting would increase this to 75% in the overlap
    spans = region.redraw_spans(crop, 8)
    assert len(spans) == 2
    join, overlap = spans[1][0], spans[0][2]
    visited = []

    def redraw(jobs):
        result = []
        for job in jobs:
            visited.append((job.start, len(job.pixels)))
            assert torch.equal(job.pixels.float(), images[job.start:job.start + len(job.pixels)])
            delta = 0.125 if job.start == 0 else 0.375
            # The two VAEs' colour drifts differ. The constant background lets drift() measure each exactly.
            tint = 0.0625 if job.start == 0 else -0.03125
            result.append(job.pixels.float() + tint + job.area[..., None] * delta)
        return result

    with patch.object(region, "CHUNK", 1), patch.object(region, "output_frames", lambda x: x.clone()), \
         patch.object(region, "align", lambda original, new, areas: (new, 0.0)):
        output, previews = region.refine(images, [crop], redraw, compare=True, copy_output=True, temporal_blend=8)
    assert visited == [(start, count) for start, count, _ in spans]
    assert len(previews) == 1 and previews[0].shape == (n, 36, 16, 3)
    assert torch.equal(previews[0][:, :16], images)
    assert torch.equal(previews[0][:, 20:], output.half().float())
    assert torch.equal(output[:, 0], images[:, 0])
    expected = torch.full((n,), 0.125)
    t = torch.arange(1, overlap + 1) / (overlap + 1)
    expected[join:join + overlap] += 0.25 * t.square() * (3 - 2 * t)
    expected[join + overlap:] = 0.375
    expected *= torch.tensor(crop.group[0].blend)
    actual = (output - images)[:, 8, 8, 0]
    assert torch.allclose(actual, expected * (128 / 255), atol=1e-6)


def test_later_crop_reads_source():
    # Two nearby face crops may include the same background or face as context, even in different batches.
    source = torch.full((9, 16, 16, 3), 0.25)
    crops = [crop_for(len(source)) for _ in range(2)]
    for number, crop in enumerate(crops):
        crop.number = number
        crop.weights = torch.zeros((len(source), 16, 16), dtype=torch.uint8)
        crop.weights[:, 2:10, 2 + number:10 + number] = 255

    def redraw(jobs):
        assert len(jobs) == 1 and torch.equal(jobs[0].pixels.float(), source)
        return [jobs[0].pixels.float() + 0.125 * jobs[0].area[..., None]]

    with patch.object(region, "CHUNK", 1), patch.object(region, "output_frames", lambda x: x.clone()), \
         patch.object(region, "align", lambda original, new, areas: (new, 0.0)):
        out, preview = region.refine(source, crops, redraw, copy_output=True)
    assert not preview and torch.all(out[:, 5, 5] > source[:, 5, 5])
    assert torch.all(source == 0.25)


def test_compare_uses_pasted_pixels():
    source = torch.full((7, 16, 16, 3), 0.25)

    def redraw(jobs):
        job, = jobs
        return [job.pixels.float() + 0.0625 + 0.5 * job.area[..., None]]

    for subject in (0, 1):
        crop = crop_for(len(source), subject=subject)
        crop.weights = torch.zeros(source.shape[:3], dtype=torch.uint8)
        crop.weights[:, 4:12, 4:12] = 128
        with patch.object(region, "output_frames", lambda x: x.clone()), \
             patch.object(region, "align", lambda original, new, areas: (new, 0.0)):
            output, (preview,) = region.refine(source, [crop], redraw, copy_output=True, compare=True)
        assert torch.equal(output[:, 0], source[:, 0])
        assert torch.all(output[:, 8, 8] > source[:, 8, 8])
        assert torch.equal(preview[:, :16], source)
        assert torch.equal(preview[:, 20:], output.half().float())


def test_mask_paste_respects_each_source_frame():
    source = torch.full((13, 79, 119, 3), 0.25)
    mask = torch.zeros(13, 40, 60)
    for f in range(len(mask)):
        x = 3 + f * 3
        mask[f, 8:23, x:x + 12] = 1
        mask[f, 12:16, x + 5:x + 8] = 0
    mask[6].zero_()
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        return [c.pixels.float() + 0.5 * c.area[..., None] for c in clips]

    selected = torch.nn.functional.interpolate(mask[:, None], size=source.shape[1:3], mode="nearest-exact")[:, 0].bool()
    for feather in (0., 0.12):
        for inputs in ({"masks": mask}, {"subject_masks": {"subject_mask_1": mask}}):
            with patch.object(region, "redraw_batch", redraw):
                output = region.H3RegionRedraw.execute(
                    None, None, clip, source, None, torch.tensor([1., 0.]), 1., "p", 0, 96, 1.5, 480, 0,
                    "mask", 0., feather, temporal_blend=8, **inputs).result[0]
            changed = (output != source).any(-1)
            assert not changed[~selected].any()
            assert changed.flatten(1).any(1).tolist() == [f != 6 for f in range(len(source))]


def test_previews_and_report_follow_source_time():
    images = torch.full((17, 64, 128, 3), 0.25)
    mask = torch.zeros(images.shape[:3])
    mask[:7, 12:36, 12:36] = 1
    mask[12:, 20:30, 100:110] = 1  # smaller, so it is processed first
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
    seeds = {}

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        seeds.update((len(c.pixels), c.seed) for c in clips)
        return [c.pixels for c in clips]

    with patch.object(region, "redraw_batch", redraw):
        _, previews, report = region.H3RegionRedraw.execute(
            None, None, clip, images, None, torch.tensor([1., 0.]), 1., "p", 17, 96, 1.5, 480, 0, "mask",
            0., 0., compare=True, masks=mask).result
    assert seeds == {5: 17, 7: 18}
    assert [len(p) for p in previews] == [7, 5]
    assert "crop 1: regions [1], frames 0-6" in report and "crop 2: regions [2], frames 12-16" in report


def test_reference_subject_long_join():
    n = 294
    source = torch.full((n, 16, 16, 3), 0.375)
    crop = crop_for(n, subject=1)
    crop.weights = torch.zeros((n, 16, 16), dtype=torch.uint8)
    crop.weights[:, 4:12, 4:12] = 255
    assert region.redraw_spans(crop, 8) == [(0, 151, 8), (143, 151, 0)]

    def redraw(jobs):
        job, = jobs
        delta, tint = (0.140625, 0.078125) if job.start == 0 else (0.40625, -0.0390625)
        return [(job.pixels.float() + tint + job.area[..., None] * delta).half()]

    with patch.object(region, "CHUNK", 1), patch.object(region, "output_frames", lambda x: x.clone()), \
         patch.object(region, "align", side_effect=AssertionError("subject replacement must retain its geometry")):
        output, _ = region.refine(source, [crop], redraw, copy_output=True, temporal_blend=8)

    # The reference replacement stays at full strength for the whole shot. Only the same-frame predictions mix.
    applied = output[:, 8, 8, 0]
    assert torch.all(applied[:143] == 0.515625) and torch.all(applied[151:] == 0.78125)
    t = torch.arange(1, 9) / 9
    weight = t.square() * (3 - 2 * t)
    # The second window's uncorrected predictions include -0.0390625 of tint. Quantize once in its colour space.
    expected = ((0.515625 - 0.0390625) + (0.78125 - 0.515625) * weight).half().float() + 0.0390625
    assert torch.equal(applied[143:151], expected)
    assert torch.equal(output[:, 0], source[:, 0])


def test_node_window_schedule_without_a_size_crossing():
    n = 251
    source = torch.full((n, 24, 24, 3), 0.25)
    mask = torch.zeros(source.shape[:3])
    mask[:, 4:18, 4:18] = 1
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
    codec = SimpleNamespace(clip_length=17, tokens_chunk_size=5, vae_ratio_t=4, frame_pre_padding=3)
    vae = SimpleNamespace(first_stage_model=codec)
    for inputs in ({"masks": mask}, {"subject_masks": {"subject_mask_1": mask}}):
        for transition in (0, 8):
            lengths = []
            def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
                lengths.extend(len(item.pixels) for item in clips)
                assert all(not item.temporal for item in clips)
                return [item.pixels for item in clips]
            with patch.object(region, "redraw_batch", redraw):
                region.H3RegionRedraw.execute(None, vae, clip, source, None, torch.tensor([1., 0.]),
                                              1., "p", 0, 32, 2., 128, 0, "mask", 0., 0.,
                                              temporal_blend=transition, **inputs)
            assert lengths == [126, 125], "the size-transition control must not change long-window scheduling"


if __name__ == "__main__":
    test_window_schedule()
    test_same_frame_join()
    test_later_crop_reads_source()
    test_compare_uses_pasted_pixels()
    test_mask_paste_respects_each_source_frame()
    test_previews_and_report_follow_source_time()
    test_reference_subject_long_join()
    test_node_window_schedule_without_a_size_crossing()
    print("Region Redraw long-window overlap: OK")
