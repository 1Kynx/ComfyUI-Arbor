"""CPU regression for long Region Redraw tracks. Run with embedded python and the ComfyUI path as argument."""

import sys
from contextlib import nullcontext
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
from comfy_execution.graph_utils import ExecutionBlocker


def crop_for(length, subject=0):
    frames = list(range(length))
    box = (0., 0., 16., 16.)
    run = region.Run(dict.fromkeys(frames, box), subject=subject)
    return region.Crop([run], frames, dict.fromkeys(frames, box), (16, 16))


def test_tight_context_preserves_existing_crop_sizes():
    for node in (region.H3RegionRedraw, region.H3RegionRun):
        context = next(i for i in node.define_schema().inputs if i.id == "context")
        assert (context.min, context.max, context.step, context.default) == (1.0, 6.0, 0.1, 2.5)

    subject = region.Run(dict.fromkeys(range(8), (200, 200, 300, 300)), subject=1)
    # At 1.0 the only extra space is one source pixel per edge for blending.
    for context, side in ((1.0, 102), (1.1, 110), (1.2, 120), (2.5, 250)):
        _, positions, _ = region.crop_window([subject], 600, 900, size=768, context=context, grow=0, feather=0)
        assert positions[0][2:] == (side, side)


def test_subject_at_max_size_respects_shot_cuts():
    for node in (region.H3RegionRedraw, region.H3RegionRun):
        limit = next(i for i in node.define_schema().inputs if i.id == "max_size")
        assert (limit.min, limit.max, limit.step, limit.default) == (16, 2048, 8, 480)

    # A continuous mask spans the full 2048-pixel source width in every shot.
    mask = torch.ones(30, 32, 64)
    for shots, expected in (([0], [(0, 29)]), ([0, 10, 20], [(0, 9), (10, 19), (20, 29)])):
        chosen, _, _ = region.select_regions({1: mask}, None, 1024, 2048, shots, max_size=2048)
        assert [(r.first, r.last) for r in chosen] == expected


def test_window_schedule():
    limit = region.MAX_FRAMES
    for length in (1, 242, 243, 244, 293, 294, limit + 1, 2 * limit - 1, 2 * limit, 2 * limit + 1, 2048):
        crop = crop_for(length)
        for blend in (0, 1, 8, 32):
            spans = region.redraw_spans(crop, blend)
            assert spans[0][0] == 0
            previous_end = 0
            previous_hold = 0
            for start, count, hold in spans:
                assert 0 < count <= limit
                assert start == previous_end - previous_hold
                assert count > previous_hold + hold
                previous_end, previous_hold = start + count, hold
            assert previous_end == length and previous_hold == 0
            assert region.redraw_spans(crop_for(length, subject=1), blend) == spans
            if length <= limit:
                assert spans == [(0, length, 0)]
    crop = crop_for(294)
    crop.group[0].blend = [1.0] * 291 + [0.8, 0.4, 0.1]
    report = region.paste_report(crop, 8)
    assert "partial paste, source frames: 291-293" in report
    assert "overlaps" not in report
    longer = crop_for(limit + 8)
    start, _, _ = region.redraw_spans(longer, 8)[1]
    assert f"overlaps, source frames: {start}-{start + 7}" in region.paste_report(longer, 8)


def test_same_frame_join():
    # A changing source makes it detectable if pixels from neighbouring times are accidentally mixed.
    n = region.MAX_FRAMES + 8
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


def test_deferred_multi_batch_composite():
    from tempfile import TemporaryDirectory
    from arbor.region_spill import RegionSpill

    source = torch.full((2, 16, 16, 3), 0.25)
    def execute(storage):
        crops = [crop_for(len(source)) for _ in range(25)]
        for n, crop in enumerate(crops):
            crop.number = n
            crop.weights = torch.zeros((len(source), 16, 16), dtype=torch.uint8)
            crop.weights[:, 4:12, 4:12] = 128
        events, originals, refined = [], {}, {}

        def redraw(jobs):
            events.append(("sample", len(jobs)))
            for job in jobs:
                assert torch.equal(job.pixels, source.half())
                events.append(("decode", job.crop.number))
                yield (job.pixels + job.area[..., None] * ((job.crop.number + 1) / 128)).half()

        def move(old, new, areas, **kwargs):
            events.append(("paste", None))
            return new.float(), 0.

        with patch.object(RegionSpill, "for_images", return_value=storage), patch.object(region, "align", move):
            out, _ = region.refine(source, crops, redraw, copy_output=True, temporal_blend=8,
                                   original_clips=originals, refined_clips=refined,
                                   after_decode=lambda: events.append(("finished", None)))
        return out, originals, refined, events

    reference, *rest = execute(None)
    with TemporaryDirectory() as folder:
        actual, originals, refined, events = execute(RegionSpill(folder, source.nbytes))
        assert torch.equal(reference, actual) and torch.all(source == 0.25)
        assert all(torch.equal(originals[i], rest[0][i]) and torch.equal(refined[i], rest[1][i]) for i in range(25))
        assert [v for k, v in events if k == "sample"] == [24, 1]
        assert events.index(("decode", 24)) < events.index(("finished", None)) < events.index(("paste", None))
        del actual, originals, refined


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
             patch.object(region, "align", lambda original, new, areas, **kw: (new, 0.0)):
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
        _, originals, refinements, report = region.H3RegionRedraw.execute(
            None, None, clip, images, None, torch.tensor([1., 0.]), 1., "p", 17, 96, 1.5, 480, 0, "mask",
            0., 0., masks=mask, min_frames=0).result
    assert seeds == {5: 17, 7: 18}
    assert [len(p) for p in originals] == [len(p) for p in refinements] == [7, 5]
    assert "crop 1: regions [1], frames 0-6" in report and "crop 2: regions [2], frames 12-16" in report


def test_raw_outputs_are_cached_together():
    images = torch.full((9, 48, 64, 3), 0.25)
    mask = torch.zeros(images.shape[:3])
    mask[:, 12:28, 20:36] = 1
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
    baseline = None
    samples = []

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        job, = clips
        raw = job.pixels.float() + 0.0625 + 0.375 * job.area[..., None]
        samples.append((job.pixels.clone(), raw.half()))
        return [raw]

    for saved_inputs in ({}, {"_clip_outputs": 0}, {"_clip_outputs": 1}, {"_clip_outputs": 2}):
        samples.clear()
        with patch.object(region, "redraw_batch", redraw), patch.object(region, "windows", wraps=region.windows) as cut, \
             patch.object(region, "before_after", side_effect=AssertionError("split outputs must never build a mosaic")):
            result, originals, refinements, _ = region.H3RegionRedraw.execute(
                None, None, clip, images, None, torch.tensor([1., 0.]), 1., "p", 0, 64, 2., 480, 0,
                "mask", 0., 0., masks=mask, **saved_inputs).result
        assert len(samples) == 1 and cut.call_count == 1 and cut.call_args.args[0] is images
        assert torch.equal(result[:, 0], images[:, 0]) and torch.any(result != images)
        if baseline is None:
            baseline = result
        assert torch.equal(result, baseline)
        for (item,), expected in zip((originals, refinements), samples[0]):
            assert item.device.type == "cpu" and item.dtype == torch.float16 and torch.equal(item, expected)
    assert torch.all(images == 0.25)

    # Historical API calls use slot 1 for a mosaic or blocker. The new slot still carries the raw prediction.
    for compare in (True, False):
        with patch.object(region, "redraw_batch", redraw):
            _, old_port, (refined,), _ = region.H3RegionRedraw.execute(
                None, None, clip, images, None, torch.tensor([1., 0.]), 1., "p", 0, 64, 2., 480, 0,
                "mask", 0., 0., masks=mask, compare=compare, _clip_outputs=0).result
        assert torch.equal(refined, samples[-1][1])
        if compare:
            mosaic, = old_port
            assert mosaic.shape == (9, 132, 64, 3)
            assert torch.equal(mosaic[:, :64].half(), samples[-1][0])
        else:
            assert isinstance(old_port, ExecutionBlocker) and "turn compare on" in old_port.message


def test_single_window_reuses_only_its_own_frames():
    pixels = torch.rand((9, 16, 16, 3), dtype=torch.float16)
    crop = crop_for(len(pixels))
    job = region.Job(crop, 0, pixels, torch.ones(pixels.shape[:3], dtype=torch.bool))
    clips = {}
    region.store_clip(clips, job, pixels, 0)
    assert clips[0].data_ptr() == pixels.data_ptr()
    with_anchors = torch.cat((pixels[:2], pixels, pixels[-1:]))
    region.store_clip(clips, job, with_anchors[2:-1], 0)
    assert torch.equal(clips[0], pixels) and clips[0].untyped_storage().nbytes() == pixels.nbytes


def test_subject_window_alignment_limits():
    count, side = 19, 64
    source = torch.rand(count, side, side, 3)
    decoded = source.roll(1, dims=2)
    mask = torch.ones(count, side, side, dtype=torch.bool)
    job = SimpleNamespace(start=0, crop=crop_for(count, subject=1))
    # Set batches of two so that an abrupt change can occur between fitting batches.
    def fit_sequence(moves):
        cursor = 0
        def fit(b, a, area):
            nonlocal cursor
            n = len(b)
            p = torch.zeros(n, 3)
            p[:, 1] = torch.as_tensor(moves[cursor:cursor+n])
            cursor += n
            return p, torch.full((n, 2), side / 2), None, torch.ones(n), torch.ones(n, dtype=torch.bool)
        return patch.object(region, "_fit_alignment", side_effect=fit)

    with patch.object(region, "at_once", return_value=2):
        for moves, batches in (([.2] * 17 + [3., 0.], 9), ([.6] * 4 + [-.6] * 15, 3)):
            with fit_sequence(moves) as fit, patch.object(region, "_align_frames", side_effect=AssertionError("unsafe warp")):
                result, largest = region.align.__wrapped__(source, decoded, [mask], device="cpu", subject_job=job)
                assert result is decoded and largest == 0
                assert fit.call_count == batches
        with fit_sequence([.4]*count):
            plan = region._subject_alignment(source, decoded, mask, job, "cpu")
            assert torch.allclose(plan[:,1], torch.full((count,), .4))
        job.start = 6
        job.crop = crop_for(50, subject=1)
        with fit_sequence([.4]*count):
            plan = region._subject_alignment(source, decoded, mask, job, "cpu")
            assert plan[0,1] == plan[-1,1] == 0
            assert torch.allclose(plan[8:11,1], torch.full((3,), .4))
            assert torch.all(plan[:8,1]<plan[1:9,1]) and torch.equal(plan[:,1],plan.flip(0)[:,1])


def test_alignment_dilation_matches_native_pool():
    before = torch.rand((3, 1, 32, 48), generator=torch.Generator().manual_seed(648))
    after = before.roll(1, dims=3)
    mask = torch.zeros((3, 32, 48), dtype=torch.bool)
    mask[1, 0, -1] = True
    mask[2, 7:21, 10:28] = True
    native_pool = torch.nn.functional.max_pool2d
    with patch.object(region, "_dilate", side_effect=lambda x, k, **_: native_pool(x, k, 1, k // 2)):
        expected = region._fit_alignment(before, after, mask)
    with patch.object(region, "_dilate", wraps=region._dilate) as dilate:
        actual = region._fit_alignment(before, after, mask)
        dilate.assert_called_once()
    assert all(torch.equal(x, y) for x, y in zip(actual, expected))

    soft = mask.float() * .6
    soft[0, 3, 2] = float("nan")
    with patch.object(region, "_dilate", side_effect=AssertionError("soft mask needs native max pooling")):
        _, _, weight, _, _ = region._fit_alignment(before, after, soft)
    expected_weight = region._gaussian(native_pool(soft[:, None], 9, 1, 4), 48 * .02)
    torch.testing.assert_close(weight, expected_weight, rtol=0, atol=0, equal_nan=True)


def test_automatic_geometry_ignores_saved_switch():
    source = torch.full((8, 48, 64, 3), 0.25)
    mask = torch.zeros(source.shape[:3])
    mask[:, 12:28, 22:38] = 1
    clip = SimpleNamespace(tokenize=str, encode_from_tokens_scheduled=lambda prompt: [prompt])
    subject = {"subject_masks": {"subject_mask_1": mask}}
    for node in (region.H3RegionRedraw, region.H3RegionRun):
        assert all(w.id != "subject_align" for w in node.define_schema().inputs)
    for inputs in (subject, {**subject, "subject_align": True}, {**subject, "subject_align": False},
                   {"masks": mask, "subject_align": False}):
        samples = []

        def fake_h3(model, vae, items, sampler, sigmas, progress, *, stream):
            item, = items
            raw = (item.pixels + item.area[..., None] * 0.125).half()
            samples.append(raw.clone())
            return [raw]

        def fake_align(before, after, areas, **kwargs):
            return after.float() + areas[0][..., None] * 0.25, 1.

        kwargs = dict(model=None, vae=None, clip=clip, images=source, sampler=None, sigmas=torch.tensor([1., 0.]),
                      denoise=1., prompt="p", seed=0, refine_size=96, context=1.5, max_size=480, group_size=0,
                      paste="mask", grow=0., feather=0., **inputs)
        for node in (region.H3RegionRedraw, region.H3RegionRun):
            with patch.object(region, "redraw_batch", fake_h3), patch.object(region, "align", side_effect=fake_align) as align:
                outputs = node.execute(**kwargs).result
            result = outputs[0]
            refined, = outputs[2] if node is region.H3RegionRedraw else outputs[1][2]
            assert align.call_count == 1
            assert ("subject_job" in align.call_args.kwargs) == ("subject_masks" in inputs)
            assert torch.equal(refined, samples[-1])
            assert torch.allclose(result[:, 20, 30], torch.full_like(result[:, 20, 30], 0.625))
            assert torch.equal(result[~mask.bool()], source[~mask.bool()])


def test_subject_keeps_stationary_geometry_under_changing_light():
    n, side = 8, 96
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    texture = .50 + .08 * (x / 3).sin() + .10 * (y / 5 + x / 8).cos() + .12 * (x / 11 + y / 9).sin()
    before = texture[None, :, :, None].expand(n, side, side, 3).contiguous()
    mask = torch.zeros(n, side, side, dtype=torch.bool)
    mask[:, 16:80, 16:80] = True
    gain = torch.sin(torch.arange(n) * torch.pi / 4)[:, None, None, None]
    light = torch.exp(-((x - 40) / 70).square() - ((y - 50) / 70).square())[None, :, :, None]
    after = before * (1 + .1 * gain) + light * gain * .04
    job = SimpleNamespace(start=0, crop=crop_for(n, subject=1))
    packed = region.PackedMask.empty(mask.shape)
    packed.write(0, mask)
    with patch.object(region, "_fit_alignment", side_effect=AssertionError("stable geometry was fitted")):
        result, moved = region.align.__wrapped__(before, after, [packed], device="cpu", subject_job=job)
        ordinary, ordinary_shift = region.align.__wrapped__(before, after, [packed], device="cpu")
    assert result is after and moved == 0.
    assert ordinary is after and ordinary_shift == 0.
    # The last frame introduces real drift. It must cause the *whole* window to use the existing fitter.
    shift = torch.tensor([[0., .65, 0.]])
    centre = torch.tensor([[side / 2, side / 2]])
    after[-1:] = region._warped(before[-1:].movedim(-1, 1), shift, centre, "bicubic").movedim(1, -1)
    with patch.object(region, "at_once", return_value=2):
        fits = region._subject_alignment(before, after, packed, job, "cpu")
    assert fits is not None and abs(float(fits[-1, 1]) + .65) < .15


def test_shared_crop_checks_each_region_independently():
    side, n = 128, 5
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    gray = .5 + .11 * (x / 3).sin() + .12 * (y / 4 + x / 8).cos()
    source = gray[None, :, :, None].expand(n, side, side, 3).contiguous()
    large = torch.zeros(n, side, side, dtype=torch.bool)
    small = torch.zeros_like(large)
    large[:, 0:100, 0:72] = True
    small[:, 44:64, 96:116] = True
    generated = source.clone()
    generated[-1, 36:72, 88:124] = source[-1, 36:72, 89:125]
    with patch.object(region, "at_once", return_value=2):
        assert not region._structure_changed(source, generated, [large], "cpu", 2)
        assert region._structure_changed(source, generated, [large, small], "cpu", 2)
        result, moved = region.align.__wrapped__(source, generated, [large, small], device="cpu")
    assert moved > .5 and result is not generated


def test_raw_subject_output_across_overlapping_windows():
    frames = (torch.arange(26) % 4).float().view(-1, 1, 1, 1) / 32 + 0.25
    images = frames.expand(-1, 32, 32, 3).clone()
    mask = torch.zeros(images.shape[:3])
    mask[:, 8:24, 8:24] = 1
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
    windows = []

    def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
        result = []
        for job in clips:
            value = 0.125 if not windows else 0.375
            raw = (job.pixels + 0.0625 + value * job.area[..., None]).half()
            windows.append((job.pixels.clone(), raw.clone()))
            result.append(raw)
        return result

    # Both paths keep the original decoded windows, including when an unaligned overlap is blended in place.
    schedule = region.redraw_spans
    for reject in (False, True):
        windows.clear()
        guard = patch.object(region, "_subject_alignment", return_value=None) if reject else nullcontext()
        with guard, patch.object(region, "MAX_FRAMES", 17), patch.object(region, "redraw_spans", lambda crop, *a: schedule(crop, 5)), \
             patch.object(region, "redraw_batch", redraw):
            result, (original,), (refined,), _ = region.H3RegionRedraw.execute(
                None, None, clip, images, None, torch.tensor([1., 0.]), 1., "p", 0, 32, 2., 480, 0,
                "mask", 0., 0., subject_masks={"subject_mask_1": mask}).result
        assert len(windows) == 2 and result.shape == images.shape
        for side, actual in enumerate((original, refined)):
            assert torch.equal(actual, torch.cat((windows[0][side][:-5], windows[1][side])))


def test_reference_subject_long_join():
    n = region.MAX_FRAMES + 51
    source = torch.full((n, 16, 16, 3), 0.375)
    crop = crop_for(n, subject=1)
    crop.weights = torch.zeros((n, 16, 16), dtype=torch.uint8)
    crop.weights[:, 4:12, 4:12] = 255
    first, second = region.redraw_spans(crop, 8)
    join, overlap = second[0], first[2]
    assert first[1] == join + overlap and overlap == 8

    def redraw(jobs):
        job, = jobs
        delta, tint = (0.140625, 0.078125) if job.start == 0 else (0.40625, -0.0390625)
        return [(job.pixels.float() + tint + job.area[..., None] * delta).half()]

    with patch.object(region, "CHUNK", 1), patch.object(region, "output_frames", lambda x: x.clone()), \
         patch.object(region, "_subject_alignment", return_value=None):
        output, _ = region.refine(source, [crop], redraw, copy_output=True, temporal_blend=8)

    # The reference replacement stays at full strength for the whole shot. Only the same-frame predictions mix.
    applied = output[:, 8, 8, 0]
    assert torch.all(applied[:join] == 0.515625) and torch.all(applied[join + overlap:] == 0.78125)
    t = torch.arange(1, 9) / 9
    weight = t.square() * (3 - 2 * t)
    # The second window's uncorrected predictions include -0.0390625 of tint. Quantize once in its colour space.
    expected = ((0.515625 - 0.0390625) + (0.78125 - 0.515625) * weight).half().float() + 0.0390625
    assert torch.equal(applied[join:join + overlap], expected)
    assert torch.equal(output[:, 0], source[:, 0])


def test_spilled_subject_keeps_raw_overlapping_windows():
    from tempfile import TemporaryDirectory
    from arbor.region_spill import RegionSpill
    with TemporaryDirectory() as folder, patch.object(RegionSpill, "for_images", return_value=RegionSpill(folder, 0)):
        test_raw_subject_output_across_overlapping_windows()
        test_raw_ordinary_output_when_static_windows_overlap()


def test_paste_reuses_only_unchanged_transition_weights():
    crop = crop_for(5)
    crop.group[0].blend = [1., 1., .5, 1., 1.]
    w = torch.full((5, 16, 16), 180, dtype=torch.uint8)
    crop.weights = region.BlendWeights(w.shape)
    crop.weights.append(w)
    rgb = torch.full((5, 16, 16, 3), .25)
    for shared in (False, True):
        if shared:
            crop.group.append(region.Run(crop.pos, blend=crop.group[0].blend))
            crop.paste_weights = region.group_blend_weights(crop, [crop.weights, crop.weights])
        out = rgb.clone()
        with patch.object(region, "AT_ONCE", 16 * 16), patch.object(region, "_blend", wraps=region._blend) as blend:
            region.paste_crop(out, crop, rgb + .2, 0, torch.zeros(3))
        sampled_twice = [call.kwargs["spatial_weight"] is not None for call in blend.call_args_list]
        assert sampled_twice == [False, False, True, False, False]
        assert out[2].mean() < out[0].mean() and torch.equal(out[0], out[-1])


def test_raw_ordinary_output_when_static_windows_overlap():
    n=20
    frames=torch.full((n,32,32,3), .25)
    mask=torch.zeros(frames.shape[:3])
    mask[:,8:24,8:24]=1.
    clip=SimpleNamespace(tokenize=str, encode_from_tokens_scheduled=lambda p:[p])
    windows=[]
    def redraw(_model,_vae,jobs,*args,**kwargs):
        out=[]
        for j in jobs:
            pixels=(j.pixels + (.0625 if not windows else -.03125)).half()
            windows.append(pixels.clone())
            out.append(pixels)
        return out
    spans=region.redraw_spans
    with patch.object(region, "MAX_FRAMES", 17), patch.object(region, "redraw_spans", lambda c,*a: spans(c,5)), \
         patch.object(region, "redraw_batch", redraw), patch.object(region, "_fit_alignment", side_effect=AssertionError("static")):
        out, _, (raw,), _=region.H3RegionRedraw.execute(
            None,None,clip,frames,None,torch.tensor([1.,0.]),1.,"p",0,32,2.,480,0,"mask",0.,0.,masks=mask).result
    assert len(windows)==2
    cut=n-len(windows[1])
    assert torch.equal(raw,torch.cat([windows[0][:cut],windows[1]]))
    assert torch.equal(out[~mask.bool()],frames[~mask.bool()])
    assert torch.allclose(out,frames,rtol=0,atol=1e-6)  # bicubic grid sampling of the uniform patch


def test_node_window_schedule_without_a_size_crossing():
    clip = SimpleNamespace(tokenize=lambda p: p, encode_from_tokens_scheduled=lambda p: [p])
    codec = SimpleNamespace(clip_length=17, tokens_chunk_size=5, vae_ratio_t=4, frame_pre_padding=3)
    vae = SimpleNamespace(first_stage_model=codec)
    for n, expected in ((243, [243]), (294, [294]), (362, [362]), (363, [186, 181])):
        source = torch.full((n, 24, 24, 3), 0.25)
        mask = torch.zeros(source.shape[:3])
        mask[:, 4:18, 4:18] = 1
        for inputs, transition in (({"masks": mask}, 0),
                                   ({"subject_masks": {"subject_mask_1": mask},
                                     "subject_references": {"subject_reference_1": source[:1],
                                                            "subject_reference_2": source[:1]}}, 8)):
            lengths = []
            def redraw(model, vae, clips, sampler, sigmas, progress, *, stream):
                lengths.extend(len(item.pixels) for item in clips)
                assert all(not item.temporal for item in clips)
                return [item.pixels for item in clips]
            with patch.object(region, "redraw_batch", redraw), patch.object(region, "reference_cond", return_value=["ref"]), \
                 patch.object(region, "_prepare_reference", wraps=region._prepare_reference) as prepare, \
                 patch.object(region.log, "info") as log:
                result = region.H3RegionRedraw.execute(None, vae, clip, source, None, torch.tensor([1., 0.]),
                                                       1., "p", 0, 32, 2., 128, 0, "mask", 0., 0.,
                                                       temporal_blend=transition, **inputs).result
            assert prepare.call_count == int("subject_references" in inputs)
            assert lengths == expected
            finished, (original,), (refined,), _ = result
            assert len(finished) == len(original) == len(refined) == n
            windows = [call.args[-2:] for call in log.call_args_list if "sampling source frames" in call.args[0]]
            assert windows == ([(0, 185), (182, 362)] if n == 363 else [])
            if n == 363:
                assert "overlaps, source frames: 182-185" in result[3]


def test_transition_context_obeys_window_budget():
    for count, anchors in ((358, 4), (361, 1), (362, 0)):
        frames = list(range(4, 4 + count))
        source = torch.zeros((count + 8, 16, 16, 3))
        boxes = dict.fromkeys(frames, (0., 0., 16., 16.))
        gains = [0.5] + [1.] * (count - 2) + [0.5]
        crop = region.Crop([region.Run(boxes, subject=1, blend=gains)], frames, boxes, (16, 16),
                           native_transition=True)
        area = torch.ones((count, 16, 16), dtype=torch.bool)
        job = region.Job(crop, 0, source[4:4 + count].half(), area)
        clip, before = region.boundary_clip(job, source, [0], 8, [], 0)
        assert len(clip.pixels) == count + anchors and len(job.pixels) == count
        assert clip.temporal[0][1][before:before + count] == gains
        assert torch.equal(clip.area[before:before + count], area)
        assert clip.area.sum() == area.sum()


if __name__ == "__main__":
    test_tight_context_preserves_existing_crop_sizes()
    test_subject_at_max_size_respects_shot_cuts()
    test_window_schedule()
    test_same_frame_join()
    test_later_crop_reads_source()
    test_deferred_multi_batch_composite()
    test_compare_uses_pasted_pixels()
    test_mask_paste_respects_each_source_frame()
    test_previews_and_report_follow_source_time()
    test_raw_outputs_are_cached_together()
    test_single_window_reuses_only_its_own_frames()
    test_automatic_geometry_ignores_saved_switch()
    test_subject_keeps_stationary_geometry_under_changing_light()
    test_shared_crop_checks_each_region_independently()
    test_subject_window_alignment_limits()
    test_alignment_dilation_matches_native_pool()
    test_raw_subject_output_across_overlapping_windows()
    test_raw_ordinary_output_when_static_windows_overlap()
    test_spilled_subject_keeps_raw_overlapping_windows()
    test_paste_reuses_only_unchanged_transition_weights()
    test_reference_subject_long_join()
    test_node_window_schedule_without_a_size_crossing()
    test_transition_context_obeys_window_budget()
    print("Region Redraw long-window overlap: OK")
