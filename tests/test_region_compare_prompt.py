"""Regression tests for Region Redraw clip outputs in submitted ComfyUI prompts."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    sys.path.insert(0, sys.argv.pop(1))

from arbor.region_sam_prompt import register, with_region_outputs, with_sam_tracks


def redraw(**inputs):
    return {"class_type": "Arbor_H3RegionRedraw", "inputs": inputs}


class RegionComparePromptTests(unittest.TestCase):
    def test_paste_feather_reaches_execution_as_a_value_or_link(self):
        for value in (0., .05, .21, .5, ["width", 0]):
            graph = {"r": redraw(images=["source", 0], feather=.05, image_feather=value)}
            routed = with_region_outputs({"prompt": graph})
            self.assertEqual(routed["prompt"]["r"]["inputs"], {"images": ["source", 0], "feather": .05,
                                                              "_defer_paste": True})
            self.assertEqual(routed["prompt"]["r:arbor_video"]["inputs"],
                             {"images": ["source", 0], "image_feather": value, "ready": ["r:arbor_clips", 0]})
            self.assertEqual(graph["r"]["inputs"]["image_feather"], value)
            self.assertIs(with_region_outputs(routed), routed)

    def test_saved_api_edit_uses_the_same_input_for_redraw_and_paste(self):
        saved = with_region_outputs({"prompt": {"r": redraw(images=["original", 0], image_feather=.05)}})
        saved["prompt"]["r"]["inputs"].update(images=["replacement", 1], image_feather=.14)
        updated = with_region_outputs(saved)
        self.assertEqual(updated["prompt"]["r:arbor_video"]["inputs"],
                         {"images": ["replacement", 1], "ready": ["r:arbor_clips", 0], "image_feather": .14})
        self.assertNotIn("image_feather", updated["prompt"]["r"]["inputs"])
        self.assertEqual(saved["prompt"]["r:arbor_video"]["inputs"]["images"], ["original", 0])
        self.assertIs(with_region_outputs(updated), updated)

    def test_obsolete_alignment_values_and_links_share_one_execution_graph(self):
        for kind in ("Arbor_H3RegionRedraw", "Arbor_H3RegionRun"):
            node = {"class_type": kind, "inputs": {"seed": 11, "temporal_blend": 8}}
            current = with_region_outputs({"prompt": {"r": node}})
            for old in (True, False, ["control", 0]):
                original = {"prompt": {"r": {**node, "inputs": {**node["inputs"], "subject_align": old}}}}
                restored = with_region_outputs(original)
                self.assertEqual(restored, current)
                self.assertEqual(original["prompt"]["r"]["inputs"]["subject_align"], old)
                self.assertIs(with_region_outputs(restored), restored)

    def test_reconnecting_outputs_does_not_change_redraw_inputs(self):
        for compare in ({}, {"compare": False}, {"compare": True}, {"compare": ["control", 0]}):
            for slots in ((0,), (0, 3), (1,), (1, 3)):
                graph = {"r": redraw(seed=42, **compare),
                         "sink": {"class_type": "Sink", "inputs": {str(i): ["r", i] for i in slots}}}
                for targets in (None, ["sink"], []):
                    payload = {"prompt": graph}
                    if targets is not None:
                        payload["partial_execution_targets"] = targets
                    with self.subTest(compare=compare, slots=slots, targets=targets):
                        routed = with_region_outputs(payload)
                        prompt = routed["prompt"]
                        self.assertEqual(prompt["r"], {"class_type": "Arbor_H3RegionRun", "inputs": {"seed": 42, **compare}})
                        self.assertEqual(prompt["r:arbor_clips"], {"class_type": "Arbor_H3RegionClips",
                                                                  "inputs": {"bundle": ["r", 1]}})
                        self.assertEqual(prompt["r:arbor_video"], {"class_type": "Arbor_H3RegionVideo",
                                                                  "inputs": {"images": ["r", 0], "ready": ["r:arbor_clips", 0]}})
                        expected = (0, 1, 2, 3) if compare else (0, 1, 3, 2)
                        self.assertEqual(prompt["sink"]["inputs"], {str(i): ["r:arbor_clips" if i else "r:arbor_video", expected[i]]
                                                                    for i in slots})
                        self.assertEqual(routed.get("partial_execution_targets"), targets)
                        self.assertIs(with_region_outputs(routed), routed)
                        self.assertEqual(graph["r"]["class_type"], "Arbor_H3RegionRedraw")

    def test_two_redraws_in_series_with_id_collisions(self):
        first, second = "4:8", "30"
        graph = {
            first: redraw(seed=1), second: {**redraw(seed=2, images=[first, 0]), "_meta": {"title": "second"}},
            first + ":arbor_video": {"class_type": "ExistingNode", "inputs": {}},
            first + ":arbor_clips": redraw(seed=3),
            first + ":arbor_clips_2": {"class_type": "ExistingNode", "inputs": {}},
            "switch": {"class_type": "LazySwitch", "inputs": {"a": [first, 2], "b": [second, 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["switch", 0]}},
        }
        payload = {"prompt": graph, "partial_execution_targets": ["save"], "extra_data": {"workflow": {}}}
        original = deepcopy(payload)
        routed = with_region_outputs(payload)
        result = routed["prompt"]
        self.assertEqual(result[second]["inputs"], {"seed": 2, "images": [first + ":arbor_video_2", 0],
                                                   "_defer_paste": True})
        self.assertEqual(result[second + ":arbor_video"]["inputs"]["images"], [first + ":arbor_video_2", 0])
        self.assertEqual(result[second]["_meta"], graph[second]["_meta"])
        self.assertEqual(result["switch"]["inputs"], {"a": [first + ":arbor_clips_3", 3], "b": ["30:arbor_clips", 3]})
        self.assertEqual(result[first + ":arbor_clips_3"]["inputs"], {"bundle": [first, 1]})
        self.assertEqual(result[first + ":arbor_video_2"]["inputs"],
                         {"images": [first, 0], "ready": [first + ":arbor_clips_3", 0]})
        self.assertEqual(result[first + ":arbor_clips"]["class_type"], "Arbor_H3RegionRun")
        self.assertIs(result["save"], graph["save"])
        self.assertIs(result[first + ":arbor_video"], graph[first + ":arbor_video"])
        self.assertIs(routed["extra_data"], payload["extra_data"])
        self.assertEqual(payload, original)
        self.assertIs(with_region_outputs(routed), routed)

    def test_sam_links_resolve_before_routing_and_survive_metadata_resubmission(self):
        graph = {"sam": {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": ["track", 0], "object_indices": "5,9"}},
                 "r": redraw(masks=["sam", 0], group_size=0, _clip_outputs=0)}
        routed = with_region_outputs({"prompt": graph})
        self.assertEqual(routed["prompt"]["r"]["inputs"], {"masks": ["sam", 0], "group_size": 0,
                                                            "_sam3_track": ["track", 0], "_sam3_indices": "5,9"})
        self.assertIs(with_region_outputs(routed), routed)
        # Saved API metadata can be queued again after editing the selector.
        routed["prompt"]["sam"] = {**graph["sam"], "inputs": {"track_data": ["track", 0], "object_indices": "9"}}
        changed = with_region_outputs(routed)
        self.assertEqual(changed["prompt"]["r"]["inputs"], {"masks": ["sam", 0], "group_size": 0,
                                                             "_sam3_track": ["track", 0], "_sam3_indices": "9"})
        self.assertEqual(len(changed["prompt"]), len(routed["prompt"]))

    def test_new_wires_in_saved_api_metadata_use_public_slot_numbers(self):
        original = with_region_outputs({"prompt": {"4:9": redraw(seed=3),
                                                    "4:9:arbor_clips": {"class_type": "Other", "inputs": {}},
                                                    "first": {"class_type": "SaveImage", "inputs": {"images": ["4:9", 0]}}}})
        # Emulate saving the expanded API graph and later adding connections using
        # the ID and socket numbers displayed for the public Region Redraw node.
        saved = deepcopy(original)
        saved["partial_execution_targets"] = ["new"]
        saved["prompt"]["new"] = {"class_type": "Sink", "inputs": {str(i): ["4:9", i] for i in range(4)}}
        saved["prompt"]["another"] = redraw(images=["4:9", 2])
        result = with_region_outputs(saved)
        prompt = result["prompt"]
        clips, video = "4:9:arbor_clips_2", "4:9:arbor_video"
        self.assertEqual(prompt["new"]["inputs"], {"0": [video, 0], "1": [clips, 1], "2": [clips, 3], "3": [clips, 2]})
        self.assertEqual(prompt["another"]["inputs"]["images"], [clips, 3])
        self.assertEqual(prompt[clips]["inputs"], {"bundle": ["4:9", 1]})
        self.assertEqual(prompt[video]["inputs"], {"images": ["4:9", 0], "ready": [clips, 0]})
        self.assertIs(prompt[clips], saved["prompt"][clips])
        self.assertIs(prompt[video], saved["prompt"][video])
        self.assertIs(prompt["first"], saved["prompt"]["first"])
        self.assertEqual(saved["prompt"]["new"]["inputs"]["3"], ["4:9", 3])
        self.assertEqual(result["partial_execution_targets"], ["new"])
        self.assertIs(with_region_outputs(result), result)

    def test_workflows_without_region_redraw(self):
        for payload in ({}, {"prompt": None}, {"prompt": {"a": {"class_type": "AnotherNode", "inputs": {}}}}):
            self.assertIs(with_region_outputs(payload), payload)

    def test_api_types_and_metadata_support_both_layouts(self):
        class Sink:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"i": ("IMAGE,VIDEO",), "s": ("STRING",), "any": ("*",)}}

        with patch.dict(sys.modules, {"nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={"Sink": Sink})}):
            for source_slots in ((2, 3), (3, 2)):
                refined, report = source_slots
                graph = {"13": redraw(seed=2), "x": {"class_type": "Sink", "inputs": {
                    "i": ["13", refined], "s": ["13", report], "any": ["13", report]}}}
                typed = with_region_outputs({"prompt": graph})["prompt"]["x"]["inputs"]
                self.assertEqual(typed["i"], ["13:arbor_clips", 3])
                self.assertEqual(typed["s"], ["13:arbor_clips", 2])
                self.assertEqual(typed["any"], ["13:arbor_clips", 2])
                # Wildcard consumer comes first and the only type evidence is a different sink.
                split = {"13": redraw(), "first": {"class_type": "PreviewAny", "inputs": {"x": ["13", report]}},
                         "second": {"class_type": "Sink", "inputs": {"i": ["13", refined]}}}
                routed = with_region_outputs({"prompt": split})["prompt"]
                self.assertEqual(routed["first"]["inputs"]["x"], ["13:arbor_clips", 2])
                ports = [{"type": "IMAGE"} for _ in range(4)]
                ports[report] = {"type": "STRING"}
                workflow = {"nodes": [{"id": 13, "type": "Arbor_H3RegionRedraw", "outputs": ports}]}
                saved = {"prompt": graph, "extra_data": {"extra_pnginfo": {"workflow": workflow}}}
                self.assertEqual(with_region_outputs(saved)["prompt"]["x"]["inputs"]["any"], ["13:arbor_clips", 2])

    def test_stitch_only_skips_resize_for_corresponding_raw_crops(self):
        def stitch(a, b, match=True):
            return {"class_type": "ImageStitch", "inputs": {"image1": a, "image2": b, "match_image_size": match}}

        graph = {"r": redraw(), "s": redraw(), "old": redraw(compare=True),
                 "ab": stitch(["r", 1], ["r", 2]), "ba": stitch(["r", 2], ["r", 1]),
                 "mixed": stitch(["r", 1], ["s", 2]), "full": stitch(["r", 0], ["r", 2]),
                 "legacy": stitch(["old", 1], ["old", 3]), "linked": stitch(["r", 1], ["r", 2], ["ctrl", 0])}
        routed = with_region_outputs({"prompt": graph})
        for key in ("ab", "ba"):
            self.assertIs(routed["prompt"][key]["inputs"]["match_image_size"], False)
        for key in ("mixed", "full", "legacy", "linked"):
            self.assertEqual(routed["prompt"][key]["inputs"]["match_image_size"], graph[key]["inputs"]["match_image_size"])
        self.assertIs(with_region_outputs(routed), routed)
        routed["prompt"]["saved"] = stitch(["r:arbor_clips", 3], ["r:arbor_clips", 1])
        expanded = with_region_outputs(routed)
        self.assertIs(expanded["prompt"]["saved"]["inputs"]["match_image_size"], False)
        self.assertIs(with_region_outputs(expanded), expanded)
        cropped = {"prompt": {k: routed["prompt"][k] for k in ("r", "r:arbor_clips", "saved")}}
        cropped_result = with_region_outputs(cropped)
        self.assertIs(cropped_result["prompt"]["saved"]["inputs"]["match_image_size"], False)
        self.assertIs(with_region_outputs(cropped_result), cropped_result)

    def test_old_output_hint_is_removed_without_changing_saved_prompt(self):
        for mask in range(4):
            with self.subTest(mask=mask):
                saved = {"prompt": {"r": redraw(_clip_outputs=mask, compare=["control", 0], seed=42),
                                    "s": redraw(_clip_outputs=mask, seed=17),
                                    "other": {"class_type": "OtherNode", "inputs": {"_clip_outputs": mask}}}}
                expected = deepcopy(saved)
                del expected["prompt"]["r"]["inputs"]["_clip_outputs"]
                del expected["prompt"]["s"]["inputs"]["_clip_outputs"]
                result = with_sam_tracks(saved)
                self.assertEqual(result, expected)
                self.assertEqual(saved["prompt"]["r"]["inputs"]["_clip_outputs"], mask)
                self.assertEqual(saved["prompt"]["s"]["inputs"]["_clip_outputs"], mask)
                self.assertIs(with_sam_tracks(result), result)

    def test_registers_handler_once(self):
        handlers = []
        server = SimpleNamespace(on_prompt_handlers=handlers, add_on_prompt_handler=handlers.append)
        with patch.dict(sys.modules, {"server": SimpleNamespace(PromptServer=SimpleNamespace(instance=server))}):
            register()
            register()
        self.assertEqual(handlers, [with_region_outputs])


if __name__ == "__main__":
    unittest.main()
