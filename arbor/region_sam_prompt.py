"""Prepare Region Redraw inputs for the submitted ComfyUI execution graph."""

import sys

from comfy_execution.graph_utils import is_link

PUBLIC_REDRAW = "Arbor_H3RegionRedraw"
REDRAW_RUN = "Arbor_H3RegionRun"
REDRAW_CLIPS = "Arbor_H3RegionClips"
REDRAW_VIDEO = "Arbor_H3RegionVideo"


def selected_object_ids(text: str) -> tuple[int, ...] | None:
    """An empty selector means all tracked objects. Preserve the order of explicit IDs."""
    if not text.strip():
        return None
    ids = {}
    for token in text.split(","):
        if token.strip().isdecimal():
            try:
                ids[int(token)] = None
            except ValueError:  # Python limits the length of decimal input.
                continue
    return tuple(ids)


def _selection(inputs):
    if not isinstance(inputs, dict) or not is_link(inputs.get("track_data")):
        return {}
    indices = inputs.get("object_indices", "")
    if not is_link(indices):
        if not isinstance(indices, str):
            return {}
        ids = selected_object_ids(indices)
        if ids == ():
            return {}
    return {"_sam3_track": inputs["track_data"], "_sam3_indices": indices}


def with_sam_tracks(payload):
    # TrackToMask produces a union. Keep its visible link and give the executor direct
    # dependencies on the same tracker and selector, including selectors wired to a widget.
    prompt = payload.get("prompt")
    if not isinstance(prompt, dict):
        return payload
    updated = None
    for node_id, node in prompt.items():
        if not isinstance(node, dict) or node.get("class_type") not in (PUBLIC_REDRAW, REDRAW_RUN):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        link = inputs.get("masks")
        group = inputs.get("group_size")
        extra = {}
        if (group == 0 or is_link(group)) and is_link(link) and link[1] == 0:
            source = prompt.get(link[0], {})
            if isinstance(source, dict) and source.get("class_type") == "SAM3_TrackToMask":
                extra = _selection(source.get("inputs"))
        # Remove obsolete controls and links before ComfyUI schedules their upstream nodes.
        old = {k: inputs[k] for k in ("_sam3_track", "_sam3_indices", "_clip_outputs", "subject_align")
               if k in inputs}
        if old == extra:
            continue
        if updated is None:
            updated = prompt.copy()
        new_inputs = inputs.copy()
        for key in old:
            del new_inputs[key]
        updated[node_id] = {**node, "inputs": {**new_inputs, **extra}}
    return payload if updated is None else {**payload, "prompt": updated}


def _reserve_id(base, occupied):
    candidate = base
    suffix = 2
    while candidate in occupied:
        candidate = f"{base}_{suffix}"
        suffix += 1
    occupied.add(candidate)
    return candidate


def _saved_helpers(prompt):
    """Identify real clip producers, including expanded API graphs containing only the clip branch."""
    clip_sources, videos = {}, []
    for node_id, node in prompt.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        inputs = node["inputs"]
        if node.get("class_type") == REDRAW_CLIPS:
            bundle = inputs.get("bundle")
            if is_link(bundle) and bundle[1] == 1:
                run = prompt.get(bundle[0])
                if isinstance(run, dict) and run.get("class_type") == REDRAW_RUN and isinstance(run.get("inputs"), dict):
                    clip_sources[node_id] = bundle[0]
        elif node.get("class_type") == REDRAW_VIDEO:
            images, ready = inputs.get("images"), inputs.get("ready")
            if is_link(images) and is_link(ready) and ready[1] == 0:
                videos.append((images, node_id, ready[0]))
    routes = {}
    for images, video, clips in videos:
        run = clip_sources.get(clips)
        if run is not None and (images == [run, 0] or prompt[run]["inputs"].get("_defer_paste")):
            routes[run] = (video, clips)
    return routes, clip_sources


def _workflow_report_slots(payload):
    """A saved workflow identifies the public layout even when the API consumer accepts any type."""
    workflow = payload
    for key in ("extra_data", "extra_pnginfo", "workflow"):
        if not isinstance(workflow, dict):
            return {}
        workflow = workflow.get(key)
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        return {}
    slots = {}
    for node in workflow["nodes"]:
        if not isinstance(node, dict) or node.get("type") != PUBLIC_REDRAW or "id" not in node:
            continue
        outputs = node.get("outputs")
        if isinstance(outputs, list):
            for i, port in enumerate(outputs[2:4], 2):
                if isinstance(port, dict) and (port.get("name") == "report" or port.get("type") == "STRING"):
                    slots[str(node["id"])] = i
                    break
    return slots


def _api_input_specs(node):
    """Look up only consumers of the two reordered ports in API prompts without a saved workflow."""
    registry = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
    cls = registry.get(node.get("class_type"))
    if cls is None:
        return {}
    try:
        specs = cls.INPUT_TYPES()
        if hasattr(cls, "GET_SCHEMA") and any("." in name for name in node["inputs"]):
            from comfy_api.latest import _io
            specs = _io.get_finalized_class_inputs(specs, node["inputs"])[0]
        return {**specs.get("required", {}), **specs.get("optional", {})}
    except Exception:
        # A third-party schema may be unavailable; let the normal executor validate its inputs.
        return {}


def _report_slots(payload, prompt, routes):
    slots = _workflow_report_slots(payload)
    # Raw API files omit the source socket names. One typed consumer can identify the layout
    # for every wire from that redraw, including PreviewAny and other wildcard inputs.
    for node in prompt.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        specs = None
        for name, value in node["inputs"].items():
            if not is_link(value):
                continue
            source, slot = value
            if source not in routes or source in slots or type(slot) is not int or slot not in (2, 3):
                continue
            if specs is None:
                specs = _api_input_specs(node)
            spec = specs.get(name)
            allowed = str(spec[0]).split(",") if spec and isinstance(spec[0], str) else ()
            if "*" not in allowed and ("IMAGE" in allowed) != ("STRING" in allowed):
                slots[source] = slot if "STRING" in allowed else (3 if slot == 2 else 2)
    return slots


def with_region_outputs(payload):
    """Split the submitted graph at the clip cache boundary while preserving the public node's sockets."""
    payload = with_sam_tracks(payload)
    prompt = payload.get("prompt")
    if not isinstance(prompt, dict):
        return payload

    occupied = set(prompt)
    saved, clip_sources = _saved_helpers(prompt)
    new = {}
    for node_id, node in prompt.items():
        if isinstance(node, dict) and node.get("class_type") == PUBLIC_REDRAW and isinstance(node.get("inputs"), dict):
            clips = _reserve_id(f"{node_id}:arbor_clips", occupied)
            video = _reserve_id(f"{node_id}:arbor_video", occupied)
            new[node_id] = (video, clips)
            clip_sources[clips] = node_id
    routes = {**saved, **new}
    if not clip_sources:
        return payload

    report_slots = _report_slots(payload, prompt, routes)
    paired_clips = {clips for clips, source in clip_sources.items() if prompt[source]["inputs"].get("compare") is None}
    updated = None
    for node_id, node in prompt.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        inputs = node["inputs"]
        changed = {}
        for name, value in inputs.items():
            if is_link(value) and value[0] in routes and type(value[1]) is int and 0 <= value[1] < 4:
                source, slot = value
                # A newly added consumer in saved metadata may still refer to the public
                # node ID. Keep the internal Run-to-Clips and Run-to-Video links intact.
                if source in saved and ((node.get("class_type") == REDRAW_CLIPS and name == "bundle" and slot == 1)
                                        or (node.get("class_type") == REDRAW_VIDEO and name == "images" and slot == 0)):
                    continue
                video, clips = routes[source]
                if slot in (2, 3):
                    # Private Clips keeps slot 2 = report, 3 = refined for already-expanded graphs.
                    report = report_slots.get(source, 3 if prompt[source]["inputs"].get("compare") is None else 2)
                    slot = 2 if slot == report else 3
                changed[name] = [video if slot == 0 else clips, slot]
        if node.get("class_type") == "ImageStitch" and inputs.get("match_image_size") is True:
            a = changed.get("image1", inputs.get("image1"))
            b = changed.get("image2", inputs.get("image2"))
            if (is_link(a) and is_link(b) and a[0] == b[0] and a[0] in paired_clips
                    and {a[1], b[1]} == {1, 3}):
                # Corresponding crops have identical H/W. Resizing again can truncate a side by one pixel.
                changed["match_image_size"] = False
        if changed or node_id in new:
            if updated is None:
                updated = prompt.copy()
            updated[node_id] = {**node, "inputs": {**inputs, **changed}}
            if node_id in new:
                updated[node_id]["class_type"] = REDRAW_RUN

    for node_id, (video, clips) in routes.items():
        graph = updated if updated is not None else prompt
        source = graph[node_id]["inputs"]
        if node_id in new:
            updated[clips] = {"class_type": REDRAW_CLIPS, "inputs": {"bundle": [node_id, 1]}}
            final = {"images": [node_id, 0], "ready": [clips, 0]}
        else:
            # A saved API prompt may rewire the public node ID after expansion.
            # Always composite against the same source that supplied the crops.
            final = graph[video]["inputs"]
            if not source.get("_defer_paste") or (source.get("images") == final["images"] and "image_feather" not in source):
                continue
            if updated is None:
                updated = prompt.copy()
            source, final = source.copy(), final.copy()
            updated[node_id] = {**graph[node_id], "inputs": source}
        if source.get("compare") is None and is_link(source.get("images")):
            # Only the compositor depends on RGB feather. Source links may
            # already point to an earlier redraw's compositor in this graph.
            final["images"] = source["images"]
            if "image_feather" in source:
                final["image_feather"] = source.pop("image_feather")
            source["_defer_paste"] = True
        updated[video] = {**graph.get(video, {}), "class_type": REDRAW_VIDEO, "inputs": final}
    return {**payload, "prompt": updated} if updated is not None else payload


def register():
    from server import PromptServer

    server = getattr(PromptServer, "instance", None)
    if server is not None and with_region_outputs not in server.on_prompt_handlers:
        server.add_on_prompt_handler(with_region_outputs)
