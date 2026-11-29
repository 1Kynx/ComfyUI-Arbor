"""Prepare Region Redraw inputs for the submitted ComfyUI execution graph."""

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
        if ids is not None and len(ids) < 2:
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
        # Saved API prompts can carry stale SAM links and an old connection-dependent cache key.
        old = {k: inputs[k] for k in ("_sam3_track", "_sam3_indices", "_clip_outputs") if k in inputs}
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


def _saved_routes(prompt):
    """Find the actual helper IDs in expanded API metadata, including graphs with ID collisions."""
    routes = {}
    for video_id, video in prompt.items():
        if not isinstance(video, dict) or video.get("class_type") != REDRAW_VIDEO:
            continue
        inputs = video.get("inputs")
        if not isinstance(inputs, dict):
            continue
        images, ready = inputs.get("images"), inputs.get("ready")
        if not (is_link(images) and images[1] == 0 and is_link(ready) and ready[1] == 0):
            continue
        run_id, clips_id = images[0], ready[0]
        run, clips = prompt.get(run_id), prompt.get(clips_id)
        if (isinstance(run, dict) and run.get("class_type") == REDRAW_RUN and isinstance(clips, dict)
                and clips.get("class_type") == REDRAW_CLIPS and isinstance(clips.get("inputs"), dict)
                and clips["inputs"].get("bundle") == [run_id, 1]):
            routes[run_id] = (video_id, clips_id)
    return routes


def with_region_outputs(payload):
    """Split the submitted graph at the clip cache boundary while preserving the public node's sockets."""
    payload = with_sam_tracks(payload)
    prompt = payload.get("prompt")
    if not isinstance(prompt, dict):
        return payload

    occupied = set(prompt)
    saved = _saved_routes(prompt)
    new = {}
    for node_id, node in prompt.items():
        if isinstance(node, dict) and node.get("class_type") == PUBLIC_REDRAW and isinstance(node.get("inputs"), dict):
            clips = _reserve_id(f"{node_id}:arbor_clips", occupied)
            video = _reserve_id(f"{node_id}:arbor_video", occupied)
            new[node_id] = (video, clips)
    routes = {**saved, **new}
    if not routes:
        return payload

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
                changed[name] = [video if slot == 0 else clips, slot]
        if changed or node_id in new:
            if updated is None:
                updated = prompt.copy()
            updated[node_id] = {**node, "inputs": {**inputs, **changed}}
            if node_id in new:
                updated[node_id]["class_type"] = REDRAW_RUN

    for node_id, (video, clips) in new.items():
        updated[clips] = {"class_type": REDRAW_CLIPS, "inputs": {"bundle": [node_id, 1]}}
        # Saving just the whole video also publishes the clips from that exact run.
        updated[video] = {"class_type": REDRAW_VIDEO, "inputs": {"images": [node_id, 0], "ready": [clips, 0]}}
    return {**payload, "prompt": updated} if updated is not None else payload


def register():
    from server import PromptServer

    server = getattr(PromptServer, "instance", None)
    if server is not None and with_region_outputs not in server.on_prompt_handlers:
        server.add_on_prompt_handler(with_region_outputs)
