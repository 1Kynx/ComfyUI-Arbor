"""Keep native SAM3 object identities available to Region Redraw on a direct MASK connection."""

from comfy_execution.graph_utils import is_link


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
        if not isinstance(node, dict) or node.get("class_type") != "Arbor_H3RegionRedraw":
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
        # API prompts saved in image/video metadata may already carry these links.
        old = {k: inputs[k] for k in ("_sam3_track", "_sam3_indices") if k in inputs}
        if old == extra:
            continue
        if updated is None:
            updated = prompt.copy()
        new_inputs = inputs.copy()
        for key in old:
            del new_inputs[key]
        updated[node_id] = {**node, "inputs": {**new_inputs, **extra}}
    return payload if updated is None else {**payload, "prompt": updated}


def register():
    from server import PromptServer

    server = getattr(PromptServer, "instance", None)
    if server is not None and with_sam_tracks not in server.on_prompt_handlers:
        server.add_on_prompt_handler(with_sam_tracks)
