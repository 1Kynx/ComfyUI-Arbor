"""ComfyUI-Arbor

Grasshopper-style data trees, a data Panel and image utilities for ComfyUI.
Inspired by Grasshopper; not affiliated with Robert McNeel & Associates.
"""

from comfy_api.latest import ComfyExtension

from .arbor import load_media, nodes_data, nodes_region, nodes_files, nodes_h3_decode, nodes_image, nodes_list, \
    nodes_mask_preview, nodes_panel, nodes_rebatch, nodes_sampling, nodes_tree

WEB_DIRECTORY = "./web"

try:  # live Panel preview endpoint (skipped when imported outside a running server)
    from .arbor import live
    live.register_routes()
except Exception as e:  # pragma: no cover
    print(f"[Arbor] live preview disabled: {e}")

try:  # Load Media's browse dialog
    load_media.register_routes()
except Exception as e:  # pragma: no cover
    print(f"[Arbor] Load Media browsing disabled: {e}")

# library order: Media, Data, Tree, List, Sampling
NODES = [*nodes_image.NODES, *nodes_mask_preview.NODES, *load_media.NODES, *nodes_files.NODES,
         *nodes_panel.NODES, *nodes_data.NODES, *nodes_tree.NODES, *nodes_list.NODES,
         *nodes_sampling.NODES, *nodes_rebatch.NODES, *nodes_h3_decode.NODES, *nodes_region.NODES]


class ArborExtension(ComfyExtension):
    async def get_node_list(self):
        return [*NODES, *nodes_region.EXECUTION_NODES]


async def comfy_entrypoint() -> ArborExtension:
    from .arbor.region_sam_prompt import register
    from .arbor import region_clip_cache
    register()
    await region_clip_cache.register()
    return ArborExtension()
