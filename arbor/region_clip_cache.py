"""Keep the latest H3 clip outputs available when ComfyUI evicts their ordinary RAM cache entry."""

from contextvars import ContextVar
from threading import Lock

CLIP_NODE_ID = "Arbor_H3RegionClips"


class RegionClipCache:
    """The clip node contains CPU crops and a report. The composited video lives on a different node."""

    def __init__(self, server=None):
        self.server = server
        self._entries = {}  # node id -> (ComfyUI input signature hash, CacheValue), no tensor copies
        self._active = None
        self._seen = set()
        self._lock = Lock()
        self._generation = object()
        self._run = ContextVar("arbor_clip_cache_run", default=None)

    def _prune(self, ids):
        for node_id in self._entries.keys() - ids:
            del self._entries[node_id]

    def set_active(self, ids):
        """Limit retention to the clip nodes in the executing graph."""
        with self._lock:
            self._active = set(ids)
            self._prune(self._active)

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._seen.clear()
            # A deferred on_store from a run already in flight must not undo a user's cache clear.
            self._generation = object()

    def on_prompt_start(self, prompt_id):
        with self._lock:
            self._generation = object()
            self._run.set(self._generation)
            self._seen.clear()
        # Scope to the actual worker item. Jobs may be queued, cancelled or executed out of submission order.
        queue = getattr(self.server, "prompt_queue", None)
        snapshot = getattr(queue, "get_current_queue_volatile", None)
        if snapshot is not None:
            running, _ = snapshot()
            for item in running:
                if item[1] == prompt_id:
                    self.set_active(node_id for node_id, node in item[2].items()
                                    if node.get("class_type") == CLIP_NODE_ID)
                    break

    def on_prompt_end(self, prompt_id):
        with self._lock:
            # Standalone executors can supply set_active() themselves. Otherwise bound retention
            # to the last run that reached this provider, including multiple clip nodes in that run.
            if self._active is None and self._seen and self._run.get() is self._generation:
                self._prune(self._seen)

    def should_cache(self, context, value=None):
        return context.class_type == CLIP_NODE_ID

    def _accept(self, context):
        run = self._run.get()
        return (self.should_cache(context) and (run is None or run is self._generation) and
                (self._active is None or context.node_id in self._active))

    async def on_lookup(self, context):
        with self._lock:
            if self._accept(context):
                self._seen.add(context.node_id)
                entry = self._entries.get(context.node_id)
                if entry is not None and entry[0] == context.cache_key_hash:
                    return entry[1]
        return None

    async def on_store(self, context, value):
        with self._lock:
            if self._accept(context):
                self._seen.add(context.node_id)
                self._entries[context.node_id] = (context.cache_key_hash, value)

    async def after_response(self, request, response):
        # The public provider API has no cache-reset callback. Honour the same explicit clear as the executor.
        if request.method == "POST" and request.path in ("/free", "/api/free") and response.status == 200:
            if (await request.json()).get("free_memory"):
                self.clear()


async def register():
    """Register once per running server. Earlier ComfyUI versions use their native node cache."""
    try:
        from comfy_api.latest import ComfyAPI
    except ImportError:
        return None
    from server import PromptServer

    server = getattr(PromptServer, "instance", None)
    if server is None or not hasattr(ComfyAPI, "Caching"):
        return None
    provider = getattr(server, "_arbor_region_clip_cache", None)
    if provider is None:
        provider = RegionClipCache(server)
        signal = server.app.on_response_prepare
        if signal.frozen:
            # An extension loaded after HTTP startup cannot hook explicit cache clearing.
            return None
        await ComfyAPI().caching.register_provider(provider)
        signal.append(provider.after_response)
        server._arbor_region_clip_cache = provider
    return provider
