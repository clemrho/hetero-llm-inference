"""
Calibrated engine simulator with the vLLM /v1/completions streaming interface.

Development aid for comparing routing policies without accelerators. Numbers from
this server are simulation results, never hardware measurements.

    python replay/sim_vllm.py --device gpu --port 8001 --capacity_tokens 210944 --block 64
    python replay/sim_vllm.py --device tpu --port 8000 --capacity_tokens 50880 --block 64

Model (one asyncio engine loop per server, continuous batching):
    - Prefix cache on --block token blocks keyed by a hash chain, like vLLM. Blocks of
      running requests are pinned; finished prompt blocks stay cached in LRU order and
      are evicted only when a new allocation needs space. A request is admitted only
      when its prompt plus requested output fits in the KV pool.
    - At most --max_num_seqs running requests and --max_num_batched_tokens tokens per
      step. Decodes are scheduled first, then prefill chunks in arrival order.
    - Step time = step_s + prefill_s_per_token * prefill_tokens
                  + attention_s * sum((end^2 - start^2) / 1e6) over prefill chunks
                  + decode_s_per_seq * decoding_seqs + decode_s_per_ctx * decode_context_tokens
    - rtt_s is the client path: half before admission, half before the first chunk.
      upload_s_per_token adds request-body transfer time (the GPU is behind an SSH tunnel).

Defaults per device are fitted to logs/profiles_*.json and the per-device load curves
of the EC2 runs; scripts/sim_check.py reports the calibration error.
"""
import argparse
import asyncio
import hashlib
import json
import math
import time
from collections import OrderedDict, deque

import httpx
from aiohttp import web

DEFAULTS = {
    "gpu": dict(rtt_s=0.19, upload_s_per_token=8e-6, step_s=0.0110, prefill_s_per_token=2.9e-5,
                attention_s=0.00181, decode_s_per_seq=0.0016, decode_s_per_ctx=1.56e-7,
                max_num_seqs=8, max_num_batched_tokens=2048, capacity_tokens=210944, block=64),
    "tpu": dict(rtt_s=0.01, upload_s_per_token=0.0, step_s=0.0106, prefill_s_per_token=3.97e-5,
                attention_s=0.00194, decode_s_per_seq=0.0016, decode_s_per_ctx=1.7e-7,
                max_num_seqs=128, max_num_batched_tokens=2048, capacity_tokens=50880, block=64),
}


class Request:
    def __init__(self, ids, max_tokens):
        self.ids, self.max_tokens = ids, max_tokens
        self.hashes, self.cached, self.done_prefill = [], 0, 0
        self.generated, self.blocks = 0, 0
        self.pinned, self.owned = [], 0   # hashes this request holds; blocks it registered
        self.tokens = asyncio.Queue()
        self.finished = False


class Engine:
    def __init__(self, a):
        self.a = a
        self.total_blocks = a.capacity_tokens // a.block
        self.ref = {}                  # block hash -> pin count (running requests)
        self.lru = OrderedDict()       # unpinned cached blocks, oldest first
        self.anonymous = 0             # pinned blocks without a reusable hash
        self.waiting, self.running = deque(), []
        self.wake = asyncio.Event()
        self.stats = dict(prompt_tokens=0, cached_tokens=0, evicted_blocks=0, steps=0, busy_s=0.0)

    def chain(self, ids):
        h, out = b"", []
        for i in range(0, len(ids) - len(ids) % self.a.block, self.a.block):
            h = hashlib.blake2b(h + repr(ids[i:i + self.a.block]).encode(), digest_size=8).digest()
            out.append(h)
        return out

    def free_blocks(self):
        return self.total_blocks - len(self.ref) - self.anonymous

    def try_admit(self, r):
        hashes = self.chain(r.ids)
        hit = 0
        for h in hashes:
            if h in self.ref or h in self.lru:
                hit += 1
            else:
                break
        # vLLM recomputes at least the last prompt token.
        if hit * self.a.block >= len(r.ids):
            hit -= 1
        need_total = math.ceil((len(r.ids) + r.max_tokens) / self.a.block)
        new_blocks = need_total - hit
        reusable = sum(1 for h in hashes[:hit] if h in self.lru)
        if new_blocks > self.free_blocks() - reusable:
            return False
        for h in hashes[:hit]:
            if h in self.lru:
                del self.lru[h]
            self.ref[h] = self.ref.get(h, 0) + 1
        evict = new_blocks - (self.free_blocks() - len(self.lru))
        for _ in range(max(0, evict)):
            self.lru.popitem(last=False)
            self.stats["evicted_blocks"] += 1
        self.anonymous += new_blocks
        r.hashes, r.cached, r.done_prefill = hashes, hit * self.a.block, hit * self.a.block
        r.blocks, r.pinned = new_blocks, list(hashes[:hit])
        self.stats["prompt_tokens"] += len(r.ids)
        self.stats["cached_tokens"] += r.cached
        return True

    def register(self, r, before, after):
        """Cache full prompt blocks as soon as they are computed (vLLM caches per step)."""
        for h in r.hashes[before // self.a.block:after // self.a.block]:
            if h in r.pinned:
                continue
            if h in self.ref or h in self.lru:
                # Same prefix computed twice; keep the private copy, share the entry.
                self.lru.pop(h, None)
                self.ref[h] = self.ref.get(h, 0) + 1
            else:
                self.ref[h] = 1
                self.anonymous -= 1
                r.owned += 1
            r.pinned.append(h)

    def release(self, r):
        # vLLM puts freed blocks on its eviction queue in reverse request order.
        # Evicting a suffix preserves a reusable leading prefix; evicting block
        # zero first incorrectly turns a small eviction into a complete miss.
        for h in reversed(r.pinned):
            self.ref[h] -= 1
            if self.ref[h] == 0:
                del self.ref[h]
                self.lru[h] = None
        self.anonymous -= r.blocks - r.owned
        r.pinned, r.blocks, r.owned = [], 0, 0

    def submit(self, r):
        self.waiting.append(r)
        self.wake.set()

    def abort(self, r):
        """Client disconnect: drop the request, keep fully computed prompt blocks cached."""
        if r in self.waiting:
            self.waiting.remove(r)
        elif r in self.running:
            self.running.remove(r)
            self.release(r)
        r.finished = True

    async def loop(self):
        a = self.a
        while True:
            while self.waiting and len(self.running) < a.max_num_seqs and self.try_admit(self.waiting[0]):
                self.running.append(self.waiting.popleft())
            if not self.running:
                self.wake.clear()
                await self.wake.wait()
                continue
            budget = a.max_num_batched_tokens
            decoding = [r for r in self.running if r.done_prefill >= len(r.ids)]
            budget -= len(decoding)
            chunks = []
            for r in self.running:
                if r.done_prefill < len(r.ids) and budget > 0:
                    n = min(budget, len(r.ids) - r.done_prefill)
                    chunks.append((r, n))
                    budget -= n
            prefill = sum(n for _, n in chunks)
            attention = sum(((r.done_prefill + n) ** 2 - r.done_prefill ** 2) / 1e6 for r, n in chunks)
            context = sum(len(r.ids) + r.generated for r in decoding)
            step = (a.step_s + a.prefill_s_per_token * prefill + a.attention_s * attention +
                    a.decode_s_per_seq * len(decoding) + a.decode_s_per_ctx * context)
            await asyncio.sleep(step)
            self.stats["steps"] += 1
            self.stats["busy_s"] += step
            for r in decoding:
                if r.finished:
                    continue
                r.generated += 1
                r.tokens.put_nowait((1, time.monotonic()))
            for r, n in chunks:
                if r.finished:
                    continue
                self.register(r, r.done_prefill, r.done_prefill + n)
                r.done_prefill += n
                if r.done_prefill >= len(r.ids):
                    r.generated += 1
                    r.tokens.put_nowait((1, time.monotonic()))
            for r in [r for r in self.running if r.generated >= r.max_tokens]:
                self.running.remove(r)
                self.release(r)
                r.finished = True
                r.tokens.put_nowait((None, time.monotonic()))


def chunk(model, text, fin=None):
    return {"id": "sim", "object": "text_completion", "created": int(time.time()),
            "model": model, "choices": [{"index": 0, "text": text, "finish_reason": fin}]}


async def sse(eng, body):
    """Server-sent events for one streamed completion; aborts the request on disconnect."""
    ids = body["prompt"]
    if not isinstance(ids, list):
        ids = [hash(w) % 150000 for w in str(ids).split()]
    r = Request(ids, int(body.get("max_tokens", 16)))
    model = body.get("model")
    try:
        await asyncio.sleep(eng.a.rtt_s / 2 + eng.a.upload_s_per_token * len(ids))
        eng.submit(r)
        while True:
            item, produced_at = await r.tokens.get()
            # Every token traverses the response path. Charging only the first
            # token lets later tokens arrive instantly after engine generation,
            # underestimating multi-token request latency by up to half an RTT.
            await asyncio.sleep(max(0.0, produced_at + eng.a.rtt_s / 2 - time.monotonic()))
            if item is None:
                break
            yield f"data: {json.dumps(chunk(model, 'x'))}\n\n".encode()
        if (body.get("stream_options") or {}).get("include_usage"):
            u = chunk(model, "")
            u["choices"], u["usage"] = [], {
                "prompt_tokens": len(ids), "completion_tokens": r.generated,
                "total_tokens": len(ids) + r.generated,
                "prompt_tokens_details": {"cached_tokens": r.cached}}
            yield f"data: {json.dumps(u)}\n\n".encode()
        yield b"data: [DONE]\n\n"
    finally:
        if not r.finished:
            eng.abort(r)


def too_long(eng, body):
    n = len(body["prompt"]) if isinstance(body["prompt"], list) else len(str(body["prompt"]).split())
    return n + int(body.get("max_tokens", 16)) > eng.a.max_model_len


async def completions(request):
    eng = request.app["engine"]
    body = await request.json()
    if too_long(eng, body):
        return web.json_response({"error": {"message": "maximum context length exceeded"}}, status=400)
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    async for data in sse(eng, {**body, "stream": True}):
        await resp.write(data)
    return resp


class SimTransport(httpx.AsyncBaseTransport):
    """In-process httpx transport: base URL -> Engine, no sockets involved."""

    def __init__(self, engines):
        self.engines = {url.rstrip("/"): eng for url, eng in engines.items()}

    async def handle_async_request(self, request):
        base = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        eng = self.engines[base]
        if request.url.path != "/v1/completions":
            return httpx.Response(404)
        body = json.loads(await request.aread())
        if too_long(eng, body):
            return httpx.Response(400, json={"error": {"message": "maximum context length exceeded"}})
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              stream=_Stream(sse(eng, body)))

    async def aclose(self):
        pass


class _Stream(httpx.AsyncByteStream):
    def __init__(self, agen):
        self.agen = agen

    async def __aiter__(self):
        async for data in self.agen:
            yield data

    async def aclose(self):
        await self.agen.aclose()


async def models(request):
    a = request.app["engine"].a
    return web.json_response({"object": "list", "data": [
        {"id": a.model, "object": "model", "max_model_len": a.max_model_len}]})


async def metrics(request):
    eng = request.app["engine"]
    a = eng.a
    lines = [
        f'vllm:cache_config_info{{block_size="{a.block}",enable_prefix_caching="True",'
        f'engine="0",kv_cache_size_tokens="{a.capacity_tokens}",num_gpu_blocks="{eng.total_blocks}"}} 1.0',
        f'vllm:prefix_cache_queries_total{{engine="0"}} {float(eng.stats["prompt_tokens"])}',
        f'vllm:prefix_cache_hits_total{{engine="0"}} {float(eng.stats["cached_tokens"])}',
        f'sim:evicted_blocks_total {float(eng.stats["evicted_blocks"])}',
        f'sim:busy_seconds_total {eng.stats["busy_s"]}',
        f'vllm:num_requests_running{{engine="0"}} {float(len(eng.running))}',
        f'vllm:num_requests_waiting{{engine="0"}} {float(len(eng.waiting))}',
    ]
    return web.Response(text="\n".join(lines) + "\n")


async def version(request):
    return web.json_response({"version": "sim"})


def build(a):
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app["engine"] = Engine(a)

    async def start(app):
        app["loop_task"] = asyncio.create_task(app["engine"].loop())

    async def stop(app):
        app["loop_task"].cancel()

    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    app.router.add_post("/v1/completions", completions)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/version", version)
    return app


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--max_model_len", type=int, default=32768)
    for key, value in DEFAULTS["gpu"].items():
        ap.add_argument(f"--{key}", type=type(value), default=None)
    a = ap.parse_args(argv)
    for key, value in DEFAULTS[a.device].items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    return a


if __name__ == "__main__":
    args = parse()
    web.run_app(build(args), host="127.0.0.1", port=args.port, print=None)
