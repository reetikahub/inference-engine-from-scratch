"""An OpenAI-compatible /v1/completions server, streaming or not, with the engine running in the background.

Two threads:
    - the event loop (uvicorn) handles HTTP: it tokenizes prompts, turns token ids back into text and writes the
      responses. Many requests are open at once, each waiting on its own asyncio.Queue.
    - the engine thread owns the Engine and runs step() in a loop. Only this thread touches the scheduler, so
      nothing in the engine needs locks.

They talk through two queues:
    inbox   (queue.Queue, event loop -> engine): ("add", ...) and ("abort", ...) messages. The engine thread reads
            them between steps, so a new request joins at the next step: continuous batching over HTTP.
    outbox  (one asyncio.Queue per request, engine -> event loop): after each step, every request that got new
            tokens is sent (new_token_ids, finish_reason). The engine thread can't put into an asyncio.Queue
            directly, since asyncio isn't thread-safe; loop.call_soon_threadsafe hands the put to the event loop.

A client that disconnects mid-stream is aborted: its sequence leaves the scheduler and its blocks are freed.

GET /stats returns counters since startup, for the scheduler benchmarks (the client diffs two readings): steps run,
the sums of sequences and of tokens (prefill + decode) per step, prompt tokens of finished requests and how many of them came from the prefix cache,
and preemptions. vLLM's equivalents are in its Prometheus /metrics.

With --compile-decode the engine thread first runs Engine.warmup() (compile, then one CUDA graph per bucket; see
engine/engine.py). It must be that thread: CUDA-graph trees are per thread. /health answers 503 until it's done.

Usage:
    uv run python -m engine.server                                     # Qwen3-0.6B on the M1, port 8000
    uv run python -m engine.server --model Qwen3-8B --num-blocks 20000  # on the GPU
    uv run python -m engine.server --model Qwen3-8B --num-blocks 20000 --compile-decode   # graphed decode steps

    curl -N localhost:8000/v1/completions -H 'Content-Type: application/json' \
         -d '{"prompt": "The capital of France is", "max_tokens": 20, "temperature": 0, "stream": true}'
"""
import argparse
import asyncio
import contextlib
import json
import queue
import threading
import time
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer

from engine.engine import Engine
import engine.model as model_module
from engine.model import load

ROOT = Path(__file__).parent.parent
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class AsyncEngine:
    """Runs Engine.step() in a background thread. Requests come in through submit() and abort(), called from the
    event loop; tokens go back through each request's outbox."""

    LOG_EVERY = 5.0             # seconds between throughput lines

    def __init__(self, engine):
        self.engine = engine
        self.inbox = queue.Queue()
        self.active = {}        # request id -> [seq, tokens sent so far, outbox, loop]; engine thread only
        self.ready = threading.Event()              # set once warmup is done (at once without compile_decode)
        self.stats = {"steps": 0, "seqs_per_step_sum": 0, "tokens_per_step_sum": 0, "prompt_tokens": 0,
                      "cached_prompt_tokens": 0, "finished": 0}                # written by the engine thread only; ints, read by /stats
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self.thread.start()

    # ---- called from the event loop ----

    def submit(self, rid, prompt_ids, max_tokens, temperature, top_p, ignore_eos=False, stop_after=0):
        """Queue a request. Returns its outbox. The first item is "ok" once the engine has accepted the request, or
        a ValueError if it never can; then (new_token_ids, finish_reason) items until finish_reason isn't None."""
        outbox = asyncio.Queue()
        self.inbox.put(("add", rid, (prompt_ids, max_tokens, temperature, top_p, ignore_eos, stop_after), outbox,
                        asyncio.get_running_loop()))
        return outbox

    def abort(self, rid):
        self.inbox.put(("abort", rid))

    def shutdown(self):
        self.inbox.put(("stop",))
        self.thread.join()

    # ---- the engine thread ----

    def _run(self):
        if self.engine.compile_decode:
            start = time.perf_counter()
            n = self.engine.warmup()
            print(f"warmup: {n} decode buckets compiled and captured in {time.perf_counter() - start:.0f} s", flush=True)
        self.ready.set()
        tokens_since, last_log = 0, time.perf_counter()
        while True:
            if not self._drain(block=not self.engine.scheduler.has_work()):    # idle: sleep until a request
                return
            if not self.engine.scheduler.has_work():
                continue
            try:
                self.engine.step()
            except Exception as e:                      # don't leave clients hanging: fail every open request
                for rid, (seq, _, outbox, loop) in list(self.active.items()):
                    self.engine.scheduler.abort(seq)
                    self._send(outbox, loop, e)
                self.active.clear()
                print(f"engine step failed: {e!r}", flush=True)
                continue
            self.stats["steps"] += 1
            self.stats["seqs_per_step_sum"] += getattr(self.engine, "last_batch_size", 0)
            self.stats["tokens_per_step_sum"] += getattr(self.engine, "last_batch_tokens", 0)
            tokens_since += self._publish()
            now = time.perf_counter()
            if now - last_log >= self.LOG_EVERY:
                s = self.engine.scheduler
                print(f"engine: {len(s.running)} running, {len(s.waiting)} waiting, "
                      f"{tokens_since / (now - last_log):.1f} tok/s, "
                      f"{self.engine.blocks.num_free_blocks} free blocks, steps {dict(self.engine.step_kinds)}",
                      flush=True)
                tokens_since, last_log = 0, now

    def _drain(self, block):
        """Apply every message in the inbox. If block, wait for at least one. Returns False on "stop"."""
        messages = [self.inbox.get()] if block else []
        with contextlib.suppress(queue.Empty):
            while True:
                messages.append(self.inbox.get_nowait())
        for kind, *rest in messages:
            if kind == "stop":
                return False
            if kind == "add":
                rid, params, outbox, loop = rest
                try:
                    seq = self.engine.add_request(*params)
                except ValueError:
                    self._send(outbox, loop, ValueError(
                        "request can never run: max_tokens must be at least 1, and the prompt must fit in "
                        "max_num_tokens and prompt + max_tokens in the KV cache"))
                    continue
                self.active[rid] = [seq, 0, outbox, loop]
                self._send(outbox, loop, "ok")
            elif kind == "abort":
                entry = self.active.pop(rest[0], None)  # None: it finished before the abort arrived
                if entry:
                    self.engine.scheduler.abort(entry[0])
        return True

    def _publish(self):
        """Send every request its tokens from the last step. Returns how many tokens were sent."""
        sent = 0
        for rid, entry in list(self.active.items()):
            seq, done, outbox, loop = entry
            new = seq.output[done:]
            if new or seq.finish_reason:
                self._send(outbox, loop, (new, seq.finish_reason))
                entry[1] = len(seq.output)
                sent += len(new)
            if seq.finish_reason:
                del self.active[rid]
                self.stats["finished"] += 1
                self.stats["prompt_tokens"] += len(seq.prompt)
                self.stats["cached_prompt_tokens"] += min(seq.cached_prompt_tokens, len(seq.prompt))
        return sent

    @staticmethod
    def _send(outbox, loop, item):
        with contextlib.suppress(RuntimeError):         # the event loop already closed (server shutting down)
            loop.call_soon_threadsafe(outbox.put_nowait, item)


class Detokenizer:
    """Turns a growing list of token ids into text deltas.

    Decoding token by token doesn't work: one character can span several tokens (byte-level BPE splits an emoji or
    a Chinese character into bytes), and a lone partial byte decodes to the replacement character U+FFFD. So
    decode all the ids so far and send what's new, holding back while the text ends in a partial character.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = []
        self.text = ""

    def add(self, new_ids, final=False):
        self.ids += new_ids
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)     # drops the stop token's text
        if text.endswith("�") and not final:
            return ""
        delta, self.text = text[len(self.text):], text
        return delta


class CompletionRequest(BaseModel):
    prompt: str | list[int]
    model: str | None = None
    max_tokens: int = 16
    temperature: float = 1.0            # OpenAI's defaults
    top_p: float = 1.0
    stream: bool = False
    stream_options: dict | None = None  # {"include_usage": true} adds a final chunk with token counts
    ignore_eos: bool = False            # benchmarks: generate exactly max_tokens (vLLM and SGLang accept it too)
    stop_after_tokens: int | None = None    # benchmarks (this server only): stop after n tokens, reserve max_tokens


def error(message, status=400):
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}}, status_code=status)


def create_app(model_path, device="cpu", dtype=torch.float32, num_blocks=512, block_size=16, max_num_seqs=32,
               max_num_tokens=2048, seed=0, prefix_caching=True, chunked_prefill=False,
               preemption=False, compile_decode=False, max_blocks_per_seq=256, split_mixed=True):
    model_path = Path(model_path)
    model_name = model_path.name
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    with open(model_path / "generation_config.json") as f:
        eos = json.load(f)["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    model = load(model_path, dtype, device)
    engine = AsyncEngine(Engine(model, num_blocks, block_size, max_num_seqs, max_num_tokens, eos, seed,
                                prefix_caching=prefix_caching, chunked_prefill=chunked_prefill,
                                preemption=preemption, compile_decode=compile_decode,
                                max_blocks_per_seq=max_blocks_per_seq, split_mixed=split_mixed))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        engine.shutdown()

    app = FastAPI(lifespan=lifespan)
    app.state.engine = engine
    app.state.tokenizer = tokenizer

    @app.get("/health")
    async def health():
        if not engine.ready.is_set():
            return JSONResponse({"status": "warming up"}, status_code=503)
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return {**engine.stats, "num_preemptions": engine.engine.scheduler.num_preemptions}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "inference-engine"}]}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_ids = tokenizer(req.prompt).input_ids if isinstance(req.prompt, str) else req.prompt
        if not prompt_ids:
            return error("prompt is empty")
        rid, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())
        outbox = engine.submit(rid, prompt_ids, req.max_tokens, req.temperature, req.top_p, req.ignore_eos,
                               req.stop_after_tokens or 0)
        accepted = await outbox.get()
        if isinstance(accepted, Exception):
            return error(str(accepted))

        def body(choice, **extra):
            return {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                    "choices": [choice] if choice else [], **extra}

        def usage(n):
            return {"prompt_tokens": len(prompt_ids), "completion_tokens": n, "total_tokens": len(prompt_ids) + n}

        async def tokens():
            """Yields (text delta, finish_reason, tokens so far); aborts the request if the client leaves early."""
            detok, n, finished = Detokenizer(tokenizer), 0, False
            try:
                while not finished:
                    item = await outbox.get()
                    if isinstance(item, Exception):
                        raise item
                    new, reason = item
                    n += len(new)
                    finished = reason is not None
                    yield detok.add(new, final=finished), reason, n
            finally:
                if not finished:                # cancelled: the client disconnected, or the engine failed
                    engine.abort(rid)

        if not req.stream:
            text, reason, n = [], None, 0
            async for delta, reason, n in tokens():
                text.append(delta)
            choice = {"index": 0, "text": "".join(text), "logprobs": None, "finish_reason": reason}
            return body(choice, usage=usage(n))

        include_usage = bool((req.stream_options or {}).get("include_usage"))

        async def sse():
            n = 0
            try:
                async for delta, reason, n in tokens():
                    if delta or reason:         # a held-back partial character sends nothing yet
                        choice = {"index": 0, "text": delta, "logprobs": None, "finish_reason": reason}
                        yield f"data: {json.dumps(body(choice))}\n\n"
            except Exception as e:              # headers are already sent: report the failure in the stream
                yield f"data: {json.dumps({'error': {'message': repr(e)}})}\n\n"
            if include_usage:
                yield f"data: {json.dumps(body(None, usage=usage(n)))}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B", help="a folder under weights/, or a path")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-num-tokens", type=int, default=2048)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--chunked-prefill", action="store_true", help="split long prompts across steps (Day 16)")
    ap.add_argument("--preemption", action="store_true", help="allocate blocks on demand, preempt when out (Day 17)")
    ap.add_argument("--compile-decode", action="store_true",
                    help="pure-decode steps replay CUDA graphs of the compiled model, per (batch, width) bucket")
    ap.add_argument("--max-blocks-per-seq", type=int, default=256,
                    help="widest block-table bucket; a decode step with a longer sequence runs eager")
    ap.add_argument("--no-split-mixed", action="store_true",
                    help="with --compile-decode, run steps that mix decodes and prefills fully eager (session 4)")
    ap.add_argument("--prefill-attention", default="sdpa", choices=["sdpa", "attend"],
                    help="prefill attention per chunk: one SDPA call (default), or the HF-style attend (blog ladder)")
    ap.add_argument("--decode-attention", default="auto", choices=["auto", "loop", "gather", "online", "triton", "triton2"],
                    help="decode attention: auto (Triton v2 on CUDA, else the gather), the gather, part A in PyTorch, Triton v1 or v2")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    import uvicorn

    model_module.DECODE_ATTENTION = args.decode_attention
    model_module.PREFILL_SDPA = args.prefill_attention == "sdpa"
    path = Path(args.model) if Path(args.model).exists() else ROOT / "weights" / args.model
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]
    app = create_app(path, args.device, dtype, args.num_blocks, args.block_size, args.max_num_seqs,
                     args.max_num_tokens, prefix_caching=not args.no_prefix_caching,
                     chunked_prefill=args.chunked_prefill, preemption=args.preemption,
                     compile_decode=args.compile_decode, max_blocks_per_seq=args.max_blocks_per_seq,
                     split_mixed=not args.no_split_mixed)
    print(f"{path.name} {dtype} on {args.device}: {args.num_blocks} blocks of {args.block_size} tokens, "
          f"max {args.max_num_seqs} sequences and {args.max_num_tokens} tokens per step", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
