"""Thread-safe, batching front end for SEED's E5 retriever, with the same ``/retrieve`` API.

SEED's ``examples/search/retriever/retrieval_server.py`` serves every request on its own thread. A
GPU faiss index is not thread-safe: concurrent searches crash it with
``Faiss assertion 'p + size == head_' failed in StackDeviceMemory::returnAlloc`` (observed on ICE).
Here a single worker thread owns the encoder and the index; requests queue up and are answered in
batches with ``DenseRetriever.batch_search``, which is also much faster than one query at a time.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import queue
import threading
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    topk: Optional[int] = None
    return_scores: bool = False


class Batcher:
    def __init__(self, retriever, default_topk: int, max_batch: int = 256, wait_s: float = 0.005):
        self.retriever, self.default_topk = retriever, default_topk
        self.max_batch, self.wait_s = max_batch, wait_s
        self.q: "queue.Queue" = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, query: str, topk: Optional[int], loop: asyncio.AbstractEventLoop) -> asyncio.Future:
        fut = loop.create_future()
        self.q.put((query, topk or self.default_topk, fut, loop))
        return fut

    def _loop(self) -> None:
        while True:
            items = [self.q.get()]
            try:
                while len(items) < self.max_batch:
                    items.append(self.q.get(timeout=self.wait_s))
            except queue.Empty:
                pass
            k = max(it[1] for it in items)
            try:
                docs, scores = self.retriever.batch_search([it[0] for it in items], num=k, return_score=True)
                outs = [(d[:it[1]], s[:it[1]], None) for it, d, s in zip(items, docs, scores)]
            except Exception as e:  # report to every waiting request instead of killing the worker
                outs = [(None, None, e)] * len(items)
            for (_, _, fut, loop), out in zip(items, outs):
                loop.call_soon_threadsafe(_resolve, fut, out)


def _resolve(fut: asyncio.Future, out) -> None:
    if fut.done():
        return
    docs, scores, err = out
    if err is not None:
        fut.set_exception(err)
    else:
        fut.set_result((docs, scores))


def create_app(retriever, default_topk: int = 3, max_batch: int = 256) -> FastAPI:
    app = FastAPI()
    batcher = Batcher(retriever, default_topk, max_batch=max_batch)

    @app.post("/retrieve")
    async def retrieve(request: QueryRequest):
        docs, scores = await batcher.submit(request.query, request.topk, asyncio.get_running_loop())
        if request.return_scores:  # same response shape as SEED's server
            return {"result": [[{"document": d, "score": float(s)} for d, s in zip(docs, scores)]]}
        return {"result": [list(docs)]}

    return app


def _load_seed_server():
    path = Path(__file__).resolve().parents[1] / "examples/search/retriever/retrieval_server.py"
    spec = importlib.util.spec_from_file_location("seed_retrieval_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _chunked_index_to_gpu(index, co=None, chunk: int = 1_000_000):
    """Same result as SEED's ``index_cpu_to_all_gpus`` (fp16 flat index, one GPU), but the vectors are
    added in chunks. The one-shot copy needs the fp32 vectors on the device as well and fails on an 80 GB
    H100 (job 6349898: 32 GB TemporaryMemoryOverflow on an empty GPU). Without reserveMemory (not exposed
    by the installed faiss) each add reallocates, so the peak is about twice the fp16 index (~64 GB)."""
    import faiss

    res = faiss.StandardGpuResources()
    cfg = faiss.GpuIndexFlatConfig()
    cfg.useFloat16, cfg.device = True, 0
    gpu = faiss.GpuIndexFlat(res, index.d, index.metric_type, cfg)
    if hasattr(gpu, "reserveMemory"):
        gpu.reserveMemory(index.ntotal)
    for i in range(0, index.ntotal, chunk):
        gpu.add(index.reconstruct_n(i, min(chunk, index.ntotal - i)))
    gpu.chv_resources = res  # keep the resources alive with the index
    return gpu


def _small_gpu(limit_gb: float = 100.0) -> bool:
    """One visible GPU under 100 GB (H100). With several visible GPUs SEED's loader shards the index across
    them (``co.shard = True``, ~8 GB fp16 per GPU on 4 GPUs), which fits without the chunked copy."""
    import torch

    return torch.cuda.device_count() == 1 and torch.cuda.get_device_properties(0).total_memory < limit_gb * 2**30


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index_path", required=True)
    ap.add_argument("--corpus_path", required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--retriever_name", default="e5")
    ap.add_argument("--retriever_model", default="intfloat/e5-base-v2")
    ap.add_argument("--faiss_gpu", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max_batch", type=int, default=256)
    args = ap.parse_args()

    import uvicorn

    rs = _load_seed_server()
    if args.faiss_gpu and _small_gpu():  # one H100; H200 or several GPUs keep SEED's loader unchanged
        rs.faiss.index_cpu_to_all_gpus = _chunked_index_to_gpu
        print("faiss: chunked fp16 load (GPU < 100 GB)", flush=True)
    config = rs.Config(retrieval_method=args.retriever_name, index_path=args.index_path, corpus_path=args.corpus_path,
                       retrieval_topk=args.topk, faiss_gpu=args.faiss_gpu, retrieval_model_path=args.retriever_model,
                       retrieval_pooling_method="mean", retrieval_query_max_length=256, retrieval_use_fp16=True,
                       retrieval_batch_size=512)  # same settings as SEED's server
    app = create_app(rs.get_retriever(config), default_topk=args.topk, max_batch=args.max_batch)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
