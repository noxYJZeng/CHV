import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from chv.retrieval_server import create_app


class FakeRetriever:
    """Raises if two searches ever overlap (like a GPU faiss index) and records batch sizes."""

    def __init__(self):
        self.lock = threading.Lock()
        self.batches = []

    def batch_search(self, queries, num=3, return_score=False):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("concurrent search")
        try:
            self.batches.append(len(queries))
            docs = [[{"contents": f"{q} doc{i}"} for i in range(num)] for q in queries]
            scores = [[1.0 - 0.1 * i for i in range(num)] for _ in queries]
            return docs, scores
        finally:
            self.lock.release()


def test_concurrent_requests_are_serialized_and_batched():
    fake = FakeRetriever()
    client = TestClient(create_app(fake, default_topk=3))

    def call(i):
        r = client.post("/retrieve", json={"query": f"q{i}", "topk": 3, "return_scores": True})
        r.raise_for_status()
        return r.json()

    with ThreadPoolExecutor(64) as pool:
        outs = list(pool.map(call, range(200)))
    for i, o in enumerate(outs):  # same shape as SEED's server: {"result": [[{"document", "score"}, ...]]}
        assert [d["document"]["contents"] for d in o["result"][0]] == [f"q{i} doc{j}" for j in range(3)]
    assert sum(fake.batches) == 200 and max(fake.batches) > 1


def test_topk_and_no_scores():
    client = TestClient(create_app(FakeRetriever(), default_topk=3))
    r = client.post("/retrieve", json={"query": "x", "topk": 2}).json()
    assert r == {"result": [[{"contents": "x doc0"}, {"contents": "x doc1"}]]}
