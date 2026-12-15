"""Small Claude API client for the live pilot.

Every response is cached on disk under its request, so a run can be stopped, resumed and
re-analysed without paying twice. Large request sets go through the Message Batches API
(half price, and not held back by the account's concurrency limit).
"""
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}


def request(model, prompt, system=None, max_tokens=1024, sample=0):
    """One request. `sample` only changes the cache key, for independent re-samples."""
    params = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if system:
        params["system"] = system
    return {"params": params, "sample": sample}


class Client:
    def __init__(self, cache_dir, batch_min=100, workers=4):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set.")
        import anthropic

        self.api = anthropic.Anthropic(max_retries=10)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.batch_min, self.workers = batch_min, workers

    def _path(self, req):
        return self.cache / (hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:24] + ".json")

    def _store(self, req, msg, batch):
        text = "".join(b.text for b in msg.content if b.type == "text")
        rec = {"request": req, "text": text, "stop_reason": msg.stop_reason, "batch": batch,
               "usage": [msg.usage.input_tokens, msg.usage.output_tokens]}
        self._path(req).write_text(json.dumps(rec))
        return text

    def one(self, req):
        p = self._path(req)
        if p.exists():
            return json.loads(p.read_text())["text"]
        return self._store(req, self.api.messages.create(**req["params"]), False)

    def many(self, reqs):
        todo = {self._path(r).stem: r for r in reqs if not self._path(r).exists()}
        if len(todo) >= self.batch_min:
            batch = self.api.messages.batches.create(
                requests=[{"custom_id": k, "params": r["params"]} for k, r in todo.items()])
            print(f"batch {batch.id}: {len(todo)} requests", flush=True)
            while self.api.messages.batches.retrieve(batch.id).processing_status != "ended":
                time.sleep(20)
            for res in self.api.messages.batches.results(batch.id):
                if res.result.type == "succeeded":
                    self._store(todo[res.custom_id], res.result.message, True)
        with ThreadPoolExecutor(self.workers) as ex:  # cache hits, small sets, and failed batch items
            return list(ex.map(self.one, reqs))

    def spend(self):
        total = 0.0
        for p in self.cache.glob("*.json"):
            rec = json.loads(p.read_text())
            pin, pout = PRICES.get(rec["request"]["params"]["model"], (4.0, 20.0))
            i, o = rec["usage"]
            total += (i * pin + o * pout) / 1e6 * (0.5 if rec["batch"] else 1.0)
        return total
