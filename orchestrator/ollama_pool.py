"""Async multi-backend, multi-slot Ollama scheduler for concurrent users and parallel A/B generation."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from dataclasses import dataclass, field


@dataclass
class PoolSlotBackend:
    """Represents one Ollama HTTP server and its configured GPU slot concurrency."""

    name: str
    url: str
    model: str
    slots: int = 1
    vision: bool = True
    active: int = 0
    total_requests: int = 0
    total_errors: int = 0
    cooldown_until: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)

    def utilization(self) -> float:
        return self.active / max(1, self.slots)

    def avg_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return round(sum(self.latencies_ms) / len(self.latencies_ms), 1)

    def record_latency(self, latency_ms: float) -> None:
        if latency_ms > 0:
            self.latencies_ms.append(float(latency_ms))
            if len(self.latencies_ms) > 40:
                del self.latencies_ms[:-40]

    def public_view(self, now: float | None = None) -> dict:
        ts = time.monotonic() if now is None else now
        return {
            "name": self.name,
            "url": self.url,
            "model": self.model,
            "slots": self.slots,
            "active": self.active,
            "vision": self.vision,
            "healthy": ts >= self.cooldown_until,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "avg_latency_ms": self.avg_latency_ms(),
        }


def parse_pool_backends(default_url: str, default_model: str) -> list[PoolSlotBackend]:
    """Parse AO_OLLAMA_POOL env (JSON list or comma specs 'url|model|slots|vision') with clean default."""
    raw = (os.environ.get("AO_OLLAMA_POOL") or "").strip()
    if raw:
        if raw.startswith("["):
            try:
                items = json.loads(raw)
                parsed: list[PoolSlotBackend] = []
                for idx, item in enumerate(items):
                    if not isinstance(item, dict) or not item.get("url"):
                        continue
                    parsed.append(
                        PoolSlotBackend(
                            name=str(item.get("name") or f"node-{idx + 1}"),
                            url=str(item["url"]).rstrip("/"),
                            model=str(item.get("model") or default_model),
                            slots=max(1, int(item.get("slots") or 1)),
                            vision=bool(item.get("vision", True)),
                        )
                    )
                if parsed:
                    return parsed
            except (ValueError, TypeError):
                pass
        parsed = []
        for idx, chunk in enumerate(raw.split(",")):
            parts = [p.strip() for p in chunk.split("|") if p.strip()]
            if not parts:
                continue
            url = parts[0].rstrip("/")
            model = parts[1] if len(parts) > 1 else default_model
            slots = max(1, int(parts[2])) if len(parts) > 2 and parts[2].isdigit() else 2
            vision = True if len(parts) <= 3 else (parts[3].lower() not in ("0", "false", "no", "text", "novision"))
            parsed.append(PoolSlotBackend(name=f"node-{idx + 1}", url=url, model=model, slots=slots, vision=vision))
        if parsed:
            return parsed

    default_slots = max(1, int(os.environ.get("AO_DIRECT_CONCURRENCY", os.environ.get("AO_DEMO_CONCURRENCY", "2"))))
    return [
        PoolSlotBackend(
            name="primary",
            url=default_url.rstrip("/"),
            model=default_model,
            slots=default_slots,
            vision=True,
        )
    ]


class OllamaPool:
    """Thread-safe + event-loop-agnostic slot scheduler across one or more Ollama GPUs."""

    def __init__(self, backends: list[PoolSlotBackend], *, max_queue_waiters: int = 16):
        if not backends:
            raise ValueError("OllamaPool requires at least one backend")
        self.backends = list(backends)
        self.max_queue_waiters = max(1, int(max_queue_waiters))
        self._lock = threading.Lock()
        self._waiting = 0

    @classmethod
    def from_env(cls, default_url: str, default_model: str, *, max_queue_waiters: int = 16) -> "OllamaPool":
        return cls(parse_pool_backends(default_url, default_model), max_queue_waiters=max_queue_waiters)

    def total_slots(self) -> int:
        return sum(b.slots for b in self.backends)

    def reserve_waiter(self) -> tuple[bool, int]:
        """Reserve a spot in the waiting queue; returns (accepted, 1-based queue_position)."""
        with self._lock:
            if self._waiting >= self.max_queue_waiters:
                return False, self._waiting
            self._waiting += 1
            return True, self._waiting

    def release_waiter(self) -> None:
        with self._lock:
            self._waiting = max(0, self._waiting - 1)

    def try_acquire_now(
        self,
        *,
        need_vision: bool = False,
        exclude_names: tuple[str, ...] = (),
        prefer_name: str | None = None,
    ) -> PoolSlotBackend | None:
        """Pick least-loaded available backend supporting need_vision without blocking."""
        now = time.monotonic()
        with self._lock:
            eligible = [b for b in self.backends if (not need_vision or b.vision) and b.name not in exclude_names]
            if not eligible and exclude_names:
                # Fallback if excluding one backend leaves none (e.g., single-backend A/B mode).
                eligible = [b for b in self.backends if not need_vision or b.vision]
            if not eligible:
                eligible = list(self.backends)
            healthy_free = [b for b in eligible if b.active < b.slots and now >= b.cooldown_until]
            pool = healthy_free or [b for b in eligible if b.active < b.slots and now - b.cooldown_until > -2.0]
            if not pool and all(now < b.cooldown_until for b in eligible):
                # Do not stall forever if every backend recently tripped cooldown.
                pool = [b for b in eligible if b.active < b.slots]
            if not pool:
                return None
            pool.sort(key=lambda b: (0 if b.name == prefer_name else 1, b.utilization(), b.active, b.avg_latency_ms()))
            chosen = pool[0]
            chosen.active += 1
            chosen.total_requests += 1
            return chosen

    async def acquire_async(
        self,
        *,
        need_vision: bool = False,
        exclude_names: tuple[str, ...] = (),
        prefer_name: str | None = None,
        timeout: float = 45.0,
    ) -> PoolSlotBackend | None:
        """Asynchronously wait for a free GPU slot without tying up threadpool OS threads."""
        deadline = time.monotonic() + max(0.5, float(timeout))
        while True:
            slot = self.try_acquire_now(
                need_vision=need_vision,
                exclude_names=exclude_names,
                prefer_name=prefer_name,
            )
            if slot is not None:
                return slot
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(0.03)

    def release(self, backend: PoolSlotBackend | None, *, latency_ms: float = 0.0, failed: bool = False) -> None:
        if backend is None:
            return
        now = time.monotonic()
        with self._lock:
            backend.active = max(0, backend.active - 1)
            if latency_ms > 0:
                backend.record_latency(latency_ms)
            if failed:
                backend.total_errors += 1
                if len(self.backends) > 1:
                    backend.cooldown_until = now + 8.0

    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            return {
                "total_slots": sum(b.slots for b in self.backends),
                "active_slots": sum(b.active for b in self.backends),
                "waiting": self._waiting,
                "max_queue_waiters": self.max_queue_waiters,
                "backends": [b.public_view(now) for b in self.backends],
            }
