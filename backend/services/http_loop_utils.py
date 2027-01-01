"""Helpers seguros entre hilos y event loops para clientes HTTP asíncronos y rate limiters."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Callable, Optional
import weakref

import httpx


class LoopSafeAsyncRateLimiter:
    """Rate limiter asíncrono seguro ante múltiples hilos y event loops efímeros.

    Cada event loop obtiene su propio `asyncio.Lock` (vía WeakKeyDictionary),
    mientras que `_last_ts` se sincroniza con un `threading.Lock` compartido en el proceso.
    """

    def __init__(self, min_interval_sec: float) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._state_lock = threading.Lock()
        self._locks_by_loop: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
            weakref.WeakKeyDictionary()
        )
        self._last_ts: float = 0.0

    def _get_loop_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        with self._state_lock:
            lock = self._locks_by_loop.get(loop)
            if lock is None:
                lock = asyncio.Lock()
                self._locks_by_loop[loop] = lock
            return lock

    async def acquire(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        loop_lock = self._get_loop_lock()
        async with loop_lock:
            while True:
                with self._state_lock:
                    now = time.monotonic()
                    wait_sec = self.min_interval_sec - (now - self._last_ts)
                    if wait_sec <= 0.0:
                        self._last_ts = now
                        return
                await asyncio.sleep(wait_sec)


class LoopSafeAsyncClientPool:
    """Mantiene un `httpx.AsyncClient` independiente por cada event loop activo."""

    def __init__(self, factory: Callable[[], httpx.AsyncClient]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = (
            weakref.WeakKeyDictionary()
        )

    async def get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        with self._lock:
            client = self._clients.get(loop)
            if client is None or client.is_closed:
                client = self._factory()
                self._clients[loop] = client
            return client

    async def close_current_loop_client(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            client = self._clients.pop(loop, None)
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass
