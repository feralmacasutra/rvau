"""Thread-safe fan-out of engine events to WebSocket clients.

Engine code (audio threads, job threads, TTS callbacks) calls ``publish``
from any thread. Each connected client has a bounded asyncio queue; a slow
client loses its oldest *meter* frames instead of stalling the engine.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

Event = dict[str, Any]


class EventHub:
    def __init__(self, max_queue: int = 256) -> None:
        self.max_queue = max_queue
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[asyncio.Queue[Event]] = set()
        self._lock = threading.Lock()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def subscribe(self) -> asyncio.Queue[Event]:
        q: asyncio.Queue[Event] = asyncio.Queue(self.max_queue)
        with self._lock:
            self._clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        with self._lock:
            self._clients.discard(q)

    def publish(self, event: Event) -> None:
        """Any thread. Dropped silently if the server loop is not running."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._fanout, event)
        except RuntimeError:  # loop shutting down
            pass

    def _fanout(self, event: Event) -> None:
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            if q.full():
                try:
                    q.get_nowait()  # drop the oldest frame for this slow client
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)
