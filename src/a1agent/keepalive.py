"""Resident memory and a light periodic tick.

Oracle Cloud can reclaim an Always Free Ampere instance that sits idle.
This holds a configurable RAM buffer (default 2560 MB) and, on an interval,
rewrites a heartbeat file, dirties a window of that buffer, and hashes it.
The buffer is filled with non-zero bytes because Linux can leave a
zero-filled allocation uncommitted, which would not show up as used RAM.

The buffer is real RSS. One worker holds it. A second worker is refused
by the pidfile so the VM does not allocate the buffer twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_PAGE = 4096
_WINDOW = 1024 * 1024


def read_rss_bytes() -> int:
    try:
        parts = Path("/proc/self/statm").read_text(encoding="utf-8").split()
        page = os.sysconf("SC_PAGE_SIZE")
        return int(parts[1]) * int(page)
    except (OSError, ValueError, IndexError):
        return 0


def read_heartbeat(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


class KeepAlive:
    def __init__(self, megabytes: int, interval_s: float, heartbeat_path: Path):
        if megabytes < 0:
            raise ValueError("megabytes must be >= 0")
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self.requested_mb = megabytes
        self.megabytes = megabytes
        self.interval_s = interval_s
        self.heartbeat_path = Path(heartbeat_path)
        self._buf: bytearray | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ticks = 0
        self._lock = threading.Lock()

    @property
    def buffer_bytes(self) -> int:
        buf = self._buf
        return 0 if buf is None else len(buf)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        started = time.monotonic()
        self._allocate()
        logger.info(
            "keepalive buffer ready: %s MB in %.1fs (requested %s MB)",
            self.megabytes,
            time.monotonic() - started,
            self.requested_mb,
        )
        self._tick()
        self._thread = threading.Thread(target=self._loop, name="a1agent-keepalive", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._thread = None
        self._write_heartbeat(self._ticks, running=False)
        self._buf = None

    def _allocate(self) -> None:
        if self.requested_mb == 0:
            self._buf = bytearray()
            self.megabytes = 0
            return
        megabytes = self.requested_mb
        while True:
            try:
                # Non-zero fill commits RSS. A zeroed bytearray can stay virtual.
                self._buf = bytearray(b"\x01") * (megabytes * 1024 * 1024)
            except MemoryError:
                logger.warning("could not allocate keepalive buffer of %s MB", megabytes)
                if megabytes < 256:
                    raise MemoryError(
                        f"unable to allocate a keepalive buffer (wanted {self.requested_mb} MB)"
                    ) from None
                megabytes //= 2
                continue
            if megabytes != self.requested_mb:
                logger.error(
                    "holding %s MB instead of the requested %s MB",
                    megabytes,
                    self.requested_mb,
                )
            self.megabytes = megabytes
            return

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._tick()
            except Exception:
                logger.exception("keepalive tick failed")

    def _tick(self) -> None:
        with self._lock:
            tick = self._ticks
        self._touch_window(tick)
        with self._lock:
            self._ticks += 1
            done = self._ticks
        self._write_heartbeat(done, running=True)

    def _touch_window(self, tick: int) -> None:
        buf = self._buf
        if not buf:
            return
        window = min(len(buf), _WINDOW)
        start = (tick * window) % len(buf)
        end = min(start + window, len(buf))
        for offset in range(start, end, _PAGE):
            buf[offset] ^= 0x01
        digest = hashlib.sha256(bytes(buf[start:end:_PAGE])).digest()
        # Keep the digest live so a later optimizer cannot drop the hash.
        buf[start] = digest[0]

    def _write_heartbeat(self, ticks: int, running: bool) -> None:
        payload = {
            "unix": time.time(),
            "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "buffer_bytes": self.buffer_bytes,
            "requested_mb": self.requested_mb,
            "rss_bytes": read_rss_bytes(),
            "ticks": ticks,
            "interval_s": self.interval_s,
            "running": running,
            "pid": os.getpid(),
        }
        self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.heartbeat_path.with_suffix(self.heartbeat_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(self.heartbeat_path)
