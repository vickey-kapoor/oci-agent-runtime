import time

from a1agent.keepalive import KeepAlive, read_heartbeat, read_rss_bytes


def test_buffer_is_resident_and_heartbeat_stops(tmp_path):
    before = read_rss_bytes()
    keepalive = KeepAlive(32, 3600, tmp_path / "keepalive.json")
    keepalive.start()
    try:
        assert keepalive.buffer_bytes == 32 * 1024 * 1024
        assert read_rss_bytes() - before > 24 * 1024 * 1024
        beat = read_heartbeat(tmp_path / "keepalive.json")
        assert beat["running"] is True
        assert beat["buffer_bytes"] == 32 * 1024 * 1024
        assert beat["ticks"] >= 1
    finally:
        keepalive.stop()
    stopped = read_heartbeat(tmp_path / "keepalive.json")
    assert stopped["running"] is False
    assert keepalive.buffer_bytes == 0


def test_periodic_tick(tmp_path):
    path = tmp_path / "keepalive.json"
    keepalive = KeepAlive(1, 0.05, path)
    keepalive.start()
    try:
        ticks = 0
        deadline = time.time() + 2
        while time.time() < deadline:
            beat = read_heartbeat(path)
            ticks = int(beat["ticks"]) if beat else 0
            if ticks >= 2:
                break
            time.sleep(0.05)
        assert ticks >= 2
    finally:
        keepalive.stop()
