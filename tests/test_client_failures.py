"""A refused login or a closed socket fails the waiting request; nothing hangs."""
import asyncio
import logging
import struct

import pytest
import websockets
from websockets.frames import Close

from vkmax.client import MaxClient, MaxConnectionClosed, MaxRequestTimeout
from vkmax.packet import ProtocolError, encode_packet


class FakeConn:
    """Delivers queued frames to recv(), then behaves as scripted."""

    def __init__(self, frames=(), end=None):
        self.q = asyncio.Queue()
        for f in frames:
            self.q.put_nowait(f)
        self.end = end
        self.sent = []
        self.close_code = None
        self.close_reason = None

    async def recv(self):
        item = await self.q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        pass


def _client(conn):
    c = MaxClient()
    c._connection = conn
    c._recv_task = asyncio.get_running_loop().create_task(c._recv_loop())
    return c


def run(coro):
    return asyncio.run(coro)


def test_a_normal_close_fails_the_waiting_request():
    async def go():
        conn = FakeConn()
        c = _client(conn)
        req = asyncio.create_task(c.invoke_method(19, {"token": "SECRET-TOKEN"}, timeout=5))
        await asyncio.sleep(0.05)
        conn.close_code = 1000
        conn.q.put_nowait(websockets.exceptions.ConnectionClosedOK(Close(1000, ""), None))
        with pytest.raises(MaxConnectionClosed) as exc:
            await req
        assert exc.value.code == 1000
        assert not c._pending
        # a request made after the end fails at once, not after a timeout
        with pytest.raises(MaxConnectionClosed):
            await asyncio.wait_for(c.invoke_method(1, {}), 1)
    run(go())


def test_a_close_with_error_fails_the_waiting_request():
    async def go():
        conn = FakeConn()
        c = _client(conn)
        req = asyncio.create_task(c.invoke_method(19, {}, timeout=5))
        await asyncio.sleep(0.05)
        conn.q.put_nowait(websockets.exceptions.ConnectionClosedError(Close(1011, "boom"), None))
        with pytest.raises(MaxConnectionClosed) as exc:
            await req
        assert exc.value.code == 1011
        assert not c._pending
    run(go())


def test_cancelling_the_loop_fails_the_waiting_request():
    async def go():
        c = _client(FakeConn())
        req = asyncio.create_task(c.invoke_method(19, {}, timeout=5))
        await asyncio.sleep(0.05)
        c._recv_task.cancel()
        with pytest.raises(MaxConnectionClosed):
            await req
        assert not c._pending
    run(go())


def test_a_silent_server_times_out_and_leaves_nothing_pending():
    async def go():
        c = _client(FakeConn())
        with pytest.raises(MaxRequestTimeout):
            await c.invoke_method(19, {}, timeout=0.1)
        assert not c._pending
        c._recv_task.cancel()
    run(go())


def test_a_corrupt_body_fails_that_request_only():
    async def go():
        conn = FakeConn()
        c = _client(conn)
        first = asyncio.create_task(c.invoke_method(19, {}, timeout=5))
        second = asyncio.create_task(c.invoke_method(20, {}, timeout=5))
        await asyncio.sleep(0.05)
        seqs = sorted(c._pending)
        n = 3
        bad = struct.pack(">BBhhBBBB", 10, 1, seqs[0], 19, 0, 0, 0, n) + b"\xc1\xc1\xc1"
        conn.q.put_nowait(bad)
        with pytest.raises(ProtocolError):
            await first
        assert not second.done()
        conn.q.put_nowait(encode_packet(1, seqs[1], 20, {"ok": 1}))
        assert (await second)["payload"] == {"ok": 1}
        c._recv_task.cancel()
    run(go())


def test_a_text_frame_is_logged_by_length_only(caplog):
    async def go():
        conn = FakeConn(["a-secret-looking-text-frame"])
        c = _client(conn)
        await asyncio.sleep(0.05)
        c._recv_task.cancel()
    with caplog.at_level(logging.DEBUG):
        run(go())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "27 characters" in text and "secret" not in text


def test_nothing_in_the_logs_carries_a_payload_value(caplog):
    async def go():
        conn = FakeConn()
        c = _client(conn)
        req = asyncio.create_task(c.invoke_method(19, {"token": "TOKEN-VALUE-123"}, timeout=5))
        await asyncio.sleep(0.05)
        seq = next(iter(c._pending))
        conn.q.put_nowait(encode_packet(1, seq, 19, {"token": "REPLY-TOKEN-456"}))
        await req
        c._recv_task.cancel()
    with caplog.at_level(logging.DEBUG):
        run(go())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "opcode=19" in text
    assert "TOKEN-VALUE-123" not in text and "REPLY-TOKEN-456" not in text


def test_an_encode_error_leaves_no_orphan():
    async def go():
        c = _client(FakeConn())
        with pytest.raises(Exception):
            await c.invoke_method(19, {"bad": object()}, timeout=1)
        assert not c._pending
        c._recv_task.cancel()
    run(go())


def test_disconnect_without_login_closes_the_socket():
    async def go():
        conn = FakeConn()
        closed = []

        async def close():
            closed.append(True)

        conn.close = close
        c = _client(conn)
        await c.disconnect()  # no keepalive was ever started
        assert closed == [True]
        assert c._connection is None
    run(go())
