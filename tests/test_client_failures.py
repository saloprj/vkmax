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


def test_a_reply_with_no_waiter_goes_to_the_event_callback_without_logging_its_payload(caplog):
    async def go():
        conn = FakeConn()
        c = _client(conn)
        seen = []

        async def cb(client, packet):
            seen.append(packet)

        c.set_packet_callback(cb)
        with pytest.raises(MaxRequestTimeout):
            await c.invoke_method(19, {}, timeout=0.05)
        conn.q.put_nowait(encode_packet(1, 1, 19, {"token": "LATE-SECRET"}))
        await asyncio.sleep(0.1)
        assert len(seen) == 1  # nothing is swallowed by seq
        c._recv_task.cancel()
    with caplog.at_level(logging.DEBUG):
        run(go())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "unsolicited frame: opcode=19 seq=1" in text and "LATE-SECRET" not in text


def test_every_failure_after_the_write_says_the_frame_was_sent():
    async def go():
        conn = FakeConn()
        c = _client(conn)
        req = asyncio.create_task(c.invoke_method(64, {}, timeout=5))
        await asyncio.sleep(0.05)
        seq = next(iter(c._pending))
        bad = struct.pack(">BBhhBBBB", 10, 1, seq, 64, 0, 0, 0, 3) + b"\xc1\xc1\xc1"
        conn.q.put_nowait(bad)
        with pytest.raises(ProtocolError) as e:
            await req
        assert e.value.frame_sent is True
        c._recv_task.cancel()
    run(go())


def test_a_blocked_write_is_bounded_and_not_marked_sent():
    class Blocked(FakeConn):
        async def send(self, data):
            await asyncio.sleep(3600)

    async def go():
        c = _client(Blocked())
        with pytest.raises(MaxRequestTimeout) as e:
            await asyncio.wait_for(c.invoke_method(64, {}, timeout=0.1), 2)
        assert e.value.frame_sent is False
        assert not c._pending
        c._recv_task.cancel()
    run(go())


def test_an_encode_error_is_not_marked_sent():
    async def go():
        c = _client(FakeConn())
        with pytest.raises(Exception) as e:
            await c.invoke_method(19, {"bad": object()}, timeout=1)
        assert e.value.frame_sent is False
        c._recv_task.cancel()
    run(go())


def test_each_failure_is_a_fresh_exception_with_frame_sent_marked():
    async def go():
        conn = FakeConn()
        c = _client(conn)
        a = asyncio.create_task(c.invoke_method(19, {}, timeout=5))
        b = asyncio.create_task(c.invoke_method(20, {}, timeout=5))
        await asyncio.sleep(0.05)
        conn.q.put_nowait(websockets.exceptions.ConnectionClosedOK(Close(1000, ""), None))
        ea = await asyncio.gather(a, return_exceptions=True)
        eb = await asyncio.gather(b, return_exceptions=True)
        assert ea[0] is not eb[0]
        assert ea[0].frame_sent is True
        with pytest.raises(MaxConnectionClosed) as e1:
            await c.invoke_method(1, {})
        with pytest.raises(MaxConnectionClosed) as e2:
            await c.invoke_method(1, {})
        assert e1.value is not e2.value and e1.value.frame_sent is False
        with pytest.raises(MaxRequestTimeout) as t:
            c2 = _client(FakeConn())
            await c2.invoke_method(19, {}, timeout=0.05)
        assert t.value.frame_sent is True
    run(go())


def test_login_passes_the_callers_timeout_to_both_requests():
    async def go():
        c = MaxClient()
        c._connection = FakeConn()
        seen = []

        async def fake(opcode, payload, retries=2, timeout=30.0):
            seen.append((opcode, timeout))
            return {"payload": {"profile": {}}, "opcode": opcode, "seq": 1}

        c.invoke_method = fake

        async def noop():
            return None

        c._start_keepalive_task = noop
        await c.login_by_token("TOK", "dev", timeout=None)
        assert seen == [(6, None), (19, None)]
    run(go())


def test_login_does_not_log_the_phone(caplog):
    async def go():
        c = MaxClient()
        c._connection = FakeConn()

        async def fake(opcode, payload, retries=2, timeout=30.0):
            return {"payload": {"profile": {"contact": {"phone": "+79990001122"}}}}

        async def noop():
            return None

        c.invoke_method = fake
        c._start_keepalive_task = noop
        await c.login_by_token("TOK", "dev")
    with caplog.at_level(logging.DEBUG):
        run(go())
    assert "79990001122" not in "\n".join(r.getMessage() for r in caplog.records)


def _keepalive_run(results):
    """Run the keepalive loop with the scripted outcomes of each ping."""
    async def go():
        conn = FakeConn()
        closed = []

        async def close():
            closed.append(1)

        conn.close = close
        c = MaxClient()
        c._connection = conn
        import itertools
        script = itertools.chain(results, itertools.repeat(None))

        async def ping(*a, **k):
            r = next(script)
            if isinstance(r, BaseException):
                raise r

        c._send_keepalive_packet = ping
        real_sleep = asyncio.sleep

        async def fast(_):
            await real_sleep(0)

        import vkmax.client as mod
        orig = mod.asyncio.sleep
        mod.asyncio.sleep = fast
        try:
            task = asyncio.create_task(c._keepalive_loop())
            await real_sleep(0.1)
            done = task.done()
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        finally:
            mod.asyncio.sleep = orig
        return closed, done
    return run(go())


def test_one_missed_keepalive_does_not_close_the_socket():
    closed, _ = _keepalive_run([MaxRequestTimeout("x"), None, None, None])
    assert closed == []


def test_two_missed_keepalives_in_a_row_close_it_and_end_the_task():
    closed, done = _keepalive_run([MaxRequestTimeout("x"), MaxRequestTimeout("x")])
    assert closed == [1] and done


def test_a_corrupt_keepalive_reply_counts_as_a_miss_and_does_not_kill_the_task():
    closed, done = _keepalive_run([ProtocolError("bad"), None, None])
    assert closed == [] and not done
    closed, done = _keepalive_run([ProtocolError("bad"), ProtocolError("bad")])
    assert closed == [1] and done
