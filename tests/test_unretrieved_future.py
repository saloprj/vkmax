"""A request whose socket dies while its frame is being written must not leave
a failed future nobody reads ("Future exception was never retrieved", logged
by asyncio as an ERROR: Sentry DIALOGBRAIN-BACKEND-35J, 02.12.2026)."""
import asyncio
import gc

import pytest
import websockets

from vkmax.client import MaxClient, MaxRequestTimeout


class _BlockingSendConn:
    """recv() ends the socket on demand; send() waits until it is told to fail."""

    def __init__(self):
        self.q = asyncio.Queue()
        self.release = asyncio.Event()
        self.send_error = None
        self.close_code = 1006
        self.close_reason = None

    async def recv(self):
        item = await self.q.get()
        raise item

    async def send(self, data):
        await self.release.wait()
        if self.send_error is not None:
            raise self.send_error

    async def close(self):
        pass


def _run_and_collect_unretrieved(scenario):
    seen = []

    async def go():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _l, ctx: seen.append(ctx.get("message", "")))
        await scenario()
        gc.collect()
        await asyncio.sleep(0)

    asyncio.run(go())
    gc.collect()
    return [m for m in seen if "never retrieved" in m]


def _client(conn):
    c = MaxClient()
    c._connection = conn
    c._recv_task = asyncio.get_running_loop().create_task(c._recv_loop())
    return c


def test_a_socket_that_dies_during_the_write_leaves_no_unread_failure():
    async def scenario():
        conn = _BlockingSendConn()
        c = _client(conn)
        req = asyncio.create_task(c.invoke_method(64, {}, timeout=5))
        await asyncio.sleep(0.05)  # the frame is being written
        # MAX drops the socket (1006): the receive loop fails every pending request...
        conn.q.put_nowait(websockets.exceptions.ConnectionClosedError(None, None))
        await asyncio.sleep(0.05)
        # ...and then the write fails too.
        conn.send_error = websockets.exceptions.ConnectionClosedError(None, None)
        conn.release.set()
        await req  # no reconnect callback: the call returns None, as before
        del req, c, conn

    assert _run_and_collect_unretrieved(scenario) == []


def test_a_write_that_times_out_after_the_socket_died_leaves_no_unread_failure():
    async def scenario():
        conn = _BlockingSendConn()
        c = _client(conn)
        req = asyncio.create_task(c.invoke_method(64, {}, timeout=0.2))
        await asyncio.sleep(0.05)
        conn.q.put_nowait(websockets.exceptions.ConnectionClosedError(None, None))
        with pytest.raises(MaxRequestTimeout):
            await req
        del req, c, conn

    assert _run_and_collect_unretrieved(scenario) == []


def test_a_retry_after_reconnect_answers_the_call():
    """The retry's reply is returned; it used to be dropped (None)."""
    async def go():
        c = MaxClient()

        class _Closed:
            async def send(self, data):
                raise websockets.exceptions.ConnectionClosedError(None, None)

        c._connection = _Closed()

        async def _reconnect():
            pass
        c.set_reconnect_callback(_reconnect)
        calls = []
        real = MaxClient.invoke_method

        async def _invoke(self, opcode, payload, retries=2, timeout=5):
            calls.append(retries)
            if retries < 2:
                return {"opcode": opcode, "payload": {"ok": True}}
            return await real(self, opcode, payload, retries, timeout)
        c.invoke_method = _invoke.__get__(c)
        assert await c.invoke_method(64, {}) == {"opcode": 64, "payload": {"ok": True}}
        assert calls == [2, 1]
    asyncio.run(go())


def test_a_keepalive_the_socket_swallowed_is_a_miss():
    async def go():
        c = MaxClient()
        c._connection = object()

        async def _none(*_a, **_k):
            return None
        c.invoke_method = _none
        with pytest.raises(Exception):
            await c._send_keepalive_packet()
    asyncio.run(go())


def test_a_retry_whose_frame_left_keeps_frame_sent_true():
    """The retry's frame was written and its reply lost: the caller must hear
    frame_sent=True (the message may be out), not the first attempt's False."""
    from vkmax.client import MaxConnectionClosed

    async def go():
        c = MaxClient()

        class _Conn:
            def __init__(self):
                self.n = 0

            async def send(self, data):
                self.n += 1
                if self.n == 1:
                    raise websockets.exceptions.ConnectionClosedError(None, None)

        c._connection = _Conn()

        async def _reconnect():
            pass
        c.set_reconnect_callback(_reconnect)
        task = asyncio.create_task(c.invoke_method(64, {}, timeout=5))
        await asyncio.sleep(0.05)  # the retry's frame is out, its reply awaited
        c._fail_pending(('MAX closed the connection (code=1006)', 1006, None))
        with pytest.raises(MaxConnectionClosed) as exc:
            await task
        assert exc.value.frame_sent is True
    asyncio.run(go())
