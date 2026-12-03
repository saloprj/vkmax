import asyncio
import itertools
import logging
import uuid
from typing import Any, Callable, Optional

import aiohttp
import websockets
from websockets.asyncio.client import ClientConnection

from functools import wraps

from .packet import ProtocolError, encode_packet, decode_packet, fold_seq

WS_HOST = "wss://api.oneme.ru/websocket"
# The protocol version now travels in the binary header (packet.PROTO_VERSION);
# this was the `ver` field of the old JSON document and is no longer sent.
RPC_VERSION = 11
APP_VERSION = "26.2.2"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"

_logger = logging.getLogger(__name__)

# How long a request waits for its reply before it fails. A server that
# accepts the socket and then never answers (or a refusal that arrives as a
# close) must not leave the caller waiting for ever.
DEFAULT_REQUEST_TIMEOUT = 30.0


class MaxConnectionClosed(Exception):
    """The socket ended while a request was waiting for its reply.

    `code` and `reason` are the WebSocket close frame's, or None when the
    socket went away without one.
    """

    def __init__(self, message: str, code: Optional[int] = None,
                 reason: Optional[str] = None, frame_sent: bool = True):
        super().__init__(message)
        self.code = code
        self.reason = reason
        # False only when the request failed before its frame was written
        # (the connection was already known to be closed): that request
        # definitely did not reach MAX. True means it may have.
        self.frame_sent = frame_sent


class MaxRequestTimeout(TimeoutError):
    """No reply to a request within its timeout (or the write did not finish)."""


def ensure_connected(method: Callable):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if self._connection is None:
            raise RuntimeError("WebSocket not connected. Call .connect() first.")
        return method(self, *args, **kwargs)

    return wrapper


def _raise_on_error(response: Optional[dict]) -> None:
    """A reply with no payload, or one that carries an error, is a failure."""
    payload = (response or {}).get("payload")
    if payload is None:
        raise ProtocolError("MAX replied with no payload")
    if "error" in payload:
        raise Exception(payload["error"])


class MaxClient:
    def __init__(self):
        self._connection: Optional[ClientConnection] = None
        self._http_pool: Optional[aiohttp.ClientSession] = None
        self._is_logged_in: bool = False
        self._device_id: Optional[str] = None
        self._seq = itertools.count(1)
        self._keepalive_task: Optional[asyncio.Task] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._incoming_event_callback = None
        self._reconnect_callback = None
        self._pending = {}
        self._video_pending = {}
        self._file_pending = {}
        self._background_tasks: set = set()
        # Set when the receive loop ends; a request made after that fails at
        # once instead of waiting on a loop that is no longer there.
        self._closed_info: Optional[tuple] = None
        self._last_close: Optional[BaseException] = None

    # --- WebSocket connection management ---

    async def connect(self):
        if self._connection:
            raise Exception("Already connected")

        self._closed_info = None
        self._last_close = None
        _logger.info(f'Connecting to {WS_HOST}...')
        self._connection = await websockets.connect(
            WS_HOST,
            origin=websockets.Origin('https://web.max.ru'),
            user_agent_header=USER_AGENT
        )

        self._recv_task = asyncio.create_task(self._recv_loop())
        _logger.info('Connected. Receive task started.')
        return self._connection

    @ensure_connected
    async def disconnect(self):
        # A client that never logged in has no keepalive task: stopping it
        # used to raise here, before the socket was closed, so every failed
        # login left its connection and receive task behind.
        if self._keepalive_task:
            await self._stop_keepalive_task()
        if self._recv_task:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            except Exception:
                # The loop's own failure is already on the pending futures.
                pass
        await self._connection.close()
        self._connection = None
        if self._http_pool:
            await self._http_pool.close()
            self._http_pool = None

    @ensure_connected
    async def invoke_method(self, opcode: int, payload: dict[str, Any],
                            retries: int = 2,
                            timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT):
        """Send a request and wait for its reply.

        Raises MaxConnectionClosed when the socket ends first and
        MaxRequestTimeout after `timeout` seconds (None waits for ever). The
        request payload is never logged: opcode 19 carries the login token.
        """
        if self._closed_info is not None:
            # A fresh exception per call: re-raising one stored instance
            # would pile every caller's traceback onto it for ever.
            message, code, reason = self._closed_info
            raise MaxConnectionClosed(message, code, reason, frame_sent=False)

        seq = next(self._seq)
        # A reply carries the int16 the frame carried, not our counter, so the
        # folded value is what a pending future must be keyed on.
        wire_seq = fold_seq(seq)

        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        future = loop.create_future()
        self._pending[wire_seq] = future
        # False until the write has returned; every exception that leaves
        # after that point says the frame may have reached MAX.
        frame_sent = False
        try:
            frame = encode_packet(cmd=0, seq=seq, opcode=opcode, payload=payload)
            _logger.info(f'-> REQUEST: opcode={opcode} seq={wire_seq} size={len(frame)}')
            try:
                # The write is under the same bound as the wait for the reply.
                await asyncio.wait_for(self._connection.send(frame), timeout)
            except asyncio.TimeoutError:
                raise MaxRequestTimeout(
                    f'write of opcode {opcode} (seq {wire_seq}) did not finish in {timeout}s'
                ) from None
            except websockets.exceptions.ConnectionClosed:
                _logger.warning('got ws disconnect in invoke_method')
                # Let go of this attempt's entry before the retry registers
                # its own under a new seq.
                self._pending.pop(wire_seq, None)
                if self._reconnect_callback:
                    _logger.info('reconnecting')
                    await self._reconnect_callback()
                    if retries > 0:
                        _logger.info('retrying invoke_method after reconnect')
                        # The retry's reply is the answer to this call; it
                        # was dropped before, and a retry that worked read as
                        # a dead socket (None) to the caller.
                        try:
                            return await self.invoke_method(opcode, payload, retries - 1, timeout)
                        except Exception as retry_err:
                            # The retry set frame_sent for ITS frame; the
                            # handler below must not overwrite it with this
                            # attempt's (False: this frame never left).
                            retry_err._vkmax_frame_sent_final = True
                            raise
                # No retry: None, which callers read as "the socket is dead"
                # (a documented answer they handle; not turned into a raise).
                return None

            frame_sent = True
            remaining = None if deadline is None else max(0.0, deadline - loop.time())
            try:
                response = await asyncio.wait_for(future, remaining)
            except asyncio.TimeoutError:
                raise MaxRequestTimeout(
                    f'no reply to opcode {opcode} (seq {wire_seq}) in {timeout}s'
                ) from None
            _logger.info(
                f'<- RESPONSE: opcode={response.get("opcode")} seq={response.get("seq")}'
            )
            return response
        except Exception as err:
            if not getattr(err, '_vkmax_frame_sent_final', False):
                err.frame_sent = frame_sent
            raise
        finally:
            # Whatever happened (encode error, timeout, cancellation), this
            # entry must not outlive the call.
            if self._pending.get(wire_seq) is future:
                del self._pending[wire_seq]
            # The receive loop may have failed this future while the call was
            # still writing (the socket died mid-write), and the call then left
            # without awaiting it: read its exception here, or asyncio reports
            # "Future exception was never retrieved" when it is collected.
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    async def set_callback(self, function):
        import warnings
        warnings.warn('switch to set_packet_callback', category=DeprecationWarning)
        self.set_packet_callback(function)

    def set_packet_callback(self, function):
        if not asyncio.iscoroutinefunction(function):
            raise TypeError('callback must be async')
        self._incoming_event_callback = function

    def set_reconnect_callback(self, function):
        if not asyncio.iscoroutinefunction(function):
            raise TypeError('callback must be async')
        self._reconnect_callback = function

    def _fail_pending(self, info: tuple) -> None:
        """Fail every request still waiting, so no caller hangs on a dead loop.
        Each future gets its own exception object."""
        message, code, reason = info
        for table in (self._pending, self._video_pending, self._file_pending):
            for future in list(table.values()):
                if not future.done():
                    future.set_exception(MaxConnectionClosed(message, code, reason))
            table.clear()

    async def _recv_loop(self):
        info: tuple = ('MAX connection ended before the reply arrived', None, None)
        try:
            await self._recv_frames()
        except asyncio.CancelledError:
            info = ('receive loop cancelled', None, None)
            raise
        except BaseException as err:
            rcvd = getattr(err, 'rcvd', None)
            code = getattr(rcvd, 'code', None)
            reason = getattr(rcvd, 'reason', None) or None
            info = (f'receive loop failed: {type(err).__name__} (code={code})',
                    code, reason)
            raise
        else:
            conn = self._connection
            rcvd = getattr(self._last_close, 'rcvd', None)
            code = getattr(rcvd, 'code', None) or getattr(conn, 'close_code', None)
            reason = getattr(rcvd, 'reason', None) or getattr(conn, 'close_reason', None)
            info = (f'MAX closed the connection (code={code})', code, reason)
        finally:
            self._closed_info = info
            self._fail_pending(info)

    async def _recv_frames(self):
        while True:
            try:
                frame = await self._connection.recv()
                if isinstance(frame, str):
                    # MAX stopped answering the JSON dialect in November 2026;
                    # a TEXT frame now means something we do not understand.
                    # Length only: it could be anything, including a token.
                    _logger.warning(
                        f'ignoring a TEXT frame of {len(frame)} characters: MAX speaks binary'
                    )
                    continue
                packet = decode_packet(frame)

            except asyncio.CancelledError:
                _logger.info('receiver cancelled')
                raise

            except websockets.exceptions.ConnectionClosedError as err:
                self._last_close = err
                _logger.warning('got ws disconnect in receiver')
                if not self._is_logged_in:
                    # Nobody to reconnect for; the waiting requests are failed
                    # with the close code when this loop ends.
                    return
                if self._reconnect_callback:
                    _logger.info('reconnecting')
                    _task = asyncio.create_task(self._reconnect_callback())
                    self._background_tasks.add(_task)
                    _task.add_done_callback(self._background_tasks.discard)
                return

            except websockets.exceptions.ConnectionClosedOK as err:
                self._last_close = err
                # this probably means that user logged out
                _logger.warning('connection closed')
                return

            except ProtocolError as err:
                _logger.warning(f'could not decode packet: {err}')
                # The header was readable, so we know whose reply this was:
                # fail that request now rather than let it wait for a reply
                # that will never be usable.
                future = self._pending.pop(err.seq, None) if err.seq is not None else None
                if future and not future.done():
                    future.set_exception(err)
                continue

            seq = packet["seq"]
            future = self._pending.pop(seq, None)
            if future:
                if not future.done():  # a timed-out request may already be gone
                    future.set_result(packet)
                continue

            # No request is waiting for this seq: a server push, or the reply
            # to a request that already timed out. Opcode and seq only.
            _logger.debug(f'unsolicited frame: opcode={packet.get("opcode")} seq={seq}')

            if packet.get("opcode") == 136:
                payload = packet.get("payload") or {}
                future = None

                if "videoId" in payload:
                    future = self._video_pending.pop(payload["videoId"], None)
                elif "fileId" in payload:
                    future = self._file_pending.pop(payload["fileId"], None)

                if future and not future.done():
                    future.set_result(None)

            if self._incoming_event_callback:
                _task = asyncio.create_task(self._incoming_event_callback(self, packet))
                self._background_tasks.add(_task)
                _task.add_done_callback(self._background_tasks.discard)

    # --- Keepalive system

    @ensure_connected
    async def _send_keepalive_packet(self):
        response = await self.invoke_method(
            opcode=1,
            payload={"interactive": False}
        )
        if response is None:
            # invoke_method answers None when the socket died under the
            # write: that is a miss, not a ping that went through.
            raise MaxConnectionClosed('keepalive could not be written: the socket is closed',
                                      frame_sent=False)

    @ensure_connected
    async def _keepalive_loop(self):
        _logger.info(f'keepalive task started')
        misses = 0
        try:
            while True:
                try:
                    await self._send_keepalive_packet()
                    misses = 0
                except Exception as err:
                    # Any failure is a miss (a corrupt reply included). One
                    # miss can be a slow reply behind a big fetch; two in a
                    # row is a half-open socket: close it, so the receive
                    # loop ends and whoever owns the session reconnects.
                    misses += 1
                    _logger.warning(f'keepalive missed ({type(err).__name__}), {misses} in a row')
                    if misses >= 2:
                        conn = self._connection
                        if conn is not None:
                            try:
                                await conn.close()
                            except Exception:
                                pass
                        return
                await asyncio.sleep(30)
        except asyncio.CancelledError:
            _logger.info('keepalive task stopped')
            return

    @ensure_connected
    async def _start_keepalive_task(self):
        if self._keepalive_task:
            raise Exception('Keepalive task already started')

        self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        return

    async def _stop_keepalive_task(self):
        if not self._keepalive_task:
            raise Exception('Keepalive task is not running')

        self._keepalive_task.cancel()
        self._keepalive_task = None
        return

    # --- Authentication ---

    @ensure_connected
    async def _send_hello_packet(self, device_id: Optional[str] = None,
                                 timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT):
        self._device_id = device_id or f'{uuid.uuid4()}'
        return await self.invoke_method(
            opcode=6,
            payload={
                "userAgent": {
                    "deviceType": "WEB",
                    "locale": "ru",
                    "deviceLocale": "ru",
                    "osVersion": "Linux",
                    "deviceName": "Chrome",
                    "headerUserAgent": USER_AGENT,
                    "appVersion": APP_VERSION,
                    "screen": "1080x1920 1.0x",
                    "timezone": "Europe/Moscow"
                },
                "deviceId": self._device_id,
            },
            timeout=timeout,
        )

    @ensure_connected
    async def send_code(self, phone: str) -> str:
        """:returns: Login token."""
        await self._send_hello_packet()
        start_auth_response = await self.invoke_method(
            opcode=17,
            payload={
                "phone": phone,
                "type": "START_AUTH",
                "language": "ru"
            }
        )
        return start_auth_response["payload"]["token"]

    @ensure_connected
    async def sign_in(self, sms_token: str, sms_code: int):
        """
        Auth token for further login is at ['payload']['tokenAttrs']['LOGIN']['token']
        :param login_token: Must be obtained via `send_code`.
        """
        verification_response = await self.invoke_method(
            opcode=18,
            payload={
                "token": sms_token,
                "verifyCode": str(sms_code),
                "authTokenType": "CHECK_CODE"
            }
        )

        _raise_on_error(verification_response)

        _logger.info('Successfully logged in')

        self._is_logged_in = True
        await self._start_keepalive_task()

        return verification_response

    @ensure_connected
    async def login_by_token(self, token: str, device_id: Optional[str] = None,
                             timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT):
        """`timeout` bounds EACH of the two requests (hello, login); a caller
        that wants one bound over the whole login passes None and wraps the
        call itself."""
        await self._send_hello_packet(device_id, timeout=timeout)
        _logger.info("using session")
        login_response = await self.invoke_method(
            opcode=19,
            payload={
                "interactive": True,
                "token": token,
                "chatsCount": 40,
                "chatsSync": 0,
                "contactsSync": 0,
                "presenceSync": -1,
                "draftsSync": 0
            },
            timeout=timeout,
        )

        _raise_on_error(login_response)

        _logger.info('Successfully logged in')

        self._is_logged_in = True
        await self._start_keepalive_task()

        return login_response

    @property
    def device_id(self) -> Optional[str]:
        return self._device_id
