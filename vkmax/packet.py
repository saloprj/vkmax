"""MAX's wire format: a 10-byte header in front of an LZ4'd msgpack payload.

Until November 2026 the server also accepted a JSON document in a TEXT frame,
which is what this library sent. web.max.ru now opens the socket with
`binaryType = "arraybuffer"` and speaks the binary framing below; the JSON
dialect stopped being answered, so a connect looked like a silent drop —
the socket closed without ever replying to `hello`.

The format was read off the web client's own transport chunk
(web.max.ru/_app/immutable/chunks/*.js, its `gC`/encode pair), December 2026:

    offset  size  field
    0       1     protocol version, always 10
    1       1     cmd (0 for a request we send)
    2       2     seq, int16 BIG-endian, SIGNED
    4       2     opcode, int16 big-endian
    6       1     compression ratio; 0 means the payload is not compressed
    7       3     payload length, 24-bit big-endian
    10      ...   payload: msgpack, LZ4-block-compressed when ratio > 0

Two details are easy to get wrong and both are silent:

* `seq` is a SIGNED int16 and the client wraps it. The web client writes it
  with `DataView.setInt16`, which truncates in JavaScript; `struct` raises
  instead, so the counter must be folded into range by us. A connection that
  only sends the 30-second keepalive passes 32767 in about eleven days, so
  this is a real wrap, not a theoretical one. The folded value is what the
  server echoes back, so it is also the key a reply is matched on.

* `ratio` is not a flag but `ceil(len(raw) / len(compressed))`, and the
  decoder uses it as the output-size BOUND (`len(compressed) * ratio`), not as
  the exact size. It is therefore only ever an upper bound; the real length
  comes from LZ4 itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional
import base64
import logging
import math
import struct

import lz4.block
import msgpack

_logger = logging.getLogger(__name__)

HEADER_SIZE = 10
PROTO_VERSION = 10

# The web client compresses a payload only once it is over 32 bytes; below that
# the LZ4 block is bigger than the input. Anything we send that is not
# compressed carries ratio 0, which the server accepts — it is what the client
# itself does for every short payload.
COMPRESS_THRESHOLD = 32

# msgpack extension type 1 is a 64-bit integer, itself msgpack-encoded. The web
# client needs it because a JavaScript number cannot hold one; Python integers
# are arbitrary precision, so decoding the nested value is the whole job.
EXT_TYPE_BIGINT = 1

_MAX_PAYLOAD = (1 << 24) - 1

# `ratio` is attacker-or-corruption controlled and multiplies the declared
# length, so `length * ratio` reaches 4 GB on a frame that is only claiming to
# be well compressed. The bound is what we hand the allocator, so a frame whose
# bound is over this cap is refused outright: MAX's own payloads are chat
# pages, not gigabytes.
_MAX_DECOMPRESSED = 64 * 1024 * 1024


@dataclass
class MaxPacket:
    ver: int
    cmd: Literal[0, 1]
    opcode: int
    seq: int
    payload: Optional[dict[str, Any]]


class ProtocolError(Exception):
    """A frame we cannot parse — never a reason to treat the session as dead.

    When the header was readable before the body failed, `seq` and `opcode` say
    whose reply it was, so the receiver can fail THAT request instead of
    leaving it to wait for a reply that will never be usable.
    """

    def __init__(self, message: str, seq: Optional[int] = None,
                 opcode: Optional[int] = None):
        super().__init__(message)
        self.seq = seq
        self.opcode = opcode


def fold_seq(seq: int) -> int:
    """`seq` as the signed int16 that goes on the wire and comes back.

    The server echoes the truncated value, so a caller matching a reply must
    key on this, not on its own counter.
    """
    return ((seq + 0x8000) & 0xFFFF) - 0x8000


def _jsonable(value: Any) -> Any:
    """The decoded payload with msgpack `bin` values as base64 strings.

    msgpack has a binary type and MAX uses it — an image attachment carries a
    `previewData` thumbnail, so a chat page comes back with raw `bytes` inside
    it. JSON has no such type, so over the old JSON protocol the server could
    only ever have sent those fields as base64 text, and that is the shape
    every caller was written against: the payload is stored and forwarded as
    JSON. Left as `bytes` it raises `Object of type bytes is not JSON
    serializable` and takes the WHOLE page down with it — on stage every thread
    whose history held one image synced as an empty conversation, while its
    neighbours from the same minute were fine (thread 5380968, 2026-12-01).

    So this is not a convenience: it restores the contract the JSON dialect
    had. Keys are converted too, because a `bin` map key is just as unserializable.
    """
    if isinstance(value, (bytes, bytearray)):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, dict):
        return {_jsonable(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _ext_hook(code: int, data: bytes) -> Any:
    if code == EXT_TYPE_BIGINT:
        return msgpack.unpackb(data, strict_map_key=False)
    return msgpack.ExtType(code, data)


def encode_packet(cmd: int, seq: int, opcode: int, payload: dict[str, Any]) -> bytes:
    """One binary frame. `seq` is folded; send `fold_seq(seq)` as the reply key."""
    body = msgpack.packb(payload, use_bin_type=True)

    ratio = 0
    if len(body) > COMPRESS_THRESHOLD:
        compressed = lz4.block.compress(body, store_size=False)
        # Guard against a pathological block that is no smaller: ratio would be
        # 1 and we would pay for the round trip without shrinking anything.
        if compressed and len(compressed) < len(body):
            ratio = min(math.ceil(len(body) / len(compressed)), 255)
            if ratio > 0:
                body = compressed
            else:
                ratio = 0

    if len(body) > _MAX_PAYLOAD:
        raise ProtocolError(
            f"payload of {len(body)} bytes does not fit the 24-bit length field"
        )

    header = struct.pack(
        ">BBhhBBBB",
        PROTO_VERSION,
        cmd & 0xFF,
        fold_seq(seq),
        opcode,
        ratio,
        (len(body) >> 16) & 0xFF,
        (len(body) >> 8) & 0xFF,
        len(body) & 0xFF,
    )
    return header + body


def decode_packet(frame: bytes) -> dict[str, Any]:
    """Parse one binary frame into the dict shape the JSON protocol produced.

    Returned keys are `ver`, `cmd`, `seq`, `opcode`, `payload` — the same names
    the server used over JSON, so callers that read `packet["payload"]` keep
    working.
    """
    if len(frame) < HEADER_SIZE:
        raise ProtocolError(f"frame of {len(frame)} bytes is shorter than the header")

    ver, cmd, seq, opcode, ratio, hi, mid, lo = struct.unpack(
        ">BBhhBBBB", frame[:HEADER_SIZE]
    )
    if ver != PROTO_VERSION:
        # The web client only warns, and so do we: the rest of the frame has
        # always been readable, and refusing it would drop live messages over a
        # version bump that did not change the layout.
        _logger.warning(
            "unexpected MAX protocol version %s for opcode 0x%x", ver, opcode
        )

    length = (hi << 16) | (mid << 8) | lo
    packet: dict[str, Any] = {
        "ver": ver,
        "cmd": cmd,
        "seq": seq,
        "opcode": opcode,
        "payload": None,
    }
    if length <= 0:
        return packet

    body = frame[HEADER_SIZE:HEADER_SIZE + length]
    if len(body) != length:
        raise ProtocolError(
            f"frame declares {length} payload bytes but carries {len(body)}",
            seq=seq, opcode=opcode,
        )

    if ratio > 0:
        bound = length * ratio
        if bound > _MAX_DECOMPRESSED:
            # Refused before the allocator is asked for anything: the bound is
            # the size of the output buffer lz4 allocates up front, so
            # clamping it would still hand out _MAX_DECOMPRESSED bytes to a
            # frame that has already told us it is bigger than that.
            raise ProtocolError(
                f"frame declares up to {bound} decompressed bytes "
                f"(cap {_MAX_DECOMPRESSED})",
                seq=seq, opcode=opcode,
            )
        try:
            body = lz4.block.decompress(body, uncompressed_size=bound)
        except Exception as e:  # lz4 raises its own LZ4BlockError
            raise ProtocolError(
                f"could not decompress {length} bytes with ratio {ratio}: {e}",
                seq=seq, opcode=opcode,
            ) from e

    try:
        packet["payload"] = _jsonable(
            msgpack.unpackb(body, ext_hook=_ext_hook, strict_map_key=False, raw=False)
        )
    except Exception as e:
        raise ProtocolError(
            f"could not decode msgpack payload: {e}", seq=seq, opcode=opcode
        ) from e

    return packet
