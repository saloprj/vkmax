"""The decompression cap, tested where it acts: before lz4 is asked to allocate."""
import struct

import lz4.block
import msgpack
import pytest

from vkmax import packet
from vkmax.packet import ProtocolError, decode_packet, encode_packet


def _frame(ratio: int, body: bytes, opcode: int = 19, seq: int = 7) -> bytes:
    n = len(body)
    header = struct.pack(">BBhhBBBB", 10, 1, seq, opcode, ratio,
                         (n >> 16) & 0xFF, (n >> 8) & 0xFF, n & 0xFF)
    return header + body


def test_a_declared_size_over_the_cap_is_refused_without_decompressing(monkeypatch):
    # 300 KB at ratio 255 declares ~76 MB of output, over the 64 MB cap. The
    # body is not even valid LZ4: if the cap did not act first, lz4 would be
    # called (and, with a real block, would allocate the buffer).
    calls = []
    monkeypatch.setattr(lz4.block, "decompress", lambda *a, **k: calls.append(a))
    assert 300_000 * 255 > packet._MAX_DECOMPRESSED
    with pytest.raises(ProtocolError, match="cap") as exc:
        decode_packet(_frame(255, b"\x00" * 300_000))
    assert calls == [], "lz4 must not be reached for a frame over the cap"
    assert (exc.value.seq, exc.value.opcode) == (7, 19)


def test_the_cap_is_judged_on_the_bound_not_on_the_frame_size(monkeypatch):
    # Same 300 KB body, ratio 1: bound 300 KB, well under the cap, so lz4 IS
    # asked (and refuses the garbage). The cap is about length * ratio.
    seen = []
    real = lz4.block.decompress

    def spy(body, uncompressed_size):
        seen.append(uncompressed_size)
        return real(body, uncompressed_size=uncompressed_size)

    monkeypatch.setattr(lz4.block, "decompress", spy)
    with pytest.raises(ProtocolError, match="decompress"):
        decode_packet(_frame(1, b"\xff" * 300_000))
    assert seen == [300_000]


def test_a_ratio_byte_that_understates_the_output_is_refused():
    raw = msgpack.packb({"k": "a" * 100_000}, use_bin_type=True)
    comp = lz4.block.compress(raw, store_size=False)
    assert len(comp) * 1 < len(raw)
    with pytest.raises(ProtocolError, match="decompress"):
        decode_packet(_frame(1, comp))  # bound = len(comp): too small


def test_a_ratio_that_covers_the_output_decodes():
    raw = msgpack.packb({"k": "a" * 100_000}, use_bin_type=True)
    comp = lz4.block.compress(raw, store_size=False)
    ratio = -(-len(raw) // len(comp))
    assert decode_packet(_frame(ratio, comp))["payload"] == {"k": "a" * 100_000}


def test_a_normal_encode_decode_round_trip_is_under_the_cap():
    frame = encode_packet(0, 1, 6, {"x": "y" * 500})
    assert decode_packet(frame)["payload"] == {"x": "y" * 500}


def test_a_corrupt_body_after_a_good_header_names_its_request():
    with pytest.raises(ProtocolError) as exc:
        decode_packet(_frame(0, b"\xc1\xc1\xc1", opcode=19, seq=-5))  # 0xc1 is never valid msgpack
    assert (exc.value.seq, exc.value.opcode) == (-5, 19)
