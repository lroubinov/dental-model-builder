"""Versioned, reversible packing of binary STL geometry."""

import lzma
import struct

import numpy as np


RECORD = np.dtype([("normal", "<u4", (3,)), ("points", "<u4", (3, 3)), ("attr", "<u2")])


def _normal_words(points):
    xyz = np.ascontiguousarray(points).view("<f4").reshape(-1, 3, 3).astype(np.float64)
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    squares = normal * normal
    length = np.sqrt((squares[:, 0] + squares[:, 1]) + squares[:, 2])[:, None]
    np.divide(normal, length, out=normal, where=length > 0)
    return normal.astype("<f4").view("<u4")


def pack_stl(raw: bytes) -> bytes:
    if len(raw) < 84 or len(raw) != 84 + 50 * struct.unpack_from("<I", raw, 80)[0] or len(raw) == 84:
        return b"DMB0" + lzma.compress(raw)
    records = np.frombuffer(raw, RECORD, offset=84)
    points = np.ascontiguousarray(records["points"]).reshape(-1, 3)
    unique, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    lookup = np.empty(len(order), dtype="<u4")
    lookup[order] = np.arange(len(order), dtype="<u4")
    indices = lookup[inverse.ravel()]
    previous = np.r_[np.zeros(1, dtype="<u4"), indices[:-1]]
    residual = records["normal"] ^ _normal_words(points)
    parts = (
        raw[:84], unique[order].astype("<u4", copy=False).tobytes(), (indices - previous).tobytes(),
        residual.tobytes(), records["attr"].tobytes(),
    )
    return b"DMB1" + lzma.compress(struct.pack("<5I", *(len(part) for part in parts)) + b"".join(parts))


def unpack_stl(packed: bytes) -> bytes:
    marker = packed[:4]
    if marker not in {b"DMB0", b"DMB1"}:
        raise ValueError("Unknown STL archive version.")
    data = lzma.decompress(packed[4:])
    if marker == b"DMB0":
        return data
    sizes = struct.unpack_from("<5I", data)
    if 20 + sum(sizes) != len(data) or sizes[0] != 84:
        raise ValueError("Invalid STL archive section sizes.")
    position = 20
    parts = []
    for size in sizes:
        parts.append(memoryview(data)[position:position + size])
        position += size
    count = struct.unpack_from("<I", parts[0], 80)[0]
    vertices = np.frombuffer(parts[1], "<u4").reshape(-1, 3)
    indices = np.cumsum(np.frombuffer(parts[2], "<u4"), dtype="<u4")
    points = vertices[indices]
    records = np.empty(count, dtype=RECORD)
    records["points"] = points.reshape(count, 3, 3)
    records["normal"] = _normal_words(points) ^ np.frombuffer(parts[3], "<u4").reshape(count, 3)
    records["attr"] = np.frombuffer(parts[4], "<u2")
    return bytes(parts[0]) + records.tobytes()
