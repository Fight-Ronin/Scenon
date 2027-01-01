"""Read and extend embedded glTF 2.0 binary assets."""
from base64 import b64decode
import hashlib
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np

from .json_io import parse
from .paths import local_file


_COMPONENT_DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_TYPE_DIMS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


MAX_GLB_BYTES = 256 << 20
MAX_ACCESSOR_COUNT = 4_000_000


def webp_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Read the WebP canvas before Pillow can allocate a decoder for it."""
    if not raw.startswith(b"RIFF") or raw[8:12] != b"WEBP":
        return None
    if len(raw) < 20 or int.from_bytes(raw[4:8], "little") != len(raw) - 8:
        raise ValueError("Invalid WebP container")
    kind, length = struct.unpack_from("<4sI", raw, 12)
    if 20 + length + (length & 1) > len(raw):
        raise ValueError("Truncated WebP chunk")
    if kind == b"VP8X" and length == 10 and not (raw[20] & 0xc1) and raw[21:24] == bytes(3):
        return 1 + int.from_bytes(raw[24:27], "little"), 1 + int.from_bytes(raw[27:30], "little")
    if kind == b"VP8L" and length >= 5 and raw[20] == 0x2f:
        bits = int.from_bytes(raw[21:25], "little")
        if bits >> 29 == 0:
            return 1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff)
    if kind == b"VP8 " and length >= 10 and not raw[20] & 1 and raw[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack_from("<HH", raw, 26)
        if w & 0x3fff and h & 0x3fff:
            return w & 0x3fff, h & 0x3fff
    raise ValueError("Invalid WebP dimensions")


def bounded_bytes(path, limit):
    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > limit:
            raise ValueError("File exceeds byte budget")
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError("File changed while reading")
    return data


def load_glb(path, *, max_bytes=MAX_GLB_BYTES):
    raw = path if isinstance(path, bytes) else bounded_bytes(path, max_bytes)
    if len(raw) > max_bytes:
        raise ValueError("GLB exceeds byte budget")
    if len(raw) < 28:
        raise ValueError("Expected an embedded binary glTF 2.0 asset")
    magic, version, total, length, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, total, kind) != (b"glTF", 2, len(raw), b"JSON") or length > len(raw)-28:
        raise ValueError("Invalid binary glTF header")
    binary_size, kind = struct.unpack_from("<I4s", raw, 20+length)
    if kind != b"BIN\0" or 28+length+binary_size != len(raw):
        raise ValueError("Expected a single embedded binary buffer")
    if length > 16 << 20:
        raise ValueError("GLB JSON exceeds byte budget")
    doc = json.loads(raw[20:20+length])
    if len(doc["buffers"]) != 1 or "uri" in doc["buffers"][0] or any(
        "uri" in image and not image["uri"].startswith("data:") for image in doc.get("images", [])
    ):
        raise ValueError("Pack external buffers and images into the input GLB")
    declared = doc["buffers"][0].get("byteLength")
    if (type(declared) is not int or declared <= 0 or not 0 <= binary_size-declared <= 3
            or length % 4 or binary_size % 4):
        raise ValueError("Invalid GLB buffer length")
    return doc, bytearray(raw[28+length:28+length+declared])


def view_bounds(doc, binary, index):
    if type(index) is not int or not 0 <= index < len(doc["bufferViews"]):
        raise ValueError("Invalid glTF bufferView index")
    view = doc["bufferViews"][index]
    start, size = view.get("byteOffset", 0), view.get("byteLength")
    if (view.get("buffer") != 0 or type(start) is not int or type(size) is not int
            or start < 0 or size <= 0
            or start+size > min(len(binary), doc["buffers"][0].get("byteLength", len(binary)))):
        raise ValueError("Invalid glTF bufferView range")
    return start, size


def embedded_image(doc, binary, index):
    """Read an embedded image without resolving any external resource."""
    if type(index) is not int or not 0 <= index < len(doc["images"]):
        raise ValueError("Invalid embedded image index")
    image = doc["images"][index]
    if "uri" in image:
        header, payload = image["uri"].split(",", 1)
        if header not in ("data:image/png;base64", "data:image/jpeg;base64") or "bufferView" in image:
            raise ValueError("Expected embedded PNG or JPEG data")
        return b64decode(payload, validate=True)
    start, size = view_bounds(doc, binary, image["bufferView"])
    return bytes(binary[start:start+size])


def accessor_layout(doc, binary, index):
    if type(index) is not int or not 0 <= index < len(doc["accessors"]):
        raise ValueError("Invalid glTF accessor index")
    acc = doc["accessors"][index]
    if ("sparse" in acc or acc.get("componentType") not in _COMPONENT_DTYPES
            or acc.get("type") not in _TYPE_DIMS):
        raise ValueError("Invalid or sparse glTF accessor")
    dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    dim = _TYPE_DIMS[acc["type"]]
    count = acc.get("count")
    if (type(count) is not int or not 0 < count <= MAX_ACCESSOR_COUNT
            or count * dim > 16_000_000):
        raise ValueError("Invalid glTF accessor count")
    if "bufferView" not in acc:
        if "byteOffset" in acc:
            raise ValueError("glTF accessor offset requires a bufferView")
        return (count, dim), dtype, None, None
    start, size = view_bounds(doc, binary, acc["bufferView"])
    view = doc["bufferViews"][acc["bufferView"]]
    offset = acc.get("byteOffset", 0)
    element = dtype.itemsize * dim
    stride = view.get("byteStride", element)
    if (type(offset) is not int or offset < 0
            or offset % dtype.itemsize or (start+offset) % dtype.itemsize
            or type(stride) is not int or stride < element
            or ("byteStride" in view and (stride % 4 or stride > 252))
            or offset + (count-1)*stride + element > size):
        raise ValueError("Invalid glTF accessor range, stride or alignment")
    # The target is optional. Only vertex attributes need four-byte boundaries
    # within the view, including when the primitive is the only usage hint.
    if (offset % 4 or stride % 4) and (view.get("target") == 34962 or any(
            index in attrs.values() for mesh in doc.get("meshes", []) for prim in mesh["primitives"]
            for attrs in (prim["attributes"], *prim.get("targets", [])))):
        raise ValueError("Invalid glTF vertex attribute alignment")
    return (count, dim), dtype, start+offset, (stride, dtype.itemsize)


def array(doc, binary, index):
    shape, dtype, offset, strides = accessor_layout(doc, binary, index)
    if offset is None:
        out = np.zeros(shape, dtype=dtype)
    else:
        out = np.ndarray(shape, dtype, buffer=binary, offset=offset, strides=strides).copy()
    acc = doc["accessors"][index]
    if acc.get("normalized"):
        ctype = acc["componentType"]
        if ctype == 5121:
            out = out.astype(np.float32) / 255.0
        elif ctype == 5123:
            out = out.astype(np.float32) / 65535.0
        elif ctype == 5120:
            out = np.maximum(out.astype(np.float32) / 127.0, -1.0)
        elif ctype == 5122:
            out = np.maximum(out.astype(np.float32) / 32767.0, -1.0)
    return out


def append_bytes(doc, binary, payload):
    binary.extend(bytes(-len(binary) % 4))
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(payload)))
    binary.extend(payload)
    return len(doc["bufferViews"]) - 1


def append_array(doc, binary, values, kind, component, target):
    binary.extend(bytes(-len(binary) % 4))
    values = np.ascontiguousarray(values)
    view = dict(buffer=0, byteOffset=len(binary), byteLength=values.nbytes, target=target)
    acc = dict(bufferView=len(doc["bufferViews"]), count=len(values), componentType=component, type=kind)
    doc["bufferViews"].append(view)
    doc["accessors"].append(acc)
    binary.extend(values.tobytes())
    return len(doc["accessors"])-1


def encode_glb(doc, binary):
    return b"".join(_chunks(doc, binary))


def _chunks(doc, binary):
    doc["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    bin_pad = bytes(-len(binary) % 4)
    bin_len = len(binary) + len(bin_pad)
    size = 28 + len(header) + bin_len
    return (struct.pack("<4sIII4s", b"glTF", 2, size, len(header), b"JSON"), header,
            struct.pack("<I4s", bin_len, b"BIN\0"), binary, bin_pad)


def save_glb(path, doc, binary):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile(dir=dest.parent, prefix=".glb-", suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.writelines(_chunks(doc, binary))
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def srgb_to_linear(srgb):
    x = srgb.astype(float)/255
    return np.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry_digest(scene_dir, *, native=None):
    """Hash the primary mesh, metadata and any declared native collision mesh."""
    if native is None:
        native = not (scene_dir / "world.json").exists()
    mesh, metadata = ("Room.glb", "manifest.json") if native else ("world.glb", "world.json")
    hashes = [digest(local_file(scene_dir, mesh))]
    data = local_file(scene_dir, metadata).read_bytes()
    hashes.append(hashlib.sha256(data).hexdigest())
    if native:
        rows = parse(data)
        if not isinstance(rows, dict) or not all(isinstance(row, dict) for row in rows.values()):
            raise ValueError("Invalid native World manifest")
        if any(row.get("original_collision") for row in rows.values()):
            hashes.append(digest(local_file(scene_dir, "Room.collision.glb")))
    return hashlib.sha256("".join(hashes).encode()).hexdigest()
