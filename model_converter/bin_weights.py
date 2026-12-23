"""Read plain, contiguous PyTorch ZIP weights without unpickling Python objects."""

import io
import os
import pickletools
import struct
import zipfile
from pathlib import Path

from .io import SIZES, file_identity


STORAGE = {"Float": "F32", "Half": "F16", "BFloat16": "BF16", "Double": "F64",
           "Long": "I64", "Int": "I32", "Short": "I16", "Char": "I8", "Byte": "U8", "Bool": "BOOL"}
LIMIT = 16 * 1024**2


def _decode(raw):
    """Interpret only tensor descriptors and primitive containers, never imports or calls."""
    stack, marks, memo = [], [], {}
    for count, (op, value, position) in enumerate(pickletools.genops(raw)):
        code = op.name
        if count > 2000000 or len(stack) > 200000 or len(marks) > 64:
            raise ValueError("PyTorch metadata too complex")
        if code in ("PROTO", "FRAME"):
            continue
        if code == "MARK":
            marks.append(len(stack))
        elif code in ("BININT", "BININT1", "BININT2", "LONG1", "BINUNICODE", "SHORT_BINUNICODE", "NONE"):
            stack.append(value)
        elif code in ("NEWFALSE", "NEWTRUE"):
            stack.append(code == "NEWTRUE")
        elif code in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
            memo[len(memo) if code == "MEMOIZE" else value] = stack[-1]
        elif code in ("BINGET", "LONG_BINGET"):
            stack.append(memo[value])
        elif code == "EMPTY_DICT":
            stack.append({})
        elif code == "EMPTY_TUPLE":
            stack.append(())
        elif code.startswith("TUPLE"):
            first = marks.pop() if code == "TUPLE" else len(stack) - int(code[-1])
            stack[first:] = [tuple(stack[first:])]
        elif code in ("SETITEM", "SETITEMS"):
            first = marks.pop() if code == "SETITEMS" else len(stack) - 2
            target = stack[first - 1]
            if type(target) is not dict or (len(stack) - first) % 2:
                raise ValueError("Invalid PyTorch dictionary")
            for i in range(first, len(stack), 2):
                key = stack[i]
                if not isinstance(key, str) or key in target:
                    raise ValueError("Invalid or duplicate PyTorch key")
                target[key] = stack[i + 1]
            del stack[first:]
        elif code in ("GLOBAL", "STACK_GLOBAL"):
            if code == "STACK_GLOBAL":
                attr, module = stack.pop(), stack.pop()
                value = module + " " + attr
            if value.startswith("torch ") and value.endswith("Storage"):
                stack.append(STORAGE[value[6:-7]])
            elif value in ("collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_tensor"):
                stack.append(value)
            else:
                raise ValueError("Unsupported global in PyTorch checkpoint")
        elif code == "BINPERSID":
            kind, dtype, key, device, elements = stack.pop()
            if (kind != "storage" or dtype not in SIZES or not isinstance(key, str) or not key.isdecimal()
                    or type(elements) is not int or elements < 0):
                raise ValueError("Invalid PyTorch storage")
            stack.append((dtype, key, elements))
        elif code == "REDUCE":
            args, symbol = stack.pop(), stack.pop()
            if symbol == "collections OrderedDict" and args == ():
                stack.append({})
            elif symbol in ("torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_tensor"):
                stack.append(args[:4])
            else:
                raise ValueError("Unsupported PyTorch object")
        elif code == "BUILD" and isinstance(stack[-1], dict) and set(stack[-1]) == {"_metadata"}:
            stack.pop()
        elif code == "STOP" and len(stack) == 1 and not marks and position + 1 == len(raw):
            return stack[0]
        else:
            raise ValueError(f"Unsupported PyTorch metadata operation: {code}")
    raise ValueError("Incomplete PyTorch metadata")


class ArchiveReader(io.RawIOBase):
    """Expose bounded, seekable metadata reads from a local file or HTTP ranges."""

    def __init__(self, total, fetch):
        """Bind an exact range reader to one file."""
        self.total, self.fetch, self.pos = total, fetch, 0

    def tell(self):
        """Return the next read position."""
        return self.pos

    def seek(self, offset, whence=0):
        """Move within the known file length."""
        self.pos = (0, self.pos, self.total)[whence] + offset
        if self.pos < 0 or self.pos > self.total:
            raise ValueError("Invalid PyTorch ZIP offset")
        return self.pos

    def read(self, size=-1):
        """Reject oversized reads even for a malformed ZIP central directory."""
        size = self.total - self.pos if size < 0 else min(size, self.total - self.pos)
        if size > LIMIT:
            raise ValueError("PyTorch ZIP metadata exceeds 16 MiB")
        data = self.fetch(self.pos, size) if size else b""
        self.pos += len(data)
        return data


def _entry(reader, info):
    """Validate a stored member and locate its payload without reading the data."""
    if info.compress_type or info.flag_bits & 1 or info.file_size != info.compress_size:
        raise ValueError("Compressed or encrypted PyTorch entries are unsupported")
    reader.seek(info.header_offset)
    raw = reader.read(30)
    length, extra = struct.unpack_from("<HH", raw, 26)
    if raw[:4] != b"PK\x03\x04" or raw[8:10] != b"\0\0" or reader.read(length) != info.filename.encode():
        raise ValueError("Inconsistent PyTorch ZIP entry")
    start = reader.tell() + extra
    if start + info.file_size > info._end_offset:
        raise ValueError("Overlapping PyTorch ZIP entries")
    return start


def parse_archive(total, fetch, *, remote=False):
    """Read a plain state dict and return absolute byte spans for local weight reads."""
    reader = ArchiveReader(total, fetch)
    try:
        with zipfile.ZipFile(reader) as archive:
            items = archive.infolist()
            if len(items) != len(archive.NameToInfo):
                raise ValueError("Duplicate PyTorch ZIP entry")
            meta, = [i for i in items if i.filename.endswith("/data.pkl")]
            root = meta.filename[:-8]
            if meta.file_size > LIMIT:
                raise ValueError("Oversized PyTorch tensor metadata")
            if root + "byteorder" in archive.NameToInfo:
                order = archive.getinfo(root + "byteorder")
                if order.file_size != 6 or order.compress_type or archive.read(order) != b"little":
                    raise ValueError("Only little-endian PyTorch storage is supported")
            _entry(reader, meta)
            state = _decode(archive.read(meta))
            if isinstance(state, dict) and set(state) == {"state_dict"}:
                state = state["state_dict"]
            if not isinstance(state, dict) or not state:
                raise ValueError("Expected a nonempty PyTorch tensor dictionary")
            result, offsets = {}, {}
            for name, descriptor in state.items():
                (dtype, key, elements), offset, shape, strides = descriptor
                if (not name or name == "__metadata__" or not isinstance(shape, tuple)
                        or not isinstance(strides, tuple) or len(shape) != len(strides) or len(shape) > 64
                        or type(offset) is not int or offset < 0):
                    raise ValueError("Invalid PyTorch tensor descriptor")
                count = 1
                for dim, stride in reversed(list(zip(shape, strides))):
                    if type(dim) is not int or dim < 0 or (dim > 1 and stride != count and 0 not in shape):
                        raise ValueError(f"Non-contiguous or invalid PyTorch tensor: {name}")
                    count *= dim
                info = archive.getinfo(root + "data/" + key)
                size = SIZES[dtype]
                if info.compress_type or info.file_size != elements * size or offset + count > elements:
                    raise ValueError("Invalid PyTorch storage bounds")
                if key not in offsets:
                    offsets[key] = 0 if remote else _entry(reader, info)
                start = offsets[key] + offset * size
                result[name] = {"shape": list(shape), "dtype": dtype, "storage": key, "storage_bytes": info.file_size,
                                "data_offsets": [start, start + count * size]}
            return result
    except (zipfile.BadZipFile, KeyError, TypeError, IndexError, struct.error, AttributeError, OverflowError) as error:
        raise ValueError("Invalid or unsupported PyTorch ZIP state dict") from error


def read_bin(path, identities=None):
    """Inspect one local PyTorch ZIP while recording its source identity."""
    path = Path(path)
    with path.open("rb") as stream:
        identity = file_identity(os.fstat(stream.fileno()))
        if identities is not None:
            identities[str(path)] = identity

        def fetch(start, length):
            """Read the selected metadata range."""
            stream.seek(start)
            return stream.read(length)

        return parse_archive(identity[2], fetch), {}


def storage_size(tensors):
    """Count each referenced storage only once for tied PyTorch tensors."""
    return sum({(s["file"], s["storage"]): s["storage_bytes"] for s in tensors.values()}.values())
