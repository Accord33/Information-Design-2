"""CoreAudio のデバイス一覧（ctypes で CoreAudio を直接呼ぶ）。

AVAudioEngine にデバイスを指定するには CoreAudio のデバイスIDが要るため、
sounddevice（PortAudio）の番号ではなく、こちらの一覧を使う。
"""

import ctypes
import ctypes.util
from dataclasses import dataclass

_ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
_cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


class _Address(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


_SYSTEM_OBJECT = 1
_SCOPE_GLOBAL = _fourcc("glob")
_SCOPE_INPUT = _fourcc("inpt")
_SCOPE_OUTPUT = _fourcc("outp")
_DEVICES = _fourcc("dev#")
_NAME = _fourcc("lnam")
_STREAM_CONFIGURATION = _fourcc("slay")
_DEFAULT_INPUT = _fourcc("dIn ")
_DEFAULT_OUTPUT = _fourcc("dOut")

_ca.AudioObjectGetPropertyDataSize.argtypes = [
    ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
]
_ca.AudioObjectGetPropertyData.argtypes = [
    ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
]
_cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
_cf.CFRelease.argtypes = [ctypes.c_void_p]
_UTF8 = 0x08000100


def _get(object_id: int, selector: int, scope: int = _SCOPE_GLOBAL) -> bytes:
    addr = _Address(selector, scope, 0)
    size = ctypes.c_uint32(0)
    if _ca.AudioObjectGetPropertyDataSize(object_id, ctypes.byref(addr), 0, None, ctypes.byref(size)):
        return b""
    buf = ctypes.create_string_buffer(size.value)
    if _ca.AudioObjectGetPropertyData(object_id, ctypes.byref(addr), 0, None, ctypes.byref(size), buf):
        return b""
    return buf.raw[: size.value]


def _name(device_id: int) -> str:
    raw = _get(device_id, _NAME)
    if not raw:
        return f"device {device_id}"
    cfstr = ctypes.c_void_p.from_buffer_copy(raw).value
    out = ctypes.create_string_buffer(512)
    _cf.CFStringGetCString(cfstr, out, len(out), _UTF8)
    _cf.CFRelease(cfstr)
    return out.value.decode("utf-8")


def _channels(device_id: int, scope: int) -> int:
    raw = _get(device_id, _STREAM_CONFIGURATION, scope)
    if len(raw) < 4:
        return 0
    count = int.from_bytes(raw[:4], "little")
    total = 0
    # AudioBufferList: UInt32 mNumberBuffers, then AudioBuffer{UInt32 channels, UInt32 size, void* data}
    offset = 8  # 64bit では最初の AudioBuffer が8バイト境界から始まる
    for _ in range(count):
        total += int.from_bytes(raw[offset : offset + 4], "little")
        offset += 16
    return total


def _default(selector: int) -> int:
    raw = _get(_SYSTEM_OBJECT, selector)
    return int.from_bytes(raw[:4], "little") if raw else 0


@dataclass
class Device:
    id: int
    name: str
    inputs: int
    outputs: int


def all_devices() -> list[Device]:
    raw = _get(_SYSTEM_OBJECT, _DEVICES)
    ids = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]
    return [Device(i, _name(i), _channels(i, _SCOPE_INPUT), _channels(i, _SCOPE_OUTPUT)) for i in ids]


def default_input() -> int:
    return _default(_DEFAULT_INPUT)


def default_output() -> int:
    return _default(_DEFAULT_OUTPUT)


def resolve(spec: str | None, kind: str) -> Device | None:
    """--input / --output の値（デバイスIDか名前の一部）をデバイスにする。None なら既定のまま。"""
    if spec is None:
        return None
    candidates = [d for d in all_devices() if (d.inputs if kind == "input" else d.outputs) > 0]
    spec = spec.strip()
    if spec.isdigit():
        found = [d for d in candidates if d.id == int(spec)]
    else:
        found = [d for d in candidates if spec.lower() in d.name.lower()]
    if len(found) != 1:
        names = "\n".join(f"  {d.id}: {d.name}" for d in candidates)
        problem = "見つかりません" if not found else "複数あります"
        raise SystemExit(f"{kind} デバイス「{spec}」が{problem}。次から選んでください:\n{names}")
    return found[0]


def describe() -> str:
    devices = all_devices()
    din, dout = default_input(), default_output()
    lines = ["入力デバイス:"]
    lines += [f"  {d.id}: {d.name}{' (既定)' if d.id == din else ''}" for d in devices if d.inputs > 0]
    lines.append("出力デバイス:")
    lines += [f"  {d.id}: {d.name}{' (既定)' if d.id == dout else ''}" for d in devices if d.outputs > 0]
    return "\n".join(lines)
