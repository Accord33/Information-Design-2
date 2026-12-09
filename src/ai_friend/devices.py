"""入出力デバイスの一覧と、--input / --output の指定の解決。

macOS では CoreAudio のデバイスID（_coreaudio）、それ以外では PortAudio のデバイス番号
（_portaudio）を使う。
"""

import sys
from dataclasses import dataclass

IS_MAC = sys.platform == "darwin"


@dataclass
class Device:
    id: int
    name: str
    inputs: int
    outputs: int


def _backend():  # noqa: ANN202
    if IS_MAC:
        from ai_friend import _coreaudio

        return _coreaudio
    from ai_friend import _portaudio

    return _portaudio


def all_devices() -> list[Device]:
    return _backend().all_devices()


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
    backend = _backend()
    devices = backend.all_devices()
    din, dout = backend.default_input(), backend.default_output()
    lines = ["入力デバイス:"]
    lines += [f"  {d.id}: {d.name}{' (既定)' if d.id == din else ''}" for d in devices if d.inputs > 0]
    lines.append("出力デバイス:")
    lines += [f"  {d.id}: {d.name}{' (既定)' if d.id == dout else ''}" for d in devices if d.outputs > 0]
    return "\n".join(lines)
