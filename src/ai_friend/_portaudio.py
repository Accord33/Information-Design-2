"""macOS 以外: PortAudio（sounddevice）のデバイス一覧。

Windows では同じ機器が MME・DirectSound・WASAPI などのホストAPIごとに重複して並ぶので、
既定のホストAPIのものだけを出す。番号は sounddevice のデバイス番号。
"""

import sounddevice as sd

from ai_friend.devices import Device


def _default_hostapi() -> int:
    return int(sd.default.hostapi)


def all_devices() -> list[Device]:
    hostapi = _default_hostapi()
    return [
        Device(d["index"], d["name"], d["max_input_channels"], d["max_output_channels"])
        for d in sd.query_devices()
        if d["hostapi"] == hostapi
    ]


def default_input() -> int:
    return int(sd.default.device[0])


def default_output() -> int:
    return int(sd.default.device[1])
