"""Irodori-TTS で日本語を合成する。moonshine-voice の TextToSpeech と同じ synthesize / close を持つ。

声は参照音声（assets/haru_ref.flac）で決め、話し方は文の頭のタグと Style caption で決める。
既定のモデルは MeanFlow 版（4ステップ、CFG なし）で、元の RF 版より何倍も速い。
"""

import os
import threading
from pathlib import Path

import numpy as np

DEFAULT_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small-MF"
DEFAULT_REF = Path(__file__).parent / "assets" / "haru_ref.flac"
DEFAULT_SEED = 1234
STYLE_CAPTION = (
    "明るく親しみやすい、友達と話すような会話調。テンションはほんの少し高めで、"
    "弾むようなリズムとテンポのよさがある。語尾は軽やかに。"
)


def pick_device() -> tuple[str, str]:
    """使えるデバイスと精度を選ぶ。bf16 は CUDA でしか使えないので、MPS と CPU は fp32。"""
    import torch

    if torch.cuda.is_available():
        return "cuda", "bf16"
    if torch.backends.mps.is_available():
        return "mps", "fp32"
    return "cpu", "fp32"


class IrodoriTTS:
    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        ref_wav: Path = DEFAULT_REF,
        num_steps: int | None = None,
        device: str | None = None,
        seed: int = DEFAULT_SEED,
        dump_dir: Path | None = None,
    ) -> None:
        # MPS にない演算があっても CPU に回して止まらないようにする。torch を読み込む前に設定する。
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, download_hf_checkpoint

        if device is None:
            device, precision = pick_device()
        else:
            precision = "bf16" if device.startswith("cuda") else "fp32"
        self.device = device
        path = checkpoint if Path(checkpoint).exists() else download_hf_checkpoint(checkpoint)
        self._runtime = InferenceRuntime.from_key(
            RuntimeKey(checkpoint=str(path), model_device=device, model_precision=precision, codec_device=device)
        )
        self._ref_wav = str(ref_wav)
        self._num_steps = num_steps  # None ならモデルの既定（MeanFlow は 4、RF は 40）
        self._seed = seed
        self._dump_dir = dump_dir
        self._count = 0
        # 合成は Speaker のスレッドからしか呼ばないが、念のため1つずつにする。
        self._lock = threading.Lock()
        if dump_dir is not None:
            dump_dir.mkdir(parents=True, exist_ok=True)

    @property
    def sample_rate(self) -> int:
        return int(self._runtime.codec.sample_rate)

    def synthesize(self, text: str, tags: str = "") -> tuple[np.ndarray, int]:
        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        request = SamplingRequest(
            text=tags + text,
            ref_wav=self._ref_wav,
            style_caption=STYLE_CAPTION,
            num_steps=self._num_steps,
            seed=self._seed,
        )
        with self._lock:
            result = self._runtime.synthesize(request)
            self._count += 1
            if self._dump_dir is not None:
                save_wav(str(self._dump_dir / f"{self._count:04d}.wav"), result.audio, result.sample_rate)
        samples = result.audio.squeeze(0).float().cpu().numpy()
        return samples, int(result.sample_rate)

    def close(self) -> None:
        self._runtime.unload()
