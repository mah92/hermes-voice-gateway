"""Shenava-Koochik ASR through sherpa-onnx — OFFLINE (non-streaming) only.

Every utterance is transcribed once, after the mute ended the recording, with the
non-streaming CTC model (`model.int8.onnx`). There are no live partials: the
streaming model was dropped because its partials were less accurate and the
quality of the final transcript is what matters here.
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np

log = logging.getLogger("hermes_voice.asr")


def _model_file(directory: str) -> str:
    int8 = os.path.join(directory, "model.int8.onnx")
    if os.path.exists(int8):
        return int8
    plain = os.path.join(directory, "model.onnx")
    if os.path.exists(plain):
        return plain
    raise FileNotFoundError(f"no model.int8.onnx / model.onnx in {directory}")


class OfflineAsr:
    """Non-streaming CTC model used for the accurate transcript."""

    def __init__(self, model_dir: str, num_threads: int = 4, sample_rate: int = 16000):
        import sherpa_onnx

        model = _model_file(model_dir)
        tokens = os.path.join(model_dir, "tokens.txt")
        t0 = time.time()
        self._rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model, tokens=tokens, num_threads=num_threads, sample_rate=sample_rate
        )
        self.sample_rate = sample_rate
        log.info("offline ASR loaded in %.2fs (%s)", time.time() - t0, os.path.basename(model))

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        stream = self._rec.create_stream()
        stream.accept_waveform(self.sample_rate, np.asarray(audio, dtype=np.float32))
        self._rec.decode_stream(stream)
        return " ".join(stream.result.text.split())


class AsrPipeline:
    """Offline-only pipeline: one non-streaming decode per completed utterance."""

    def __init__(self, cfg: dict):
        self.offline: OfflineAsr | None = None
        odir = (cfg.get("offline_dir") or "").strip()
        threads = int(cfg.get("num_threads", 4))
        if odir:
            try:
                self.offline = OfflineAsr(odir, threads)
            except Exception as exc:  # noqa: BLE001
                log.error("offline ASR unavailable: %s", exc)
        if self.offline is None:
            raise RuntimeError("no ASR model configured: set asr.offline_dir "
                               "(Shenava-Koochik non-streaming)")

    # kept as no-ops so callers that still ask are harmless
    def begin(self) -> None:
        return None

    def feed(self, audio: np.ndarray) -> None:
        return None

    def partial(self) -> str | None:
        return None

    def finish(self, audio: np.ndarray) -> str:
        if audio is None or audio.size == 0:
            return ""
        return self.offline.transcribe(audio)
