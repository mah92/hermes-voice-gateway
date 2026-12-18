"""Chatterbox Persian TTS + local playback with an echo guard."""
from __future__ import annotations

import logging
import os
import re
import shlex
import signal
import subprocess
import time
import wave
from pathlib import Path

log = logging.getLogger("hermes_voice.tts")

CODE_FENCE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`([^`]*)`")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
EMOJI = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "\u200d\ufe0f" "]"
)
MD_MARKS = re.compile(r"(\*\*|__|~~|^#+\s*|^\s*[-*+]\s+)", re.M)


def clean_for_speech(text: str, max_chars: int = 900) -> str:
    """Turn a chat-style answer into something worth hearing."""
    text = CODE_FENCE.sub(" ", text)
    text = MD_LINK.sub(r"\1", text)
    text = URL.sub(" ", text)
    text = INLINE_CODE.sub(r"\1", text)
    text = MD_MARKS.sub("", text)
    text = EMOJI.sub("", text)
    text = text.replace("|", " ").replace(">", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    for sep in ("۔", ".", "!", "?", "؛", "\n"):
        idx = cut.rfind(sep)
        if idx > max_chars * 0.6:
            return cut[: idx + 1].strip()
    return cut.strip()


def split_chunks(text: str, chunk_chars: int = 220) -> list[str]:
    """Chatterbox degrades past ~240 chars, so split on sentence boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?؟۔؛:])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_chars:  # hard split very long sentence
            words = sentence.split()
            buf = ""
            for w in words:
                if len(buf) + len(w) + 1 > chunk_chars:
                    if buf:
                        chunks.append(buf.strip())
                    buf = w
                else:
                    buf = f"{buf} {w}".strip()
            if buf:
                chunks.append(buf.strip())
            continue
        if len(current) + len(sentence) + 1 > chunk_chars and current:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current.strip())
    return chunks


def wav_duration(path: str) -> float:
    try:
        with wave.open(path, "rb") as f:
            return f.getnframes() / float(f.getframerate() or 1)
    except Exception:  # noqa: BLE001
        return 0.0


class ChatterboxTts:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cache_dir = Path(cfg["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _prune(self, keep: int = 200) -> None:
        """The cache is scratch space: keep the newest `keep` files only."""
        try:
            files = sorted(self.cache_dir.glob("say-*.wav"), key=lambda p: p.stat().st_mtime)
            for old in files[:-keep] if len(files) > keep else []:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def synthesize(self, text: str, out_path: str | None = None) -> str:
        stamp = int(time.time() * 1000)
        while out_path is None and (self.cache_dir / f"say-{stamp}.wav").exists():
            stamp += 1
        out_path = out_path or str(self.cache_dir / f"say-{stamp}.wav")
        self._prune()
        # command may be a bare executable or "python /path/script.py"; split like a shell
        cmd = shlex.split(str(self.cfg["command"])) + [text, out_path]
        if self.cfg.get("voice"):
            cmd += ["--voice", self.cfg["voice"]]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not os.path.exists(out_path):
            raise RuntimeError(f"tts failed ({proc.returncode}): {proc.stderr[-400:]}")
        log.info("tts %.1fs for %d chars -> %s", time.time() - t0, len(text), os.path.basename(out_path))
        return out_path

    def _beep_wav(self, freq: int, ms: int = 110, rate: int = 16000) -> str:
        """Short fading sine beep in the cache dir (written once)."""
        path = self.cache_dir / f"beep-{freq}-{ms}.wav"
        if not path.exists():
            import math
            import struct
            import wave as _wave
            n = int(rate * ms / 1000)
            fade = max(1, int(rate * 0.008))
            frames = bytearray()
            for i in range(n):
                env = 1.0
                if i < fade:
                    env = i / fade
                elif i > n - fade:
                    env = (n - i) / fade
                v = int(0.28 * env * 32767 * math.sin(2 * math.pi * freq * i / rate))
                frames += struct.pack("<h", v)
            with _wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
                w.writeframes(bytes(frames))
        return str(path)

    def beep(self, freq: int = 880) -> None:
        """Play a short cue tone on the same sink (failures never break a turn)."""
        try:
            self.play(self._beep_wav(int(freq), int(self.cfg.get("beep_ms", 110))))
        except Exception as exc:  # noqa: BLE001
            log.warning("beep failed: %s", exc)

    def play(self, path: str) -> float:
        """Play one wav, keeping the process handle so it can be paused."""
        cmd = [self.cfg.get("play_cmd") or "paplay"]
        if self.cfg.get("sink"):
            cmd.append(f"--device={self.cfg['sink']}")
        cmd.append(path)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, text=True)
        self._player = proc
        self._paused = False
        try:
            _, err = proc.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("playback timed out") from None
        finally:
            self._player = None
            self._paused = False
        if self._interrupted and proc.returncode in (-signal.SIGTERM, -signal.SIGKILL):
            return wav_duration(path)          # stopped on purpose (unmute during TTS)
        if proc.returncode != 0:
            raise RuntimeError(f"playback failed: {(err or '')[-300:]}")
        return wav_duration(path)

    # --- pause / resume while the user mutes the microphone ---------------
    def stop(self) -> bool:
        """Kill the player if something is still speaking."""
        self._interrupted = True
        proc = getattr(self, "_player", None)
        if proc is None or proc.poll() is not None:
            return False
        try:
            if getattr(self, "_paused", False):
                os.kill(proc.pid, signal.SIGCONT)     # a stopped process ignores TERM
            proc.terminate()
            self._paused = False
            log.info("playback stopped")
            return True
        except OSError as exc:
            log.warning("cannot stop playback: %s", exc)
            return False

    def pause(self) -> bool:
        """Freeze the current playback (SIGSTOP); returns True if it acted."""
        proc = getattr(self, "_player", None)
        if proc is None or proc.poll() is not None or getattr(self, "_paused", False):
            return False
        try:
            os.kill(proc.pid, signal.SIGSTOP)
        except OSError as exc:
            log.warning("cannot pause playback: %s", exc)
            return False
        self._paused = True
        log.info("playback paused")
        return True

    def resume(self) -> bool:
        """Continue a frozen playback (SIGCONT)."""
        proc = getattr(self, "_player", None)
        if proc is None or not getattr(self, "_paused", False):
            return False
        try:
            os.kill(proc.pid, signal.SIGCONT)
        except OSError as exc:
            log.warning("cannot resume playback: %s", exc)
            return False
        self._paused = False
        log.info("playback resumed")
        return True

    @property
    def is_paused(self) -> bool:
        return bool(getattr(self, "_paused", False))

    _player = None
    _paused = False
    _interrupted = False

    def speak(self, text: str, on_chunk=None) -> list[str]:
        """Synthesize + play sentence by sentence; returns played files."""
        self._interrupted = False
        spoken = clean_for_speech(text, int(self.cfg.get("max_chars", 900)))
        played: list[str] = []
        for chunk in split_chunks(spoken, int(self.cfg.get("chunk_chars", 220))):
            if self._interrupted:
                break
            path = self.synthesize(chunk)
            played.append(path)
            if on_chunk:
                on_chunk(path)
            self.play(path)
            if self._interrupted:
                log.info("speech interrupted: remaining chunks skipped")
                break
        return played
