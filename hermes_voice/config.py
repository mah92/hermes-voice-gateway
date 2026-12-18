"""Configuration loading with path resolution relative to the project root."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _resolve(p: str | None) -> str:
    """Relative paths in the config are relative to the project root."""
    if not p:
        return ""
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else str((ROOT / p).resolve())


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


DEFAULTS: dict[str, Any] = {
    "audio": {
        "source": "alsa:plughw:2,0",
        "sources": ["alsa:plughw:2,0"],
        "sample_rate": 16000,
        "frame_ms": 30,
        "calibrate_ms": 900,
        "min_speech_db": -48.0,
        "speech_margin_db": 9.0,
        "speech_onset_frames": 3,
        "mute_confirm_ms": 350,
        "end_silence_ms": 900,
        "min_utterance_ms": 250,
        "max_utterance_s": 120,      # segmenter safety cap; the 60 s guard fires first
        "max_recording_s": 60,       # mic unmuted longer than this -> cut off, discard, wait for mute
        "echo_guard_ms": 450,
        "pre_roll_ms": 300,
        "max_threshold_db": -18.0,
        "mute_margin_db": 6,
        "unmute_cut_db": -55.0,      # unmute during TTS: louder than this (not a click)...
        "unmute_cut_frames": 3,      # ...for this many 30 ms frames stops playback
        "mute_hold_ms": 300,
    },
    "asr": {
        "offline_dir": "",   # Shenava-Koochik non-streaming model (offline, best quality)
        "num_threads": 4,
    },
    "denoise": {
        "enabled": True,
        "engine": "hush",
        "binary": "",
        "timeout_s": 15,
        "required": True,
    },
    "tts": {
        "command": "",
        "voice": "",
        "max_chars": 900,
        "chunk_chars": 220,
        "play_cmd": "paplay",
        "sink": "",
        "cache_dir": "cache/tts",
    },
    "speaker": {
        "enabled": True,
        "model": "models/speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "num_threads": 1,
    },
    "gallery": {
        "enabled": True,
        "path": "gallery/speakers.json",
        "threshold": 0.55,
        "min_speech_ms": 400,
    },
    "session": {
        "change_threshold": 0.35,
        "min_speech_ms": 1500,
        "strikes": 2,
    },
    "hermes": {
        "binary": "hermes",
        "profile": "default",
        "session_prefix": "voice-",
        "timeout_s": 240,
        "cwd": "",
        "extra_args": [],
    },
    "log": {"file": "logs/hermes-voice.log", "level": "INFO"},
}


@dataclass
class Config:
    raw: dict = field(default_factory=dict)
    path: str = ""

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        explicit = path or os.environ.get("HERMES_VOICE_CONFIG")
        path = explicit or str(ROOT / "config.json")
        data: dict = {}
        if explicit and not os.path.exists(path):
            raise SystemExit(f"[fatal] config file not found: {path}")
        if os.path.exists(path):
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(raw=_merge(DEFAULTS, data), path=path)
        cfg.apply_paths()
        return cfg

    def apply_paths(self) -> None:
        g = self.raw.setdefault("gallery", {})
        g["path"] = _resolve(g.get("path") or "gallery/speakers.json")
        sp = self.raw.setdefault("speaker", {})
        if sp.get("model"):
            sp["model"] = _resolve(sp["model"])
        self.raw.setdefault("prefix", str(ROOT))
        self.raw["tts"]["cache_dir"] = _resolve(self.raw["tts"]["cache_dir"])
        self.raw["tts"]["voice"] = _resolve(self.raw["tts"].get("voice") or "")
        dn = self.raw.setdefault("denoise", {})
        if dn.get("binary"):
            dn["binary"] = _resolve(dn["binary"])

    def __getitem__(self, key):
        return self.raw[key]

    def get(self, key, default=None):
        return self.raw.get(key, default)
