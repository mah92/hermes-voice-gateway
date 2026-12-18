#!/usr/bin/env python3
"""Matcha-TTS (22 kHz, Zahra) + full Vocos synthesis, Chatterbox-compatible CLI.

    matcha_tts_fa.py "<text>" <out.wav> [--voice X] [--speed 1.3]

Drops `--voice` (the Matcha model has a fixed voice; voice cloning is a
Chatterbox feature). Uses the MatchaTTSInfer daemon on /tmp/tts_infer.sock and
auto-starts it on first use so the models load once (~2.5 s) and every later
utterance is a ~200 ms request.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

SOCKET_PATH = os.environ.get("MATCHA_TTS_SOCKET") or "/tmp/tts_infer.sock"
LOG_PATH = os.environ.get("MATCHA_TTS_LOG") or "/tmp/matcha_tts_daemon.log"


def _first_file(*paths: str) -> str:
    for p in paths:
        if p and os.path.exists(os.path.expanduser(p)):
            return os.path.expanduser(p)
    return ""


BIN = _first_file(
    os.environ.get("MATCHA_TTS_BIN", ""),
    "~/hermes_files/matcha_tts_infer/build/MatchaTTSInfer",
    "~/Basir/TTS/match_tts_infer/build/MatchaTTSInfer",
)
MODELS_DIR = os.path.expanduser(
    os.environ.get("MATCHA_MODELS") or "~/.hermes/skills/hermes-persian-tts/models")
MATCHA_MODEL = os.path.expanduser(os.environ.get("MATCHA_MODEL")
                                  or os.path.join(MODELS_DIR, "matcha-fa_en-zahra-22050-5.onnx"))
VOCODER_MODEL = os.path.expanduser(os.environ.get("MATCHA_VOCODER")
                                   or os.path.join(MODELS_DIR, "vocos22.onnx"))
TOKENS_FILE = os.path.expanduser(os.environ.get("MATCHA_TOKENS")
                                 or os.path.join(MODELS_DIR, "tokens_sherpa_with_fa.txt"))
ESPEAK_DATA = _first_file(
    os.environ.get("ESPEAK_DATA", ""),
    "~/Basir/TTS/Piper/piper_linux_x86_64/piper/espeak-ng-data",
    "~/hermes_files/tts-libs/espeak-ng-data",
)


def _socket_alive() -> bool:
    if not os.path.exists(SOCKET_PATH):
        return False
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        s.connect(SOCKET_PATH)
        s.close()
        return True
    except OSError:
        s.close()
        return False


def _start_daemon() -> bool:
    if not BIN:
        print("Error: MatchaTTSInfer binary not found (set MATCHA_TTS_BIN)", file=sys.stderr)
        return False
    if not (MATCHA_MODEL and VOCODER_MODEL and TOKENS_FILE):
        print("Error: Matcha models not found (set MATCHA_MODELS/MATCHA_MODEL/MATCHA_VOCODER/MATCHA_TOKENS)",
              file=sys.stderr)
        return False
    try:
        os.unlink(SOCKET_PATH)
    except OSError:
        pass
    norm_dir = os.path.join(os.path.dirname(os.path.dirname(BIN)), "NormalizeText")
    cwd = norm_dir if os.path.isdir(norm_dir) else os.path.dirname(BIN)
    cmd = [BIN, "--daemon", "--matcha-model", MATCHA_MODEL, "--vocoder-model", VOCODER_MODEL,
           "--tokens", TOKENS_FILE]
    if ESPEAK_DATA:
        cmd += ["--espeak-data", ESPEAK_DATA]
    try:
        with open(LOG_PATH, "ab") as log:
            subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=log, start_new_session=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: failed to start Matcha daemon: {exc}", file=sys.stderr)
        return False
    for _ in range(300):          # up to 30 s for model load
        if _socket_alive():
            return True
        time.sleep(0.1)
    print("Error: Matcha daemon did not open its socket within 30s", file=sys.stderr)
    return False


def _request(text: str, output_wav: str, speed: float, tries: int = 3) -> str:
    payload = json.dumps({"text": text, "output": output_wav, "speed": speed},
                         ensure_ascii=False)
    last = "unknown error"
    started = False
    for _ in range(tries):
        if not started and not _socket_alive():
            started = True
            if not _start_daemon():
                return last
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30)
        try:
            s.connect(SOCKET_PATH)
            s.sendall((payload + "\n").encode("utf-8"))
            chunks = []
            while True:
                ch = s.recv(4096)
                if not ch:
                    break
                chunks.append(ch)
                if b"\n" in ch:
                    break
        except OSError as exc:
            last = str(exc)
            s.close()
            time.sleep(1)
            started = started or True      # retry: make sure the daemon is up
            continue
        finally:
            try:
                s.close()
            except OSError:
                pass
        raw = b"".join(chunks).decode("utf-8", "replace").strip()
        if not raw:
            last = "no response from daemon"
            time.sleep(1)
            continue
        result = json.loads(raw)
        if result.get("status") == "ok":
            return ""
        last = str(result.get("message") or raw)
        time.sleep(1)
    return last


def main() -> int:
    ap = argparse.ArgumentParser(description="Matcha-TTS 22 kHz + full Vocos")
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--voice", help="ignored (Matcha has a fixed voice)")
    ap.add_argument("--speed", type=float,
                    default=float(os.environ.get("MATCHA_SPEED") or 1.3))
    args = ap.parse_args()
    text = (args.text or "").strip()
    if not text:
        print("Error: empty text", file=sys.stderr)
        return 1
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    err = _request(text, out, args.speed)
    if err:
        print(f"Error: Matcha TTS failed: {err}", file=sys.stderr)
        return 1
    if not os.path.exists(out) or os.path.getsize(out) < 100:
        print("Error: daemon produced no audio", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
