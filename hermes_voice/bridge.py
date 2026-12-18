"""JSON-lines bridge between the Hermes gateway platform adapter and the voice loop.

The adapter (a Hermes *platform* plugin, like Bale/Soroush) spawns this module as a
child process. The voice loop still does everything locally (microphone, mute,
offline Shenava ASR, denoise, speaker gallery, Chatterbox TTS); only the "agent"
step is delegated to the gateway:

    child stdout -> {"type":"utterance","text":"<name>: سلام"}     (labelled transcript)
    child stdin  <- {"type":"reply","text":"..."}               (gateway's answer, spoken by TTS)
    child stdin  <- {"type":"stop"}                             (shutdown)

So the session, tools, memory, cron and reply routing all belong to the Hermes
gateway exactly as for any other platform.
"""
from __future__ import annotations

import json
import os
import queue
import signal
import sys
import threading
import time

from .config import Config
from .engine import Hooks, VoiceEngine, setup_logging


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


class BridgeAgent:
    """Stands in for HermesAgent: forwards the labelled transcript to the parent
    gateway process and waits for the reply text to be handed back."""

    def __init__(self, timeout_s: float = 900.0):
        self.timeout_s = float(timeout_s)
        self._replies: queue.Queue = queue.Queue()
        self._out_lock = threading.Lock()
        self._stop = threading.Event()
        self._waiting = threading.Event()      # an ask() is waiting for this turn's reply
        self._engine = None

    def emit(self, obj: dict) -> None:
        with self._out_lock:
            emit(obj)

    def ask(self, text: str, slot: int = 0) -> str:
        while not self._replies.empty():
            try:
                self._replies.get_nowait()
            except queue.Empty:
                break
        self._waiting.set()
        try:
            self.emit({"type": "utterance", "text": text, "slot": int(slot)})
            return str(self._replies.get(timeout=self.timeout_s) or "")
        except queue.Empty:
            return ""
        finally:
            self._waiting.clear()

    def attach_engine(self, engine) -> None:
        self._engine = engine

    def _stop_engine(self) -> None:
        self._stop.set()
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:  # noqa: BLE001
                pass

    def reader_loop(self) -> None:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                kind = msg.get("type")
                if kind == "reply":
                    text = str(msg.get("text") or "")
                    if self._waiting.is_set():
                        self._replies.put(text)          # answer to the active ask()
                    elif self._engine is not None and text.strip():
                        # async follow-up (e.g. subagent finished): speak it right away
                        threading.Thread(target=self._engine.speak_unsolicited,
                                         args=(text,), daemon=True).start()
                elif kind == "stop":
                    self._stop_engine()
                    return
        finally:
            self._stop_engine()          # stdin closed: the gateway is gone

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()


def cmd_bridge(_args, cfg) -> int:
    setup_logging(cfg)
    engine = VoiceEngine(
        cfg,
        hooks=Hooks(
            on_state=lambda name, info: emit({"type": "state", "name": name, **info}),
            on_utterance=lambda text, info: emit({"type": "asr", "text": text,
                                                  "speech_ms": info.get("speech_ms")}),
            on_answer=lambda text: emit({"type": "answer", "text": text}),
            on_error=lambda message: emit({"type": "error", "message": message}),
        ),
        once=bool(os.environ.get("HERMES_VOICE_BRIDGE_ONCE")),
        wav=os.environ.get("HERMES_VOICE_BRIDGE_WAV") or None,
        realtime=True,
        play=os.environ.get("HERMES_VOICE_PLAY", "1") != "0",
    )
    agent = BridgeAgent(timeout_s=float(cfg.get("hermes", {}).get("timeout_s") or 900))
    engine.agent = agent
    agent.attach_engine(engine)

    threading.Thread(target=agent.reader_loop, name="bridge-stdin", daemon=True).start()

    def _shutdown(*_sig):
        engine.stop()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    emit({"type": "ready", "pid": os.getpid()})
    try:
        engine.run()
    except Exception as exc:  # noqa: BLE001
        emit({"type": "fatal", "error": str(exc)})
        return 1
    return 0


def main() -> int:
    cfg = Config.load()
    return cmd_bridge(None, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
