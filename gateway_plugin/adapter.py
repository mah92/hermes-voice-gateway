"""Speakerphone platform adapter for Hermes Gateway.

This makes the speakerphone a standard Hermes *platform* (like Bale/Soroush):
the gateway owns the conversation session, tools, memory, cron and reply
routing.  The audio side lives in the local hermes-voice project and is run
as a child process over JSON lines:

    child stdout: {"type":"utterance","text":"<name>: سلام"}   -> becomes the user message
    child stdin:  {"type":"reply","text":"..."}             -> spoken by Chatterbox TTS
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger("gateway.platforms.voice")

PROJECT_DIR = os.environ.get("HERMES_VOICE_HOME") or os.path.expanduser("~/AI/hermes-voice")
VOICE_PYTHON = (os.environ.get("HERMES_VOICE_PYTHON")
                or next((p for p in (os.path.expanduser("~/miniconda3/envs/hermes/bin/python"),
                                     shutil.which("python3") or "") if p and os.path.exists(p)),
                        "python3"))
CHAT_ID = "speakerphone"
CHAT_NAME = "Speakerphone"
USER_ID = "speakerphone-user"
UNKNOWN_PREFIXES = ("پیام از یک صدای ناشناس", "کاربر ناشناس")


def _speaker_of(text: str) -> str:
    """Known speaker name from the engine's label ("علی: ..."), else "".

    Unknown-speaker messages start with the instruction sentence, not a name.
    """
    s = (text or "").strip()
    if s.startswith(UNKNOWN_PREFIXES):
        return ""
    first = s.split("\n", 1)[0]
    if ":" in first:
        name = first.split(":", 1)[0].strip()
        if 0 < len(name) <= 40:
            return name
    return ""


def _chat_for(speaker: str) -> tuple[str, str, str]:
    """Per-speaker gateway chat so each speaker gets their own Hermes session.

    The family shares one speakerphone; a mixed session made the (thinking-off)
    model confuse names across turns. A stable hash keeps chat_id key-safe.
    """
    if not speaker:
        return CHAT_ID, CHAT_NAME, USER_ID
    digest = hashlib.sha1(speaker.encode("utf-8")).hexdigest()[:10]
    return f"sp-{digest}", f"Speakerphone ({speaker})", f"sp-{digest}"


def check_requirements() -> bool:
    return (os.path.exists(os.path.join(PROJECT_DIR, "hermes_voice", "bridge.py"))
            and os.path.exists(VOICE_PYTHON))


def validate_config(config) -> bool:
    return check_requirements()


def is_connected(config=None) -> bool:
    return check_requirements()


def _env_enablement() -> Optional[dict]:
    if not check_requirements():
        return None
    # the speakerphone chat is its own home channel: without one the gateway
    # adds a "no home channel set; run /sethome" notice on the first turn
    home = (os.environ.get("VOICE_HOME_CHANNEL") or CHAT_ID).strip()
    return {"extra": {"project_dir": PROJECT_DIR},
            "home_channel": {"chat_id": home, "name": CHAT_NAME}}


def register(ctx) -> None:
    from gateway.config import Platform

    ctx.register_platform(
        name="voice",
        label="Speakerphone",
        adapter_factory=lambda cfg: VoiceAdapter(cfg),
        check_fn=check_requirements,
        validate_config=validate_config,
        is_connected=is_connected,
        required_env=[],
        install_hint="hermes-voice project at " + PROJECT_DIR,
        env_enablement_fn=_env_enablement,
        trusted_inbound=True,      # local microphone: physical presence is the auth
        max_message_length=4000,
        emoji="🎙️",
        pii_safe=False,
        platform_hint=(
            "You are talking with the user through a speakerphone; your answers are "
            "read aloud by a Persian TTS engine. Reply in plain, natural spoken "
            "Persian (no markdown, lists, URLs or emoji). The incoming text is "
            "prefixed with the recognised speaker's name (or an unknown-speaker "
            "instruction asking the name and to call the speaker_enroll tool)."
        ),
    )


from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)


class VoiceAdapter(BasePlatformAdapter):
    """Speakerphone <-> gateway bridge."""

    supports_code_blocks: bool = False
    # every outbound is spoken by TTS: setup notices ("no home channel", etc.)
    # must not be read over the user's actual answer
    delivers_platform_notices: bool = False
    supports_status_text: bool = False
    splits_long_messages: bool = False
    typed_command_prefix: str = "/"

    def __init__(self, config: PlatformConfig) -> None:
        super().__init__(config, Platform("voice"))
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._running = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._write_lock = threading.Lock()
        self._seq = 0

    # ------------------------------------------------------------------ #
    async def connect(self, *, is_reconnect: bool = False) -> bool:
        if self._running:
            return True
        if not check_requirements():
            logger.error("[voice] hermes-voice project or python missing (%s, %s)",
                         PROJECT_DIR, VOICE_PYTHON)
            return False
        self._loop = asyncio.get_running_loop()
        env = dict(os.environ)
        # the gateway runs a different interpreter/venv: never let its
        # PYTHONHOME/PYTHONPATH leak into the hermes-voice child (numpy breaks)
        for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
            env.pop(key, None)
        env["PYTHONUNBUFFERED"] = "1"
        try:
            self._proc = subprocess.Popen(
                [VOICE_PYTHON, "-m", "hermes_voice.bridge"],
                cwd=PROJECT_DIR, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=None, text=True, bufsize=1,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("[voice] cannot start hermes_voice.bridge: %s", exc)
            return False
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name="voice-bridge-reader",
                                        daemon=True)
        self._reader.start()
        self._mark_connected()
        logger.info("[voice] hermes-voice bridge started (pid=%s)", self._proc.pid)
        return True

    async def disconnect(self) -> None:
        self._running = False
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.stdin:
                    with self._write_lock:
                        proc.stdin.write(json.dumps({"type": "stop"}) + "\n")
                        proc.stdin.flush()
            except Exception:  # noqa: BLE001
                pass
            try:
                await asyncio.to_thread(proc.wait, 5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        self._mark_disconnected()
        logger.info("[voice] hermes-voice bridge stopped")

    # ------------------------------------------------------------------ #
    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    logger.debug("[voice] non-json line: %r", line[:160])
                    continue
                kind = msg.get("type")
                if kind == "utterance":
                    text = str(msg.get("text") or "").strip()
                    if text and self._loop is not None:
                        asyncio.run_coroutine_threadsafe(self._on_utterance(text, msg),
                                                          self._loop)
                elif kind == "state" and msg.get("name") in ("speech", "interrupted",
                                                             "recording_cutoff"):
                    logger.info("[voice] state: %s %s", msg.get("name"),
                                {k: v for k, v in msg.items() if k not in ("type", "name")})
                elif kind == "ready":
                    logger.info("[voice] bridge ready (pid=%s)", msg.get("pid"))
                elif kind == "fatal":
                    logger.error("[voice] bridge fatal: %s", msg.get("error"))
                else:
                    logger.debug("[voice] event: %s", msg)
        finally:
            logger.warning("[voice] bridge process ended")
            self._running = False

    async def _on_utterance(self, text: str, raw: dict) -> None:
        self._seq += 1
        # unique across adapter restarts: the gateway dedups by native message id,
        # so a restarted counter ("1", "2", ...) collides with older admissions
        message_id = f"voice-{time.time_ns()}-{self._seq}"
        speaker = _speaker_of(text)
        chat_id, chat_name, user_id = _chat_for(speaker)
        source = self.build_source(
            chat_id=chat_id, chat_name=chat_name, chat_type="dm",
            user_id=user_id, user_name=speaker or CHAT_NAME, message_id=message_id,
        )
        event = MessageEvent(
            text=text,
            message_type=MessageType.TEXT,
            user_id=user_id,
            user_name=speaker or CHAT_NAME,
            source=source,
            raw_message=raw,
            message_id=message_id,
            timestamp=datetime.now(),
        )
        await self.handle_message(event)

    # ------------------------------------------------------------------ #
    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return SendResult(success=False, error="hermes-voice bridge is not running")
        try:
            with self._write_lock:
                proc.stdin.write(json.dumps({"type": "reply", "text": content},
                                            ensure_ascii=False) + "\n")
                proc.stdin.flush()
        except Exception as exc:  # noqa: BLE001
            return SendResult(success=False, error=f"voice send failed: {exc}")
        return SendResult(success=True, message_id=str(int(time.time() * 1000)))

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": CHAT_NAME, "type": "dm", "chat_id": chat_id}
