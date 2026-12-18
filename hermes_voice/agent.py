"""Client that sends the transcript to a Hermes text gateway (a Hermes profile)
and returns the profile agent's reply text.

The contract mimics the old prime-agent subprocess: one-shot CLI per utterance,
one named session per speaker slot so context persists without mixing speakers.

    hermes -p <profile> -z "<text>" -c voice-0          # existing session, stdout = reply only
    hermes -p <profile> chat -q "<text>" --oneshot \
           --continue voice-0 --create-if-missing     # first utterance of a slot
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess

log = logging.getLogger("hermes_voice.agent")

ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
NOISE = (
    "setting up python kernel",
    "+ pip==",
    "Activate with:",
    "python kernel ready",
)

_MD_CODE = re.compile(r"```.*?```", re.S)
_MD_INLINE = re.compile(r"`([^`]*)`")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_BOLD = re.compile(r"[*_]{1,3}([^*_\n]+)[*_]{1,3}")
_MD_HEAD = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_MD_BULLET = re.compile(r"^\s{0,3}(?:[-*\u2022]|\d{1,2}[.)])\s+", re.M)
_MD_QUOTE = re.compile(r"^\s{0,3}>\s?", re.M)


def clean_output(text: str) -> str:
    text = ANSI.sub("", text or "").replace("\r", "")
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(stripped.lower().startswith(n.lower()) for n in NOISE):
            continue
        if stripped.startswith("+ ") and "pip" in stripped:
            continue
        lines.append(stripped)
    return "\n".join(lines).strip()


def to_plain(text: str) -> str:
    """Strip markdown so the TTS never reads punctuation aloud."""
    t = _MD_CODE.sub(" ", text or "")
    t = _MD_INLINE.sub(r"\1", t)
    t = _MD_LINK.sub(r"\1", t)
    t = _MD_BOLD.sub(r"\1", t)
    t = _MD_HEAD.sub("", t)
    t = _MD_BULLET.sub("", t)
    t = _MD_QUOTE.sub("", t)
    t = t.replace("**", "").replace("__", "")
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def _answer_from_report(stdout: str) -> str:
    """Extract the reply block printed by ``hermes chat -q ... --oneshot``."""
    text = ANSI.sub("", stdout or "").replace("\r", "")
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if "Hermes" in line and ("☤" in line or line.strip() == "Hermes"):
            start = i + 1
    if start is None:
        return clean_output(text)
    out = []
    for line in lines[start:]:
        if line.strip() and set(line.strip()) <= set("─—=- "):
            break
        out.append(line)
    return clean_output("\n".join(out))


class HermesAgent:
    """Ask one Hermes profile a question and get its final reply text."""

    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self.binary = str(self.cfg.get("binary") or "hermes")
        self.profile = str(self.cfg.get("profile") or "default")
        self.session_prefix = str(self.cfg.get("session_prefix") or "voice-")
        self.timeout_s = float(self.cfg.get("timeout_s") or 240)
        self.extra_args = [str(a) for a in (self.cfg.get("extra_args") or [])]

    # -- low level ---------------------------------------------------------- #
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        env = dict(os.environ)
        env.setdefault("PATH", os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", ""))
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=env, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out, err = "", "timeout"
            log.warning("hermes command timed out after %.0fs", self.timeout_s)
            return 124, out, err
        return proc.returncode, out, err

    def _base(self) -> list[str]:
        binary = shutil.which(self.binary) or self.binary
        return [binary, "-p", self.profile, *self.extra_args]

    def session_name(self, slot: int = 0) -> str:
        return f"{self.session_prefix}{int(slot)}"

    # -- public ------------------------------------------------------------- #
    def ask(self, text: str, slot: int = 0) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        name = self.session_name(slot)
        rc, out, err = self._run([*self._base(), "-z", text, "-c", name])
        if rc == 0:
            return to_plain(clean_output(out))
        if "No session found matching" not in (err or "") + (out or ""):
            log.warning("hermes exited %s: %s", rc, (err or out or "").strip()[:300])
            return ""
        # first utterance for this slot: create the named session and parse the reply
        rc, out, err = self._run([*self._base(), "chat", "-q", text, "--oneshot",
                                  "--continue", name, "--create-if-missing"])
        if rc != 0:
            log.warning("hermes chat exited %s: %s", rc, (err or out or "").strip()[:300])
            return ""
        return to_plain(_answer_from_report(out))

    def _find_session_id(self, name: str) -> str:
        rc, out, err = self._run([*self._base(), "sessions", "list"])
        if rc != 0:
            return ""
        for line in (out or "").splitlines():
            if not line.startswith(name + " "):
                continue
            tokens = line.split()
            for tok in reversed(tokens):
                if tok.startswith("local-"):
                    return tok
        return ""

    def reset(self, slot: int = 0) -> bool:
        """Delete the Hermes session of this slot so the next ask starts fresh."""
        name = self.session_name(slot)
        sid = self._find_session_id(name)
        if not sid:
            return True
        rc, out, err = self._run([*self._base(), "sessions", "delete", sid, "--yes"])
        if rc != 0:
            log.info("could not delete hermes session %s (%s): %s", name, sid, (err or out).strip()[:200])
        return rc == 0
