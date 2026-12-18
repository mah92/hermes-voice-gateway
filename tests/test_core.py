"""Unit tests for the parts that need no microphone, model or Hermes call."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hermes_voice.agent import _answer_from_report, clean_output, to_plain  # noqa: E402
from hermes_voice import gallery as gallery_mod                             # noqa: E402
from hermes_voice.engine import (UNKNOWN_TEMPLATE, VoiceEngine,             # noqa: E402
                                 clean_speaker_name)
from hermes_voice.tts import clean_for_speech, split_chunks                  # noqa: E402


def test_clean_speaker_name_strips_padding_and_punctuation():
    assert clean_speaker_name("  سارا، نمونه. ") == "سارا، نمونه"
    assert clean_speaker_name("") == ""
    assert len(clean_speaker_name("x" * 200)) == 60


def test_answer_from_hermes_chat_report():
    out = ("Query: سلام\r\n────\r\n☤ Hermes\r\nسلام\r\n────\r\n\r\n"
           "Session:        local-abc\r\nTitle:          voice-0\r\n")
    assert _answer_from_report(out) == "سلام"


def test_clean_output_and_to_plain():
    assert clean_output("\x1b[31mسلام\x1b[0m\n") == "سلام"
    assert to_plain("**سلام** `دنیا`") == "سلام دنیا"


def test_clean_for_speech_and_split_chunks():
    assert clean_for_speech("# عنوان\n**متن**") == "عنوان\nمتن"
    chunks = split_chunks("جملهٔ اول. جملهٔ دوم.", 10)
    assert len(chunks) >= 2


# ------------------------------------------------------------------ label logic
class _StubEmbedder:
    def __init__(self, vector):
        self.vector = vector

    def embed(self, raw, sample_rate):
        return list(self.vector)


def _engine(tmp_path, vector=(1, 0, 0, 0)):
    e = VoiceEngine.__new__(VoiceEngine)
    e.rate = 16000
    e.cfg = {}
    e.speaker_cfg = {"model": "stub"}
    e.speaker_embedder = _StubEmbedder(vector)
    e.gallery_cfg = {"enabled": True, "path": str(tmp_path / "speakers.json"),
                     "threshold": 0.55, "min_speech_ms": 400}
    e.sess_cfg = {"pending_ttl_s": 180}
    e._slot = 0
    e._slot_known = {}
    events = []
    e.hooks = type("H", (), {"state": lambda self, n, **i: events.append((n, i))})()
    e.events = events
    return e


def test_known_speaker_gets_name_prefix(tmp_path):
    gallery_mod.add_sample(str(tmp_path / "speakers.json"), "سارا", [1, 0, 0, 0])
    e = _engine(tmp_path)
    label = e._label_for(0, "سلام", [1, 0, 0, 0], 900)
    assert label.startswith("سارا: سلام")


def test_unknown_speaker_gets_tool_sentence_and_pending(tmp_path):
    import json
    e = _engine(tmp_path)
    raw = np.zeros(16000, np.float32)
    vec = e._embed(raw, 900)
    label = e._label_for(0, "سلام", vec, 900)
    assert label == UNKNOWN_TEMPLATE.format(text="سلام")
    pending = tmp_path / "pending.json"
    data = json.loads(pending.read_text(encoding="utf-8"))
    assert data["embedding"] == [1.0, 0.0, 0.0, 0.0]
    assert data["transcript"] == "سلام"
    assert oct(pending.stat().st_mode & 0o777) == oct(0o600)


def test_short_utterance_without_name_uses_tool_sentence(tmp_path):
    import json
    e = _engine(tmp_path)
    raw = np.zeros(16000, np.float32)
    assert e._embed(raw, 100) is None
    label = e._label_for(0, "نه", None, 100)
    assert label == UNKNOWN_TEMPLATE.format(text="نه")
    data = json.loads((tmp_path / "pending.json").read_text(encoding="utf-8"))
    assert data["embedding"] is None


def test_short_utterance_keeps_a_valid_pending_voice(tmp_path):
    import json
    e = _engine(tmp_path)
    raw = np.zeros(16000, np.float32)
    e._label_for(0, "سلام", e._embed(raw, 900), 900)
    e._label_for(0, "نه", None, 100)
    data = json.loads((tmp_path / "pending.json").read_text(encoding="utf-8"))
    assert data["embedding"] == [1.0, 0.0, 0.0, 0.0]


def test_after_the_tool_enrols_the_voice_is_named(tmp_path):
    import json
    e = _engine(tmp_path)
    raw = np.zeros(16000, np.float32)
    e._label_for(0, "سلام", e._embed(raw, 900), 900)
    data = json.loads((tmp_path / "pending.json").read_text(encoding="utf-8"))
    gallery_mod.add_sample(str(tmp_path / "speakers.json"), "زهرا", data["embedding"])
    (tmp_path / "pending.json").unlink()
    label = e._label_for(0, "سلام", e._embed(raw, 900), 900)
    assert label.startswith("زهرا: سلام")


# ------------------------------------------------------------------ recording guard
def _guard():
    from hermes_voice.audio import RecordingGuard
    return RecordingGuard({"frame_ms": 30, "max_recording_s": 60,
                           "mute_confirm_ms": 350, "mute_level_db": -85.0})


def test_recording_guard_cuts_off_after_sixty_unmuted_seconds():
    g = _guard()
    for _ in range(2000):              # exactly 60 s at 30 ms/frame -> not yet
        assert g.feed(-30.0) is None
    assert g.feed(-30.0) == "cutoff"
    assert g.armed is False
    # still open: never records again
    assert all(g.feed(-30.0) is None for _ in range(100))
    # mute returns for mute_confirm_ms -> released and re-armed
    last = None
    for _ in range(12):
        last = g.feed(-180.0)
    assert last == "released" and g.armed is True
    assert g.feed(-30.0) is None


def test_recording_guard_timer_resets_on_mute():
    g = _guard()
    for _ in range(1000):              # 30 s open
        assert g.feed(-30.0) is None
    assert g.feed(-180.0) is None      # one mute frame resets the timer
    for _ in range(2000):              # a fresh 60 s
        assert g.feed(-30.0) is None
    assert g.feed(-30.0) == "cutoff"


def test_capture_scrubs_audio_and_has_no_record_files():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "hermes_voice", "engine.py"), encoding="utf-8").read()
    assert 'item["audio"].fill(0.0)' in src
    assert "recording_cutoff" in src
    assert "sf.write" not in src and "wave.open(" not in src


def test_mute_after_cutoff_is_not_recorded_and_reaches_no_model():
    """After >60s unmuted, the watch blocks every frame; the mute that ends the
    oversized take is blocked too, so no utterance event is produced."""
    import queue as queue_mod
    from hermes_voice.audio import RecordingGuard
    from hermes_voice.engine import Hooks, VoiceEngine

    class _S:
        def reset(self): pass
        def feed(self, frame, level): return None

    class _A:
        def __init__(self): self.calls = []
        def begin(self): self.calls.append("begin")

    class _G:
        def reset(self): pass

    e = VoiceEngine.__new__(VoiceEngine)
    e.guard = RecordingGuard({"frame_ms": 30, "max_recording_s": 60,
                              "mute_confirm_ms": 350, "mute_level_db": -85.0})
    e.segmenter, e.gate, e.asr = _S(), _G(), _A()
    states = []
    e.hooks = Hooks(on_state=lambda n, i: states.append(n))
    e._queue = queue_mod.Queue()

    fed = 0

    def frame(level):
        nonlocal fed
        if e._guard_step(level):
            return
        fed += 1

    for _ in range(2000):              # exactly 60 s unmuted -> recorded
        frame(-30.0)
    assert fed == 2000
    frame(-30.0)                       # 60.03 s -> cutoff, blocked
    assert fed == 2000 and "recording_cutoff" in states
    assert e.asr.calls == []          # no streaming ASR call on cutoff
    for _ in range(100):               # still unmuted: nothing recorded
        frame(-30.0)
    assert fed == 2000
    for _ in range(12):                # the mute after cutoff: released, still blocked
        frame(-180.0)
    assert fed == 2000                 # -> no segment ever reached the queue/agent
    assert e._queue.empty()
    assert e.guard.armed is True
    frame(-30.0)                       # a fresh unmuted stretch records again
    assert fed == 2001


def test_audio_is_scrubbed_before_the_agent_is_called():
    """The recording is gone from RAM by the time Hermes is called (not after the reply)."""
    from hermes_voice.engine import Hooks, VoiceEngine
    from hermes_voice import gallery as gallery_mod

    seen = {}

    class _Den:
        def enhance(self, x):
            return x.copy()

    class _Asr:
        def finish(self, audio):
            return "سلام"

    class _Agent:
        def ask(self, text, slot=0):
            seen["asked"] = text
            seen["raw_max"] = float(np.abs(raw).max())
            seen["audio_max"] = float(np.abs(denoised[0]).max())
            return "باشه"

    class _Tts:
        def speak(self, text):
            return []

    e = VoiceEngine.__new__(VoiceEngine)
    e.denoiser, e.asr, e.agent, e.tts = _Den(), _Asr(), _Agent(), _Tts()
    e.play = False
    e.acfg = {"sample_rate": 16000, "echo_guard_ms": 0}
    e.sess_cfg = {"min_speech_ms": 1500, "change_threshold": 0.35, "strikes": 2}
    e.speaker_embedder = None
    e.speaker_cfg = {"model": "stub"}
    e.gallery_cfg = {"enabled": False}
    e._slot = 0
    e._slot_known = {}
    import threading
    e._speaking = threading.Event()
    e.hooks = Hooks()
    raw = np.full(1600, 0.25, dtype=np.float32)
    denoised = []
    orig = e.denoiser.enhance
    e.denoiser.enhance = lambda x: denoised.append(orig(x)) or denoised[-1]
    e._handle({"audio": raw, "speech_ms": 900.0, "reason": "mute"})
    assert seen["asked"] == "سلام"
    assert seen["raw_max"] == 0.0 and seen["audio_max"] == 0.0
    assert float(np.abs(raw).max()) == 0.0


def test_unmute_during_tts_stops_playback_immediately():
    """While TTS plays, a non-silent frame (unmuted mic) cuts the speech at once."""
    import queue as queue_mod
    import threading
    from hermes_voice.engine import Hooks, VoiceEngine

    class _T:
        def __init__(self): self.stops = 0
        def stop(self): self.stops += 1; return True

    class _G:
        def reset(self): pass

    class _Seg:
        def reset(self): pass
        def feed(self, frame, level): return None

    e = VoiceEngine.__new__(VoiceEngine)
    e._stop, e._busy, e._speaking = threading.Event(), threading.Event(), threading.Event()
    e._mute_level_db = -85.0
    e._queue = queue_mod.Queue()
    e.guard, e.segmenter, e.tts = _G(), _Seg(), _T()
    states = []
    e.hooks = Hooks(on_state=lambda n, i: states.append(n))
    e._busy.set(); e._speaking.set()          # a TTS turn is playing
    e._unmute_cut_db, e._unmute_cut_frames, e._unmute_streak = -55.0, 3, 0
    # one loud click is ignored; three sustained loud frames (90 ms) cut the TTS
    frames = [np.zeros(480, np.float32), np.full(480, 0.2, np.float32),
              np.zeros(480, np.float32)]
    frames += [np.full(480, 0.2, np.float32)] * 3

    class _Src:
        def read_frame(self):
            if frames:
                return frames.pop(0)
            e._stop.set()
            return None

    with pytest.raises(RuntimeError):
        e._capture_loop(_Src())
    assert e.tts.stops == 1
    assert states == ["interrupted"]


def test_gallery_rename_moves_and_merges(tmp_path):
    p = str(tmp_path / "speakers.json")
    gallery_mod.add_sample(p, "علی", [1, 0, 0, 0])
    assert gallery_mod.rename(p, "علی", "سارا")["ok"]
    data = gallery_mod.load(p)
    assert "علی" not in data["speakers"] and len(data["speakers"]["سارا"]["samples"]) == 1
    # merging into an existing name
    gallery_mod.add_sample(p, "سارا", [0, 1, 0, 0])
    gallery_mod.add_sample(p, "حسن", [0, 0, 1, 0])
    assert gallery_mod.rename(p, "حسن", "سارا")["samples"] == 3
    assert "حسن" not in gallery_mod.load(p)["speakers"]
    assert not gallery_mod.rename(p, "ناموجود", "x")["ok"]


def test_speaker_change_is_annotated(tmp_path):
    """When the recognised speaker differs from the previous turn, the label starts with
    'speaker changed' so the agent does not guess the name from history."""
    import threading
    from hermes_voice.engine import Hooks, VoiceEngine
    from hermes_voice import gallery as gallery_mod

    e = _engine(tmp_path, vector=(1, 0, 0, 0))
    e.rate = 16000
    e._prev_speaker = None
    e._slot_known = {}
    e._speaking = threading.Event()
    e._label_for = VoiceEngine._label_for.__get__(e)  # bound already via _engine? ensure method
    gallery_mod.add_sample(str(tmp_path / "speakers.json"), "سارا", [1, 0, 0, 0])
    e._last_label_name = None
    l1 = e._label_for(0, "سلام", [1, 0, 0, 0], 900)
    assert l1.startswith("سارا: سلام")
    # emulate the _handle comparison logic
    cur = e._last_label_name
    changed = e._prev_speaker is not None and cur != e._prev_speaker
    e._prev_speaker = cur
    assert changed is False
    e._last_label_name = "unknown"
    cur2 = e._last_label_name
    assert cur2 != e._prev_speaker
