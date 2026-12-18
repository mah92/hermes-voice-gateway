"""The voice loop for a Hermes profile: capture -> mute -> ASR -> speaker name ->
Hermes text gateway -> TTS -> speaker.

Mechanism identical to the old prime-voice gateway: the microphone is live while
the user talks and the hardware mute ends the utterance (digital silence). The
transcript is labelled with the recognised speaker name ("<name>: ...") and sent to
the Hermes profile; an unknown voice gets the marker "(شناخته نشد، پرسیده شود)"
and, after its name answer, is enrolled into the local speaker gallery.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .agent import HermesAgent
from .asr import AsrPipeline
from .audio import (AudioSource, EnergyGate, RecordingGuard, SourceSpec,
                    UtteranceSegmenter, dbfs)
from . import denoise as denoise_mod
from .denoise import HushDenoiser
from . import gallery as gallery_mod
from . import speaker as speaker_mod
from .tts import ChatterboxTts

log = logging.getLogger("hermes_voice.engine")

UNKNOWN_TEMPLATE = (
    "پیام از یک صدای ناشناس است؛ هنوز نام این گوینده را نمی‌دانی. اسم قبلی را حدس نزن و "
    "او را با هیچ اسمی خطاب نکن. فقط بپرس «اسمت چیه؟» و تا اسمش را نگفته به سؤالش جواب نده. "
    "وقتی اسم را گفت، ابزار mcp__speaker_gallery__speaker_enroll را با name=\"اسم\" صدا بزن "
    "تا همین صدای ناشناس آخر با آن اسم ثبت شود. متن کاربر: {text}"
)


def clean_speaker_name(text: str) -> str:
    """Normalise a spoken name for the gallery: trim padding/punctuation, cap length."""
    s = " ".join((text or "").split())
    return s.strip(" .,!?:;،؛؟!").strip()[:60]


@dataclass
class Hooks:
    """Every state change of the loop goes through here (plugin surface)."""

    on_state: Callable[[str, dict], None] | None = None
    on_partial: Callable[[str], None] | None = None
    on_utterance: Callable[[str, dict], None] | None = None
    on_answer: Callable[[str], None] | None = None
    on_error: Callable[[str], None] | None = None

    def _fire(self, fn, *args) -> None:
        if fn is None:
            return
        try:
            fn(*args)
        except Exception:  # noqa: BLE001
            log.exception("hook failed")

    def state(self, name: str, **info) -> None:
        self._fire(self.on_state, name, info)

    def partial(self, text: str) -> None:
        self._fire(self.on_partial, text)

    def utterance(self, text: str, info: dict) -> None:
        self._fire(self.on_utterance, text, info)

    def answer(self, text: str) -> None:
        self._fire(self.on_answer, text)

    def error(self, message: str) -> None:
        self._fire(self.on_error, message)


class VoiceEngine:
    def __init__(self, cfg, hooks: Hooks | None = None, once: bool = False,
                 wav: str | None = None, realtime: bool = True, play: bool = True):
        self.cfg = cfg.raw
        self.prefix = cfg.get("prefix") or os.getcwd()
        self.acfg = cfg["audio"]
        self.hooks = hooks or Hooks()
        self.once = once
        self.wav = wav
        self.realtime = realtime
        self.play = play
        self.spec = SourceSpec.parse(self.acfg["source"])
        extra = [s for s in (self.acfg.get("sources") or []) if s]
        ordered = [str(self.spec)] + [s for s in extra if s != str(self.spec)]
        self.specs = [SourceSpec.parse(s) for s in ordered]
        self.rate = int(self.acfg["sample_rate"])
        self.gate = EnergyGate(self.acfg)
        self.segmenter = UtteranceSegmenter(self.acfg, self.gate)
        self.guard = RecordingGuard(self.acfg)

        # fail fast: a required denoiser is validated before the heavy models load
        try:
            swept = denoise_mod.sweep_stale_scratch()
            if swept:
                log.info("removed %d stale denoiser scratch dir(s) from a previous run", swept)
        except Exception:                                   # noqa: BLE001
            pass
        self.denoiser = HushDenoiser(cfg.get("denoise") or {}, self.rate)
        self.asr = AsrPipeline(cfg["asr"])
        self.agent = HermesAgent(cfg["hermes"])
        self.tts = ChatterboxTts(cfg["tts"])
        if self.denoiser.enabled:
            log.info("hush denoiser: %s", self.denoiser.binary)

        # speaker embeddings: computed in memory per utterance; only enrolment
        # vectors are persisted, in the gallery file (0600)
        scfg = dict(cfg.get("speaker") or {})
        self.speaker_cfg = scfg
        self.speaker_embedder = None
        if scfg.get("enabled", True):
            model = scfg.get("model") or os.path.join(
                self.prefix, "models", "speaker", speaker_mod.DEFAULT_MODEL)
            self.speaker_embedder = speaker_mod.SpeakerEmbedder(
                model, num_threads=int(scfg.get("num_threads", 1)))
            if not self.speaker_embedder.available:
                log.warning("speaker model not found at %s; speaker names are not detected", model)
                self.speaker_embedder = None
        gcfg = dict(cfg.get("gallery") or {})
        self.gallery_cfg = gcfg
        self.sess_cfg = dict(cfg.get("session") or {})

        self._slot = 0
        self._centroid = None
        self._n_emb = 0
        self._strikes = 0
        self._slot_known: dict[int, str] = {}
        self._prev_speaker = None                   # last turn's speaker id ("name" / "unknown")

        self._queue: queue.Queue = queue.Queue()
        self._busy = threading.Event()
        self._speaking = threading.Event()          # TTS playback is in progress
        self._mute_level_db = float(self.acfg.get("mute_level_db", -85.0))
        # unmute-during-playback cut: loud (not click) and sustained a few frames
        self._unmute_cut_db = float(self.acfg.get("unmute_cut_db", -55.0))
        self._unmute_cut_frames = max(1, int(self.acfg.get("unmute_cut_frames", 3)))
        self._unmute_streak = 0
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._source: AudioSource | None = None

    # ------------------------------------------------------------------ #
    # worker: final ASR -> speaker label -> Hermes -> speech
    # ------------------------------------------------------------------ #
    def _start_worker(self) -> None:
        self._worker = threading.Thread(target=self._worker_loop, name="agent-worker", daemon=True)
        self._worker.start()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._busy.set()
            try:
                self._handle(item)
            except Exception as exc:  # noqa: BLE001
                log.exception("utterance failed")
                self.hooks.error(str(exc))
                self.hooks.state("listening")
            finally:
                # temporary recording: scrub the utterance audio as soon as it was
                # transcribed (or failed), so nothing stays in memory afterwards
                try:
                    item["audio"].fill(0.0)
                except Exception:  # noqa: BLE001
                    pass
                item.pop("audio", None)
                self._busy.clear()
                if self.once:
                    self._stop.set()

    def _speaker_turn(self, raw, speech_ms: float) -> dict:
        """Keep the slot, or open a new one when the voice changes (three guards)."""
        info = {"slot": self._slot, "changed": False, "score": None}
        if self.speaker_embedder is None or speech_ms < float(self.sess_cfg.get("min_speech_ms", 1500)):
            return info
        try:
            vec = self.speaker_embedder.embed(raw, self.rate)
        except Exception as exc:                            # noqa: BLE001
            log.warning("speaker embedding failed: %s", exc)
            return info
        if not vec:
            return info
        if self._centroid is None:
            self._centroid, self._n_emb = list(vec), 1
            info["score"] = 1.0
            return info
        score = float(np.dot(np.asarray(vec), np.asarray(self._centroid)))
        info["score"] = round(score, 3)
        if score < float(self.sess_cfg.get("change_threshold", 0.35)):
            self._strikes += 1
            log.info("voice differs from the session (%.3f, strike %d/%d)",
                     score, self._strikes, int(self.sess_cfg.get("strikes", 2)))
            if self._strikes >= int(self.sess_cfg.get("strikes", 2)):
                self._slot += 1
                self._centroid, self._n_emb, self._strikes = list(vec), 1, 0
                info.update(slot=self._slot, changed=True, score=round(score, 3))
                log.info("new speaker -> slot %d", self._slot)
            return info
        self._strikes = 0
        self._n_emb += 1
        acc = (np.asarray(self._centroid) * (self._n_emb - 1) + np.asarray(vec)) / self._n_emb
        norm = float(np.linalg.norm(acc)) or 1.0
        self._centroid = list(acc / norm)
        return info

    # ------------------------------------------------------------------ #
    # speaker gallery
    # ------------------------------------------------------------------ #
    def _gallery_enabled(self) -> bool:
        return bool(self.gallery_cfg.get("enabled", True)) and self.speaker_embedder is not None

    def _embed(self, raw, speech_ms: float):
        if not self._gallery_enabled():
            return None
        if speech_ms < float(self.gallery_cfg.get("min_speech_ms", 400)):
            return None
        try:
            return self.speaker_embedder.embed(raw, self.rate)
        except Exception as exc:                            # noqa: BLE001
            log.warning("gallery embedding failed: %s", exc)
            return None

    def _identify(self, vec) -> dict | None:
        if vec is None or not self._gallery_enabled():
            return None
        try:
            data = gallery_mod.load(str(self.gallery_cfg.get("path") or ""))
            return gallery_mod.identify(data, vec, float(self.gallery_cfg.get("threshold", 0.55)))
        except Exception as exc:                            # noqa: BLE001
            log.warning("gallery identify failed: %s", exc)
            return None

    def _pending_path(self) -> str:
        path = str(self.gallery_cfg.get("path") or "")
        return os.path.join(os.path.dirname(path), "pending.json") if path else ""

    def _save_pending(self, vec, speech_ms: float, text: str) -> bool:
        """Store the last unknown voice (embedding only) for the speaker_enroll tool."""
        path = self._pending_path()
        if not path:
            return False
        try:
            old = None
            try:
                with open(path, encoding="utf-8") as f:
                    old = json.load(f)
            except (OSError, json.JSONDecodeError):
                old = None
            if vec is None and isinstance(old, dict) and old.get("embedding"):
                return True  # keep the valid pending voice; a short utterance must not erase it
            data = {
                "version": 1,
                "updated": time.time(),
                "embedding": [round(float(x), 6) for x in vec] if vec is not None else None,
                "dim": len(vec) if vec is not None else 0,
                "speech_ms": round(float(speech_ms), 1),
                "transcript": text,
                "model": str(self.speaker_cfg.get("model") or ""),
            }
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, path)
            os.chmod(path, 0o600)
            log.info("unknown voice saved for the speaker_enroll tool (%s)", path)
            return True
        except Exception as exc:                            # noqa: BLE001
            log.warning("could not save the pending unknown voice: %s", exc)
            return False

    def _label_for(self, slot: int, text: str, vec, speech_ms: float) -> str:
        """Decide the transcript handed to Hermes: named, or the unknown-user sentence."""
        if not self._gallery_enabled():
            return text
        if vec is not None:
            hit = self._identify(vec)
            if hit and hit.get("matched"):
                name = str(hit["name"])
                self._slot_known[slot] = name
                self._last_label_name = name
                log.info("speaker recognised: %s (%.3f)", name, hit["score"])
                self.hooks.state("speaker_known", speaker=name, score=hit["score"])
                return f"{name}: {text}"
            self._save_pending(vec, speech_ms, text)
            self._last_label_name = "unknown"
            best = f" (nearest {hit['name']} {hit['score']:.3f})" if hit else ""
            log.info("speaker not recognised%s -> ask the agent to enrol via speaker_enroll", best)
            return UNKNOWN_TEMPLATE.format(text=text)

        # too short for an embedding: reuse the slot's name when we already know it
        name = self._slot_known.get(slot) or ""
        if name:
            self._last_label_name = name
            return f"{name}: {text}"
        self._save_pending(None, speech_ms, text)
        log.info("utterance too short for a speaker embedding -> ask the agent to enrol")
        return UNKNOWN_TEMPLATE.format(text=text)

    # ------------------------------------------------------------------ #
    # one utterance
    # ------------------------------------------------------------------ #
    @staticmethod
    def _scrub(*arrays) -> None:
        """Zero utterance audio in RAM as soon as it is no longer needed."""
        for arr in arrays:
            try:
                if arr is not None:
                    arr.fill(0.0)
            except Exception:  # noqa: BLE001
                pass

    def _beep_cue(self, freq: int) -> None:
        """Short audible cue (after ASR / before TTS); no-op for stub TTS in tests."""
        fn = getattr(self.tts, "beep", None)
        if fn is None:
            return
        try:
            fn(freq)
        except Exception as exc:                            # noqa: BLE001
            log.debug("beep cue failed: %s", exc)

    def _handle(self, item: dict) -> None:
        raw: np.ndarray = item["audio"]
        speech_ms = float(item.get("speech_ms") or 0.0)
        audio = None
        try:
            audio = self.denoiser.enhance(raw)
        except Exception as exc:                            # noqa: BLE001
            log.error("denoiser failed: %s", exc)
            self._scrub(raw)
            self.hooks.error(f"denoiser: {exc}")
            self.hooks.state("listening")
            return
        self.hooks.state("transcribing", speech_ms=speech_ms, reason=item.get("reason"))
        text = self.asr.finish(audio)
        if not text:
            log.info("empty transcript")
            self._scrub(raw, audio)
            self.hooks.state("listening")
            return
        log.info("utterance (%s, %.1fs speech): %s", item.get("reason"),
                 speech_ms / 1000.0, text)
        self._beep_cue(880)                     # cue 1: speech -> text is done

        who = self._speaker_turn(raw, speech_ms)
        if who["changed"]:
            self.hooks.state("new_speaker", slot=who["slot"], score=who["score"])
        slot = int(self._slot)
        self.hooks.utterance(text, {"speech_ms": speech_ms, "reason": item.get("reason"),
                                    "speaker_slot": slot, "changed": who["changed"],
                                    "score": who["score"]})

        vec = self._embed(raw, speech_ms)
        self._last_label_name = None
        labelled = self._label_for(slot, text, vec, speech_ms)
        cur_speaker = self._last_label_name                 # "name" or "unknown"
        changed = bool(who.get("changed"))
        prev = getattr(self, "_prev_speaker", None)
        if (prev is not None and cur_speaker is not None and cur_speaker != prev):
            changed = True
        if changed and cur_speaker not in (None, "unknown"):
            # tell the agent in plain speech who is talking now (no marker jargon)
            if prev and prev != "unknown":
                labelled = f"من {cur_speaker} ام. دیگه {prev} نیستم.\n" + labelled
            else:
                labelled = f"من {cur_speaker} ام.\n" + labelled
        if cur_speaker is not None:
            self._prev_speaker = cur_speaker
        log.info("to hermes (slot %d): %s", slot, labelled)

        # the recording is temporary: after transcription + speaker embedding the
        # raw audio is zeroed BEFORE the Hermes call (which may take minutes)
        self._scrub(raw, audio)

        self.hooks.state("thinking", slot=slot)
        reply = self.agent.ask(labelled, slot=slot)
        if not reply:
            log.warning("hermes returned no reply")
            self.hooks.error("hermes returned no reply")
            self.hooks.state("listening")
            return
        self.hooks.answer(reply)
        self.hooks.state("speaking")
        self._beep_cue(1240)                    # cue 2: text -> speech is starting
        self._unmute_streak = 0
        self._speaking.set()
        try:
            if self.play:
                self.tts.speak(reply)
            else:
                log.info("playback skipped (--no-play)")
        except Exception as exc:                            # noqa: BLE001
            log.exception("tts failed")
            self.hooks.error(f"TTS: {exc}")
        finally:
            self._speaking.clear()
        time.sleep(float(self.acfg.get("echo_guard_ms", 450)) / 1000.0)
        self.hooks.state("listening")

    def speak_unsolicited(self, text: str) -> None:
        """Speak a gateway message that arrived outside an active ask() turn
        (e.g. the answer produced when a background subagent finishes)."""
        text = (text or "").strip()
        if not text:
            return
        log.info("unsolicited reply from gateway (%d chars): %s", len(text), text[:120])
        self._busy.set()
        try:
            self.hooks.state("speaking")
            self._beep_cue(1240)
            self._unmute_streak = 0
            self._speaking.set()
            try:
                if self.play:
                    self.tts.speak(text)
            except Exception as exc:                        # noqa: BLE001
                log.exception("tts failed")
                self.hooks.error(f"TTS: {exc}")
            finally:
                self._speaking.clear()
            time.sleep(float(self.acfg.get("echo_guard_ms", 450)) / 1000.0)
        finally:
            self._busy.clear()
            self.hooks.state("listening")

    # ------------------------------------------------------------------ #
    # capture loop
    # ------------------------------------------------------------------ #
    def _calibrate(self, source: AudioSource) -> None:
        frames_needed = max(5, int(int(self.acfg["calibrate_ms"]) / int(self.acfg["frame_ms"])))
        levels = []
        for _ in range(frames_needed):
            frame = source.read_frame()
            if frame is None:
                break
            levels.append(dbfs(frame))
        self.gate.calibrate(levels)
        log.info("calibrated: floor=%.1f dBFS threshold=%.1f dBFS%s",
                 self.gate.noise_floor_db, self.gate.threshold_db,
                 " (source looks MUTED)" if self.gate.muted else "")

    def run(self) -> None:
        self._start_worker()
        if self.wav:
            from .audio import FileSource

            source = FileSource(self.wav, self.rate, int(self.acfg["frame_ms"]),
                                realtime=self.realtime)
            self.hooks.state("starting", source=f"file:{self.wav}")
            self._source = source
            try:
                self._calibrate(source)
                source.start()  # rewind: calibration consumed the first frames
                self.hooks.state("listening")
                try:
                    self._capture_loop(source)
                except RuntimeError as exc:
                    if "capture stream ended" not in str(exc):
                        raise
            finally:
                source.stop()
                self._source = None
            deadline = time.time() + 180
            while (not self._queue.empty() or self._busy.is_set()) and time.time() < deadline:
                time.sleep(0.1)
            return

        self.hooks.state("starting", sources=", ".join(str(s) for s in self.specs))
        backoff = 1.0
        idx = 0
        while not self._stop.is_set():
            spec = self.specs[idx % len(self.specs)]
            source = AudioSource(spec, self.rate, int(self.acfg["frame_ms"]))
            try:
                source.start()
                time.sleep(0.15)
                if not self._source_alive(source):
                    raise RuntimeError("no audio frames (device busy, missing, or unplugged)")
            except Exception as exc:  # noqa: BLE001
                log.error("cannot open source %s: %s", spec, exc)
                self.hooks.error(f"cannot open {spec}: {exc}")
                try:
                    source.stop()
                except Exception:  # noqa: BLE001
                    log.debug("source.stop() after a failed open raised", exc_info=True)
                idx += 1
                if idx % len(self.specs) == 0:
                    if self.once:
                        return
                    log.warning("no usable source; retrying in %.1fs", backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 15.0)
                continue
            self._source = source
            try:
                self._calibrate(source)
                self.hooks.state("listening", source=str(spec))
                backoff = 1.0
                self._capture_loop(source)
            except Exception as exc:  # noqa: BLE001
                log.warning("capture from %s ended: %s", spec, exc)
            finally:
                source.stop()
                self._source = None
            if self._stop.is_set() or self.once:
                break
            idx += 1  # USB first, then Bluetooth / other sources
            time.sleep(0.3)

    def _source_alive(self, source: AudioSource) -> bool:
        for _ in range(20):  # ~0.6 s
            frame = source.read_frame()
            if frame is not None:
                return True
        return False

    def _guard_step(self, level: float) -> bool:
        """True when this frame must not be recorded (cut-off / waiting for the mute).

        After the unmuted limit is exceeded nothing is recorded until the mute
        returns, and that mute is NOT sent to the model: no utterance event is
        produced on the release path, so the agent is never called for the
        oversized take. Recording resumes only on the next fresh unmuted stretch.
        """
        ev = self.guard.feed(level)
        if ev == "cutoff":
            log.warning("microphone stayed unmuted for more than %.0fs; "
                        "recording cut off and discarded",
                        self.guard.max_recording_s)
            self.segmenter.reset()
            self.gate.reset()
            self.hooks.state("recording_cutoff", limit_s=self.guard.max_recording_s)
            return True
        if ev == "released":
            log.info("microphone muted after a cut-off; nothing sent to the model, "
                     "recording re-armed")
            self.segmenter.reset()
            self.gate.reset()
            self.hooks.state("listening")
            return True
        return not self.guard.armed

    def _capture_loop(self, source: AudioSource) -> None:
        # ASR is offline-only: frames are collected by the segmenter and decoded
        # once (non-streaming Shenava) after the mute ends the utterance.
        speaking_state = False
        while not self._stop.is_set():
            frame = source.read_frame()
            if frame is None:
                raise RuntimeError("capture stream ended")

            # Hermes/TTS turn in progress: keep draining, never transcribe the speaker
            if self._busy.is_set():
                if speaking_state:
                    speaking_state = False
                    self.segmenter.reset()
                # If the user unmutes the microphone while TTS is playing, cut the
                # speech immediately: the mic would otherwise hear TTS and loop.
                if self._speaking.is_set():
                    level = dbfs(frame)
                    if level > self._unmute_cut_db:
                        self._unmute_streak += 1
                        if self._unmute_streak >= self._unmute_cut_frames:
                            log.info("microphone unmuted during playback (%.1f dBFS, %d frames) "
                                     "-> stopping TTS", level, self._unmute_streak)
                            self.tts.stop()
                            self._speaking.clear()
                            self._unmute_streak = 0
                            self.hooks.state("interrupted")
                    else:
                        self._unmute_streak = 0
                self.guard.reset()
                continue

            level = dbfs(frame)
            if self._guard_step(level):
                speaking_state = False
                continue

            event = self.segmenter.feed(frame, level)

            if self.segmenter.state == "speech" and not speaking_state:
                speaking_state = True
                self.hooks.state("speech", level_db=round(level, 1))
            elif self.segmenter.state == "idle":
                speaking_state = False

            if event is not None:
                speaking_state = False
                self.hooks.state("processing", speech_ms=event["speech_ms"])
                self._queue.put(event)

    def stop(self) -> None:
        self._stop.set()
        if self._source:
            self._source.stop()


def setup_logging(cfg) -> None:
    from pathlib import Path

    log_cfg = cfg["log"]
    path = Path(log_cfg["file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler(),
                                       logging.FileHandler(path, encoding="utf-8")]
    logging.basicConfig(
        level=getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
    )
