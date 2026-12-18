"""CLI: run the voice loop or test its individual stages."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

from . import __version__
from .config import ROOT, Config
from .engine import Hooks, VoiceEngine, setup_logging

log = __import__("logging").getLogger("hermes_voice.cli")


def _read_wav(path: str, rate: int = 16000):
    import numpy as np
    import soundfile as sf

    samples, sr = sf.read(path, dtype="float32")
    if samples.ndim == 2:
        samples = samples[:, 0]
    if sr != rate:
        import scipy.signal

        samples = scipy.signal.resample(samples, int(len(samples) * rate / sr))
    return np.asarray(samples, dtype="float32")


def cmd_devices(_args, _cfg) -> int:
    from .audio import list_devices

    print(list_devices())
    return 0


def cmd_calibrate(args, cfg) -> int:
    from .audio import SourceSpec, probe

    spec = SourceSpec.parse(args.source or cfg["audio"]["source"])
    stats = probe(spec, seconds=args.seconds, rate=int(cfg["audio"]["sample_rate"]))
    print(json.dumps({"source": str(spec), **stats}, ensure_ascii=False, indent=2))
    return 0 if stats.get("ok") else 1


def cmd_test_asr(args, cfg) -> int:
    from .asr import AsrPipeline

    audio = _read_wav(args.wav)
    print(f"audio: {len(audio)/16000:.2f}s")
    t0 = time.time()
    pipe = AsrPipeline(cfg["asr"])
    print(f"models loaded in {time.time()-t0:.2f}s")
    t0 = time.time()
    text = pipe.finish(audio)
    print(f"final ({time.time()-t0:.2f}s): {text}")
    return 0 if text else 2


def cmd_test_agent(args, cfg) -> int:
    from .agent import HermesAgent

    agent = HermesAgent(cfg["hermes"])
    print(f"profile: {agent.profile}  session: {agent.session_name(args.slot)}")
    t0 = time.time()
    answer = agent.ask(args.text, slot=args.slot)
    print(f"answer ({time.time()-t0:.1f}s):\n{answer}")
    return 0 if answer else 2


def cmd_test_tts(args, cfg) -> int:
    from .tts import ChatterboxTts, clean_for_speech

    tts = ChatterboxTts(cfg["tts"])
    print("spoken text:", clean_for_speech(args.text))
    played = tts.speak(args.text)
    print("played:", played)
    return 0 if played else 2


def cmd_who(args, cfg) -> int:
    from .gallery import identify, load
    from .speaker import SpeakerEmbedder

    scfg = cfg["speaker"]
    embedder = SpeakerEmbedder(scfg["model"], num_threads=int(scfg.get("num_threads", 1)))
    audio = _read_wav(args.wav, int(cfg["audio"]["sample_rate"]))
    vec = embedder.embed(audio, int(cfg["audio"]["sample_rate"]))
    data = load(cfg["gallery"]["path"])
    hit = identify(data, vec, float(cfg["gallery"].get("threshold", 0.55)))
    if not hit:
        print("[empty] the gallery has no speakers yet")
        return 2
    print(json.dumps(hit, ensure_ascii=False))
    return 0 if hit.get("matched") else 3


def cmd_gallery_add(args, cfg) -> int:
    from .gallery import add_sample
    from .speaker import SpeakerEmbedder

    scfg = cfg["speaker"]
    embedder = SpeakerEmbedder(scfg["model"], num_threads=int(scfg.get("num_threads", 1)))
    audio = _read_wav(args.wav, int(cfg["audio"]["sample_rate"]))
    vec = embedder.embed(audio, int(cfg["audio"]["sample_rate"]))
    entry = add_sample(cfg["gallery"]["path"], args.name, vec, model=scfg.get("model") or "",
                       audio="(supplied file, not copied)", duration_s=len(audio) / 16000.0)
    print(f"added {args.name}: {len(entry['samples'])} sample(s) -> {cfg['gallery']['path']}")
    return 0


def cmd_gallery_list(_args, cfg) -> int:
    from .gallery import load, summary

    rows = summary(load(cfg["gallery"]["path"]))
    for r in rows:
        print(f"{r['name']:<20} samples {r['samples']:<3} {r['seconds']:>5.1f}s "
              f"consistency {r['consistency']}")
    if not rows:
        print("[empty] the gallery has no speakers yet")
    return 0


def cmd_gallery_remove(args, cfg) -> int:
    from .gallery import remove

    ok = remove(cfg["gallery"]["path"], args.name)
    print(("removed " if ok else "not found: ") + args.name)
    return 0 if ok else 2


def cmd_run(args, cfg) -> int:
    setup_logging(cfg)
    hooks = Hooks(
        on_state=lambda name, info: print(f"[state] {name} {info if info else ''}".rstrip(), flush=True),
        on_partial=lambda text: print(f"[asr] {text}", flush=True),
        on_utterance=lambda text, info: print(f"\n[you] {text}", flush=True),
        on_answer=lambda text: print(f"\n[hermes] {text}\n", flush=True),
        on_error=lambda message: print(f"[error] {message}", file=sys.stderr, flush=True),
    )
    try:
        engine = VoiceEngine(cfg, hooks=hooks, once=args.once, wav=args.wav,
                             realtime=True, play=not args.no_play)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] {exc}", file=sys.stderr, flush=True)
        return 1

    def _shutdown(*_sig):
        print("\nstopping...", flush=True)
        engine.stop()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    engine.run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hermes-voice",
                                 description="mic -> mute -> ASR -> speaker name -> Hermes profile -> TTS")
    ap.add_argument("--config", default=None)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("run", help="run the voice loop (microphone, or --wav for a file)")
    p.add_argument("--once", action="store_true")
    p.add_argument("--wav", default=None)
    p.add_argument("--no-play", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("bridge", help="JSON-lines bridge for the Hermes gateway platform plugin")
    p.set_defaults(func=__import__("hermes_voice.bridge", fromlist=["cmd_bridge"]).cmd_bridge)

    p = sub.add_parser("devices", help="list audio sources and cards")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("calibrate", help="probe a source: levels, zeros, floor")
    p.add_argument("--source", default=None)
    p.add_argument("--seconds", type=float, default=2.0)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("test-asr", help="transcribe a wav")
    p.add_argument("wav")
    p.set_defaults(func=cmd_test_asr)

    p = sub.add_parser("test-agent", help="send text to the Hermes profile and print the reply")
    p.add_argument("text")
    p.add_argument("--slot", type=int, default=0)
    p.set_defaults(func=cmd_test_agent)

    p = sub.add_parser("test-tts", help="speak text through Chatterbox")
    p.add_argument("text")
    p.set_defaults(func=cmd_test_tts)

    p = sub.add_parser("who", help="identify the speaker of a wav against the gallery")
    p.add_argument("wav")
    p.set_defaults(func=cmd_who)

    p = sub.add_parser("gallery-add", help="add a wav sample to the gallery under a name")
    p.add_argument("name")
    p.add_argument("wav")
    p.set_defaults(func=cmd_gallery_add)

    p = sub.add_parser("gallery-list", help="list gallery speakers")
    p.set_defaults(func=cmd_gallery_list)

    p = sub.add_parser("gallery-remove", help="remove a speaker from the gallery")
    p.add_argument("name")
    p.set_defaults(func=cmd_gallery_remove)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    cfg = Config.load(args.config)
    return int(args.func(args, cfg) or 0)


if __name__ == "__main__":
    sys.exit(main())
