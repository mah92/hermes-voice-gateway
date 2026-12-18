#!/usr/bin/env python3
"""MCP stdio server: speaker gallery tools for the Hermes voice gateway.

Tools:
  speaker_enroll(name)  register the LAST unknown voice from the speakerphone
                        (saved by ~/AI/hermes-voice as gallery/pending.json)
                        under the name the agent passes, then clear the pending file.
  speaker_list()        list enrolled speakers.
  speaker_rename(old_name, new_name)
                        fix a wrongly registered name (samples are moved; if
                        new_name already exists the samples are merged).
  speaker_remove(name)  remove a speaker from the gallery.

Only embeddings are stored; no audio. Gallery and pending files are mode 0600.
Runs with ~/.hermes/mcp-venv/bin/python (FastMCP + stdlib).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

HOME = Path(os.environ.get("HERMES_VOICE_HOME") or os.path.expanduser("~/AI/hermes-voice"))
GALLERY = HOME / "gallery" / "speakers.json"
PENDING = HOME / "gallery" / "pending.json"

mcp = FastMCP("speaker-gallery")


# ---------------------------------------------------------------- storage helpers
def _load(path: Path, default: dict) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _centroid(vectors) -> list[float]:
    vecs = [list(v) for v in vectors if v]
    if not vecs:
        return []
    dim = len(vecs[0])
    acc = [0.0] * dim
    for v in vecs:
        if len(v) != dim:
            continue
        for i, x in enumerate(v):
            acc[i] += x
    norm = sum(x * x for x in acc) ** 0.5 or 1.0
    return [x / norm for x in acc]


def _clean_name(name: str) -> str:
    s = " ".join((name or "").split())
    return s.strip(" .,!?:;،؛؟!").strip()[:60]


@mcp.tool()
def speaker_enroll(name: str) -> str:
    """ثبت نام گویندهٔ ناشناس آخر: صدای ناشناخته‌ای که گیت‌وی صوتی ذخیره کرده را با این نام در گالری ثبت می‌کند."""
    name = _clean_name(name)
    if not name:
        return "خطا: نام خالی است."
    pending = _load(PENDING, {})
    emb = pending.get("embedding") if isinstance(pending, dict) else None
    if not emb:
        return ("خطا: صدای ناشناس ذخیره‌شده‌ای وجود ندارد (پیام باید کوتاه‌تر از حد تشخیص بوده). "
                "از کاربر بخواه یک جملهٔ کامل‌تر بگوید و دوباره تلاش کن.")
    data = _load(GALLERY, {"version": 1, "model": "", "dim": 0, "speakers": {}})
    data.setdefault("speakers", {})
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    entry = data["speakers"].setdefault(
        name, {"samples": [], "centroid": [], "created": stamp})
    entry["samples"].append({
        "embedding": [round(float(x), 6) for x in emb],
        "audio": "(microphone recording, deleted)",
        "duration_s": round(float(pending.get("speech_ms", 0)) / 1000.0, 3),
        "created": stamp,
        "transcript": str(pending.get("transcript") or ""),
    })
    entry["centroid"] = [round(x, 6) for x in _centroid(s["embedding"] for s in entry["samples"])]
    entry["updated"] = stamp
    data["model"] = data.get("model") or str(pending.get("model") or "")
    data["dim"] = len(emb)
    _save(GALLERY, data)
    try:
        PENDING.unlink()
    except OSError:
        pass
    return f"گویندهٔ «{name}» ثبت شد ({len(entry['samples'])} نمونه). از این به بعد صدایش با همین نام شناسایی می‌شود."


@mcp.tool()
def speaker_rename(old_name: str, new_name: str) -> str:
    """اصلاح نام یک گوینده در گالری: اگر گوینده‌ای قبلاً با نام اشتباه ثبت شده، نمونه‌های صدایش را از نام قدیم به نام درست منتقل می‌کند (یا با نمونه‌های آن نام ادغام می‌کند)."""
    old = _clean_name(old_name)
    new = _clean_name(new_name)
    if not old or not new:
        return "خطا: نام قدیم و نام جدید لازم است."
    data = _load(GALLERY, {"version": 1, "model": "", "dim": 0, "speakers": {}})
    speakers = data.get("speakers") or {}
    if old not in speakers:
        names = "، ".join(sorted(speakers)) or "گالری خالی است"
        return f"خطا: «{old}» در گالری نیست (موجود: {names})."
    if old == new:
        return f"نام «{old}» از قبل همین است."
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    src = speakers.pop(old)
    if new in speakers:
        dst = speakers[new]
        dst["samples"] = list(dst.get("samples") or []) + list(src.get("samples") or [])
        dst["centroid"] = [round(x, 6) for x in _centroid(s["embedding"] for s in dst["samples"])]
        dst["updated"] = stamp
        entry = dst
    else:
        src["updated"] = stamp
        speakers[new] = src
        entry = src
    data["speakers"] = speakers
    _save(GALLERY, data)
    return (f"نام «{old}» به «{new}» اصلاح شد؛ {len(entry.get('samples') or [])} نمونه "
            f"حالا با نام «{new}» شناسایی می‌شود.")


@mcp.tool()
def speaker_list() -> str:
    """فهرست گویندگان ثبت‌شده در گالری گوینده (نام، تعداد نمونه)."""
    data = _load(GALLERY, {"speakers": {}})
    speakers = data.get("speakers") or {}
    if not speakers:
        return "گالری خالی است."
    rows = []
    for name, entry in sorted(speakers.items()):
        rows.append(f"{name}: {len(entry.get('samples') or [])} نمونه")
    return "\n".join(rows)


@mcp.tool()
def speaker_remove(name: str) -> str:
    """حذف یک گوینده از گالری گوینده."""
    name = _clean_name(name)
    data = _load(GALLERY, {"speakers": {}})
    if name not in (data.get("speakers") or {}):
        return f"«{name}» در گالری نیست."
    del data["speakers"][name]
    _save(GALLERY, data)
    return f"«{name}» از گالری حذف شد."


if __name__ == "__main__":
    mcp.run()
