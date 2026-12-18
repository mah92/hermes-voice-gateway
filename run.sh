#!/usr/bin/env bash
# hermes-voice — speakerphone <-> Hermes text profile voice gateway
#
# The Bluetooth speakerphone card must be on headset-head-unit (HFP) for the
# microphone to exist at all; A2DP is playback-only. Switching the profile is
# idempotent and harmless when the device is not connected.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${HERMES_VOICE_PREFIX:-$DIR}"

pick_python() {
  local cand
  for cand in "${HERMES_VOICE_PYTHON:-}" "$PREFIX/.venv/bin/python" "$HOME/miniconda3/envs/hermes/bin/python" "$(command -v python3 || true)"; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    if "$cand" -c "import numpy" >/dev/null 2>&1; then echo "$cand"; return 0; fi
  done
  return 1
}
PY="$(pick_python)" || {
  echo "[fatal] no interpreter with numpy found; set HERMES_VOICE_PYTHON" >&2
  exit 1
}
export PYTHONPATH="$DIR:${PYTHONPATH:-}"

if command -v pactl >/dev/null 2>&1; then
  card="$("$PY" - "$DIR/config.json" <<'PYEOF' 2>/dev/null || true
import json, re, sys
try:
    cfg = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
src = str((cfg.get("audio") or {}).get("source") or "")
m = re.search(r"bluez_(?:source|input)\.([0-9A-F_]+)", src)
print("bluez_card." + m.group(1) if m else "")
PYEOF
)"
  if [[ -n "${card:-}" ]]; then
    pactl set-card-profile "$card" headset-head-unit >/dev/null 2>&1 || true
  fi
fi

exec "$PY" -m hermes_voice "$@"
