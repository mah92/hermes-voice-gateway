#!/bin/sh
# Install the Speakerphone platform plugin into a Hermes profile.
# usage: ./install.sh [profile]   (default: default)
set -eu
PROFILE="${1:-${HERMES_PROFILE:-default}}"
DEST="$HOME/.hermes/profiles/$PROFILE/plugins/platforms/voice"
mkdir -p "$DEST"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "$SCRIPT_DIR/plugin.yaml" "$SCRIPT_DIR/adapter.py" "$DEST/"
printf 'from .adapter import register\n' > "$DEST/__init__.py"
echo "installed -> $DEST"
echo "add 'platforms/voice' to plugins.enabled and 'voice: {enabled: true}' under platforms: in the profile config.yaml, then restart the gateway"
