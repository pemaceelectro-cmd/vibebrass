#!/bin/sh
# Starts the window of VibeBrass, and installs it first if needed.
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "VibeBrass is not installed yet."
    ./install.sh
fi
exec .venv/bin/python -m vibebrass.gui "$@"
