#!/usr/bin/env bash
# Launcher: run ImageForge from any directory (relative paths given on the
# command line still refer to the caller's current directory).
DIR="$(dirname "$(readlink -f "$0")")"
PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}" exec python3 -m imageforge "$@"
