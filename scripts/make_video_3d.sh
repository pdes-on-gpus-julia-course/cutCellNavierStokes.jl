#!/usr/bin/env bash
# Usage: scripts/make_video_3d.sh <data_dir> <output.mp4>
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <data_dir> <output.mp4>" >&2
    exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data_dir="$(realpath "$1")"
output="$(realpath -m "$2")"

frames="$(mktemp -d)"
trap 'rm -rf "$frames"' EXIT

pvbatch "$script_dir/make_video_3d.py" -d "$data_dir" -o "$frames"
ffmpeg -y -framerate 10 -i "$frames/frame.%04d.png" \
       -pix_fmt yuv420p -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" "$output"
