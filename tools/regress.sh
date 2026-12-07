#!/usr/bin/env bash
# Screenshot regression check for refactors that must not change what the engine draws.
#
#   tools/regress.sh baseline <dir>   capture the reference screenshots and fill counts into <dir>
#   tools/regress.sh check <dir>      capture again and compare against <dir>
#
# Each scenario runs the release build briefly on a fixed seed through the ENGINE_* test hooks, saves a screenshot
# and quits. Worlds are created as regress_<name> next to the binary (the engine chdirs there) and deleted after.
set -euo pipefail

readonly MODE=${1:?usage: regress.sh baseline|check <dir>}
readonly DIR=${2:?usage: regress.sh baseline|check <dir>}
readonly ROOT=$(cd "$(dirname "$0")/.." && pwd)
readonly BIN_DIR=$ROOT/build/linux/x86_64/release
readonly SEED=12345
readonly SHOT_SECONDS=1
# A pixel counts as changed above this channel difference; up to this share of changed pixels is TAA / HUD noise.
readonly PIXEL_THRESHOLD=24
readonly MAX_CHANGED_SHARE=0.0005

# name|extra environment (space-separated KEY=VALUE)
readonly SCENARIOS=(
  "terrain|ENGINE_LOOK=-90,-30"
  "smooth|ENGINE_LOOK=-90,-30 ENGINE_SMOOTH=1"
  "pit|ENGINE_LOOK=-90,-50 ENGINE_FILL_BOX=-8,-200,-30,8,1000,-10,air"
  "inventory|ENGINE_LOOK=-90,-30 ENGINE_GAMEMODE=creative ENGINE_SCREEN=1"
)

run_scenario() {
  local name=$1 extra=$2 out_dir=$3
  rm -rf "$BIN_DIR/saves/regress_$name"
  # shellcheck disable=SC2086 # extra is a list of KEY=VALUE words
  env ENGINE_SEED=$SEED ENGINE_WORLD="regress_$name" ENGINE_SPAWN=0,0,30 \
    ENGINE_SCREENSHOT="$out_dir/$name.png,$SHOT_SECONDS" $extra \
    timeout 60 "$BIN_DIR/engine" 2>&1 | grep -o 'Filled [0-9]* cells' > "$out_dir/$name.fill" || true
  rm -rf "$BIN_DIR/saves/regress_$name"
}

compare_images() {
  python3 -I - "$1" "$2" "$PIXEL_THRESHOLD" "$MAX_CHANGED_SHARE" <<'EOF'
import sys
from PIL import Image, ImageChops
expected, actual, threshold, max_share = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
a = Image.open(expected).convert("RGB")
b = Image.open(actual).convert("RGB")
if a.size != b.size:
    sys.exit(f"size {a.size} != {b.size}")
difference = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > threshold else 0)
changed = difference.histogram()[255]
share = changed / (a.size[0] * a.size[1])
print(f"{changed} px changed ({share:.4%})")
sys.exit(0 if share <= max_share else 1)
EOF
}

(cd "$ROOT" && xmake >/dev/null)
mkdir -p "$DIR"
case $MODE in
  baseline)
    for scenario in "${SCENARIOS[@]}"; do
      run_scenario "${scenario%%|*}" "${scenario#*|}" "$DIR"
      echo "captured ${scenario%%|*}"
    done
    ;;
  check)
    actual_dir=$(mktemp -d "$DIR/check.XXXXXX")
    failures=0
    for scenario in "${SCENARIOS[@]}"; do
      name=${scenario%%|*}
      run_scenario "$name" "${scenario#*|}" "$actual_dir"
      if ! cmp -s "$DIR/$name.fill" "$actual_dir/$name.fill"; then
        echo "FAIL $name: fill '$(cat "$DIR/$name.fill")' -> '$(cat "$actual_dir/$name.fill")'"
        failures=$((failures + 1))
      elif ! result=$(compare_images "$DIR/$name.png" "$actual_dir/$name.png"); then
        echo "FAIL $name: $result (see $actual_dir/$name.png)"
        failures=$((failures + 1))
      else
        echo "ok   $name: $result"
      fi
    done
    exit $((failures > 0))
    ;;
  *)
    echo "unknown mode $MODE" >&2
    exit 2
    ;;
esac
