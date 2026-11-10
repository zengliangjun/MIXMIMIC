#!/usr/bin/env bash
# Verify that the active Python env matches MIXMIMIC's golden dependency lock.
# Usage:
#   bash scripts/verify_env.sh            # uses `python` on PATH (activate env first)
#   MIXMIMIC_PYTHON=/path/to/python bash scripts/verify_env.sh
# Exit 0 = lock matches; exit 1 = mismatch/missing; exit 2 = setup error.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK="${SCRIPT_DIR}/../requirements-lock.txt"
PY="${MIXMIMIC_PYTHON:-python}"

if [[ ! -f "$LOCK" ]]; then
  echo "ERROR: lock file not found: $LOCK" >&2
  exit 2
fi
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: python interpreter not found: $PY" >&2
  echo "  Activate the env first: source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313" >&2
  exit 2
fi

echo "lock : $LOCK"
echo "python: $($PY -c 'import sys; print(sys.executable)')"
echo "---"

"$PY" - "$LOCK" <<'PY'
import importlib.metadata as im
import re
import sys

lock_path = sys.argv[1]
want = {}
with open(lock_path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^;\s]+)", line)
        if m:
            name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
            want[name] = m.group(2)

def canon(n):
    return re.sub(r"[-_.]+", "-", n).lower()

installed = {}
for d in im.distributions():
    installed[canon(d.metadata["Name"])] = d.version

missing, mismatch = [], []
for name, ver in sorted(want.items()):
    got = installed.get(name)
    if got is None:
        missing.append((name, ver))
    elif got != ver:
        mismatch.append((name, ver, got))

extras = sorted(set(installed) - set(want))

def red(s):  return f"\033[31m{s}\033[0m"
def grn(s):  return f"\033[32m{s}\033[0m"
def yel(s):  return f"\033[33m{s}\033[0m"

if missing:
    print(red("MISSING (in lock, not installed):"))
    for n, v in missing:
        print(f"  {n:30s} want {v}")
if mismatch:
    print(red("MISMATCH:"))
    for n, w, g in mismatch:
        print(f"  {n:30s} want {w:18s} got {g}")

if not missing and not mismatch:
    print(grn(f"OK: all {len(want)} locked packages match ({len(extras)} extra installed, ignored)."))
    sys.exit(0)
else:
    print()
    print(yel(f"Lock expects {len(want)} packages; {len(missing)} missing, {len(mismatch)} mismatch."))
    print("Fix: pip install -r requirements-lock.txt   (inside env `mjlab_py313`)")
    sys.exit(1)
PY
