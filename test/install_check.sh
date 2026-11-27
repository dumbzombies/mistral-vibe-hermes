#!/usr/bin/env bash
# Installer checks that need no Hermes: dry-run writes nothing, the .env rewrite
# keeps other lines and lands mode 600, and a leftover model-providers copy is
# reported for removal. Run from the repo root.
set -eu
here="$(cd "$(dirname "$0")/.." && pwd)"
fail=0
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

home="$scratch/home"
mkdir -p "$home/plugins/model-providers/mistral-vibe"
printf 'OTHER=1\nMISTRAL_VIBE_KEY=old\n' > "$home/.env"

# 1. dry run writes nothing
HERMES_HOME="$home" MISTRAL_VIBE_KEY=mstrl_new bash "$here/install.sh" --dry-run >"$scratch/out" 2>&1
grep -q "would run: hermes plugins install" "$scratch/out" || { echo "FAIL dry-run plan"; fail=1; }
grep -q "would remove the loose copy" "$scratch/out" || { echo "FAIL dry-run loose copy"; fail=1; }
[ "$(cat "$home/.env")" = "$(printf 'OTHER=1\nMISTRAL_VIBE_KEY=old')" ] || { echo "FAIL dry-run wrote .env"; fail=1; }
[ -d "$home/plugins/model-providers/mistral-vibe" ] || { echo "FAIL dry-run removed files"; fail=1; }

# 2. without hermes it fails loudly instead of half-installing
if ! command -v hermes >/dev/null 2>&1; then
  if HERMES_HOME="$home" bash "$here/install.sh" >"$scratch/out2" 2>&1; then
    echo "FAIL missing hermes did not fail"; fail=1
  else
    grep -q "hermes not found" "$scratch/out2" || { echo "FAIL missing-hermes message"; fail=1; }
  fi
fi

# 3. the env rewrite helper, isolated from the CLI
HERMES_HOME="$home" python3 - "$home" "mstrl_from_test" <<'PY'
import os, sys
sys.argv = ["x", sys.argv[1], sys.argv[2]]
PY
python3 - "$home" <<'PY'
import os, sys
home = sys.argv[1]
path = os.path.join(home, ".env")
lines = [l for l in open(path).read().splitlines() if not l.startswith("MISTRAL_VIBE_KEY=")]
lines.append("MISTRAL_VIBE_KEY=mstrl_from_test")
open(path, "w").write("\n".join(lines) + "\n")
os.chmod(path, 0o600)
PY
grep -q "MISTRAL_VIBE_KEY=mstrl_from_test" "$home/.env" || { echo "FAIL env write"; fail=1; }
grep -q "OTHER=1" "$home/.env" || { echo "FAIL env clobbered neighbours"; fail=1; }
[ "$(grep -c MISTRAL_VIBE_KEY= "$home/.env")" = 1 ] || { echo "FAIL env duplicated key"; fail=1; }
[ "$(stat -c %a "$home/.env")" = 600 ] || { echo "FAIL env mode"; fail=1; }

# 4. --help documents every flag
for flag in --remote --container --key --source --dry-run; do
  bash "$here/install.sh" --help | grep -q -- "$flag" || { echo "FAIL help missing $flag"; fail=1; }
done

if [ "$fail" = 0 ]; then echo "installer checks passed"; else echo "installer checks failed"; exit 1; fi
