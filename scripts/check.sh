#!/bin/sh
# The one check command: run before saying "done". CI runs the same thing.
set -e
sh scripts/check-agent-docs.sh

if grep -niwE 'robust|seamless|seamlessly|comprehensive|leverage|leverages|cutting-edge' README.md PLAN.md AGENTS.md; then
  echo "Filler words above: say what it does instead."; exit 1
fi

# -k: report every failing check, not only the first.
make -k verify
