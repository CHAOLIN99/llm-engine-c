#!/bin/sh
# The one check command: run before saying "done". CI runs the same thing.
set -e
sh scripts/check-agent-docs.sh

if grep -niwE 'robust|seamless|seamlessly|comprehensive|leverage|leverages|cutting-edge' README.md PLAN.md AGENTS.md; then
  echo "Filler words above: say what it does instead."; exit 1
fi

if [ -f Makefile ]; then
  make verify
elif [ -d src ]; then
  echo "src/ exists without a Makefile: the code checks from PLAN.md M0 are missing."; exit 1
else
  echo "No code yet: only docs were checked."
fi
