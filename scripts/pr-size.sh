#!/bin/sh
# Fails when a branch changes more than $PR_MAX_LINES lines (default 400): past that, review stops working.
# The lockfile and test fixtures do not count. Usage: sh scripts/pr-size.sh [base-ref]
set -e
MAX=${PR_MAX_LINES:-400}
BASE=${1:-origin/main}
stat=$(git diff --numstat "$BASE...HEAD" -- . ':!*uv.lock' ':!tests/fixtures')
total=$(printf '%s\n' "$stat" | awk '{ n += $1 + $2 } END { print n + 0 }')
echo "$total changed lines (limit $MAX)"
[ "$total" -le "$MAX" ] || { echo "Split this PR, or explain the size in it and ask the owner for the large-pr label."; exit 1; }
