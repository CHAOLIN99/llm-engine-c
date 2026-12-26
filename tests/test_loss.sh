#!/bin/sh
# Runs the quality-loss command. Usage: sh tests/test_loss.sh path/to/loss
LOSS=$1
MODEL=tests/fixtures/stories260K.bin
TOKENIZER=tests/fixtures/tok512.bin
TEXT=tests/fixtures/loss.txt
fail() { echo "test_loss: $1"; exit 1; }

# The text has a blank story, which does not count, and one longer than the model's context.
# PyTorch gives 0.954385 for 565 tokens; see tests/fixtures/README.md.
result=$("$LOSS" $MODEL $TOKENIZER $TEXT 4) || fail "exit status $?"
echo "$result" | python3 -c '
import json, sys
result = json.load(sys.stdin)
assert (result["stories"], result["tokens"]) == (4, 565), result
assert abs(result["loss_per_token"] - 0.954385) < 1e-4, result' || fail "differs from PyTorch"

rejects() { # expected message, arguments...
  want=$1; shift
  if out=$("$LOSS" "$@" 2>&1); then fail "accepted: $*"; fi
  case $out in *"$want"*) ;; *) fail "expected '$want', got: $out" ;; esac
}
rejects "fewer stories" $MODEL $TOKENIZER $TEXT 5
rejects "usage" $MODEL $TOKENIZER $TEXT 0
rejects "not a model file" $TOKENIZER $TOKENIZER $TEXT 1
rejects "not a tokenizer" $MODEL $MODEL $TEXT 1

# A weight that is not a number must not end up in a table.
cp $MODEL build/nan.bin
printf '\000\000\300\177' | dd of=build/nan.bin bs=1 seek=28 conv=notrunc 2>/dev/null
rejects "not a number" build/nan.bin $TOKENIZER $TEXT 1
echo "loss ok"
