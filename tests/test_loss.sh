#!/bin/sh
# Runs the quality-loss command. Usage: sh tests/test_loss.sh path/to/loss
LOSS=$1
MODEL=tests/fixtures/stories260K.bin
TOKENIZER=tests/fixtures/tok512.bin
TEXT=tests/fixtures/loss.txt
fail() { echo "test_loss: $1"; exit 1; }

# The text has a blank story, which does not count, and one longer than the model's context.
# The expected numbers are PyTorch's; see tests/fixtures/README.md.
matches() { # stories, tokens, loss
  result=$("$LOSS" $MODEL $TOKENIZER $TEXT "$1" plain 1) || fail "exit status $?"
  echo "$result" | python3 -c '
import json, sys
result = json.load(sys.stdin)
stories, tokens, loss = map(float, sys.argv[1:])
assert (result["stories"], result["tokens"]) == (stories, tokens), result
assert abs(result["loss_per_token"] - loss) < 1e-4, result' "$@" || fail "differs from PyTorch"
}
matches 1 26 0.560450
matches 4 565 0.954385

rejects() { # expected message, arguments...
  want=$1; shift
  if out=$("$LOSS" "$@" 2>&1); then fail "accepted: $*"; fi
  case $out in *"$want"*) ;; *) fail "expected '$want', got: $out" ;; esac
}
rejects "fewer stories" $MODEL $TOKENIZER $TEXT 5 plain 1
rejects "usage" $MODEL $TOKENIZER $TEXT 0 plain 1
rejects "usage" $MODEL $TOKENIZER $TEXT 2abc plain 1
rejects "no such kernel" $MODEL $TOKENIZER $TEXT 1 fast 1
rejects "1 to 64" $MODEL $TOKENIZER $TEXT 1 plain 0
rejects "zero byte" $MODEL $TOKENIZER $MODEL 1 plain 1
rejects "not a model file" $TOKENIZER $TOKENIZER $TEXT 1 plain 1
rejects "not a tokenizer" $MODEL $MODEL $TEXT 1 plain 1

# A weight that is not a number must not end up in a table.
cp $MODEL build/nan.bin
printf '\000\000\300\177' | dd of=build/nan.bin bs=1 seek=28 conv=notrunc 2>/dev/null
rejects "not a number" build/nan.bin $TOKENIZER $TEXT 1 plain 1
echo "loss ok"
