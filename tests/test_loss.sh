#!/bin/sh
# Runs the quality-loss command. Usage: sh tests/test_loss.sh path/to/loss
LOSS=$1
MODEL=tests/fixtures/stories260K.bin
TOKENIZER=tests/fixtures/tok512.bin
TEXT=tests/fixtures/loss.txt
fail() { echo "test_loss: $1"; exit 1; }

# The text has a blank story, which does not count, and one longer than the model's context.
# The expected numbers are PyTorch's; see tests/fixtures/README.md.
matches() { # stories, tokens, loss, model
  result=$("$LOSS" "$4" $TOKENIZER $TEXT "$1" plain 1) || fail "exit status $?"
  echo "$result" | python3 -c '
import json, sys
result = json.load(sys.stdin)
stories, tokens, loss = map(float, sys.argv[1:4])
assert (result["stories"], result["tokens"]) == (stories, tokens), result
assert abs(result["loss_per_token"] - loss) < 1e-4, result' "$@" || fail "differs from PyTorch"
}
matches 1 26 0.560450 $MODEL
matches 4 565 0.954385 $MODEL

# 8-bit and 4-bit weights. Only a few tokens: later, a float difference too small to matter flips a rounding, which
# flips thousands more, and the loss moves by about 0.001.
SMALL=build/test_loss.q8
rm -f $SMALL
./build/convert-sanitized $MODEL $SMALL || fail "cannot convert"
TEXT=build/test_loss.txt
printf 'Once upon a' > $TEXT
matches 1 3 0.090198 $SMALL
rm -f build/test_loss.q4
./build/convert-sanitized $MODEL build/test_loss.q4 4 || fail "cannot convert to 4 bits"
matches 1 3 0.059439 build/test_loss.q4
TEXT=tests/fixtures/loss.txt
for model in $SMALL build/test_loss.q4; do
  plain=$("$LOSS" $model $TOKENIZER $TEXT 4 plain 1) || fail "exit status $? with plain"
  neon=$("$LOSS" $model $TOKENIZER $TEXT 4 neon 3) || fail "exit status $? with neon"
  [ "$neon" = "$plain" ] || fail "neon gave $neon, plain gave $plain on $model"
done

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
rejects "no such kernel" $SMALL $TOKENIZER $TEXT 1 accelerate 1
rejects "no such kernel" $MODEL $TOKENIZER $TEXT 1 neon 1
rejects "zero byte" $MODEL $TOKENIZER $MODEL 1 plain 1
rejects "not a model file" $TOKENIZER $TOKENIZER $TEXT 1 plain 1
rejects "not a tokenizer" $MODEL $MODEL $TEXT 1 plain 1

# A weight that is not a number must not end up in a table.
cp $MODEL build/nan.bin
printf '\000\000\300\177' | dd of=build/nan.bin bs=1 seek=28 conv=notrunc 2>/dev/null
rejects "not a number" build/nan.bin $TOKENIZER $TEXT 1 plain 1
echo "loss ok"
