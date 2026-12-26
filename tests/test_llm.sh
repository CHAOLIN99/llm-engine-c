#!/bin/sh
# Runs the program itself. Usage: sh tests/test_llm.sh path/to/llm
set -e
LLM=$1
MODEL=tests/fixtures/stories260K.bin
TOKENIZER=tests/fixtures/tok512.bin
fail() { echo "test_llm: $1"; exit 1; }

# The story published with the model.
"$LLM" -t 0 -n 256 $MODEL $TOKENIZER | cmp - tests/fixtures/stories260K.txt || fail "the greedy story differs"

one=$("$LLM" -s 7 -i "Tim had a dog" $MODEL $TOKENIZER)
two=$("$LLM" -s 7 -i "Tim had a dog" $MODEL $TOKENIZER)
other=$("$LLM" -s 8 -i "Tim had a dog" $MODEL $TOKENIZER)
[ "$one" = "$two" ] || fail "the same seed gave two stories"
[ "$one" != "$other" ] || fail "two seeds gave the same story"

# Ends in a letter the model would never pick itself.
case $("$LLM" -t 0 -i "Tim had a dogq" $MODEL $TOKENIZER) in
"Tim had a dogq"?*) ;;
*) fail "the story does not start with the prompt" ;;
esac

# Without stopping at the end of the story it would fill all 512 positions, over 900 characters.
length=$("$LLM" -t 0 -i "They all lived happily ever after." $MODEL $TOKENIZER | wc -c)
[ "$length" -lt 600 ] || fail "the story did not stop at its end"

rejects() { # expected message, arguments...
  want=$1; shift
  if out=$("$LLM" "$@" 2>&1); then fail "accepted: $*"; fi
  case $out in *"$want"*) ;; *) fail "expected '$want', got: $out" ;; esac
}
rejects "usage" $MODEL
rejects "allowed range" -t warm $MODEL $TOKENIZER
rejects "allowed range" -p 1.5 $MODEL $TOKENIZER
"$LLM" -n 5 -i "Tim had a dog" $MODEL $TOKENIZER | grep -qx "Tim had a dog" || fail "a prompt of exactly -n tokens"
rejects "longer than" -n 4 -i "Tim had a dog" $MODEL $TOKENIZER
rejects "not a model file" $TOKENIZER $TOKENIZER
rejects "not a tokenizer" $MODEL $MODEL
echo "llm ok"
