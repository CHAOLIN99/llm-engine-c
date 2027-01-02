#!/bin/sh
# Runs the program itself. Usage: sh tests/test_llm.sh path/to/llm
LLM=$1
MODEL=tests/fixtures/stories260K.bin
TOKENIZER=tests/fixtures/tok512.bin
fail() { echo "test_llm: $1"; exit 1; }

# Sets $story. Not a pipe, which would hide a crash.
tell() { story=$("$LLM" "$@" $MODEL $TOKENIZER) || fail "exit status $? from: $*"; }

# The story published with the model.
for kernel in plain accelerate; do
  tell -t 0 -n 256 -k $kernel
  [ "$story" = "$(cat tests/fixtures/stories260K.txt)" ] || fail "the greedy story differs with $kernel"
done

# With a draft model, here the model itself, the story stays the same.
tell -t 0 -n 256 -d $MODEL -g 3
[ "$story" = "$(cat tests/fixtures/stories260K.txt)" ] || fail "a draft model changes the story"

# Its first paragraph as the prompt, longer than the model reads at once, must lead to the same story.
tell -t 0 -n 256 -i "$(head -c 175 tests/fixtures/stories260K.txt)"
[ "$story" = "$(cat tests/fixtures/stories260K.txt)" ] || fail "a long prompt changes the story"

tell -s 7; seven=$story
tell -s 7; [ "$story" = "$seven" ] || fail "the same seed gave two stories"
tell -s 8; [ "$story" != "$seven" ] || fail "-s changes nothing"
tell -s 7 -t 0.5; [ "$story" != "$seven" ] || fail "-t changes nothing"
tell -s 7 -p 0.5; [ "$story" != "$seven" ] || fail "-p changes nothing"

# Letters the model would never pick itself, one token each plus the added space: the longest encoding.
tell -t 0 -i "qqqq"
case $story in "qqqq"?*) ;; *) fail "the story does not start with the prompt" ;; esac

# Without stopping at the end of the story it would fill all 512 positions, over 900 characters.
tell -t 0 -i "They all lived happily ever after."
[ ${#story} -lt 600 ] || fail "the story did not stop at its end"
ended=$story
for guesses in 1 2 4 8; do # the end must also be seen in the middle of the guesses
  tell -t 0 -i "They all lived happily ever after." -d $MODEL -g $guesses
  [ "$story" = "$ended" ] || fail "the story ends differently with $guesses guesses"
done

tell -t 0 -i "A cat"    # goes on until all 512 positions are full
tell -p 1 -n 3         # every token is a candidate
tell -n 5 -i "Tim had a dog"
[ "$story" = "Tim had a dog" ] || fail "a prompt of exactly -n tokens"

# A smaller model picks a kernel that can read it, and tells a story.
SMALL=build/test_llm.small
for bits in 4 8; do
  rm -f $SMALL
  ./build/convert-sanitized $MODEL $SMALL $bits || fail "cannot convert"
  story=$("$LLM" -t 0 -n 5 $SMALL $TOKENIZER) || fail "exit status $? with $bits bits"
  [ "$story" = "$(head -c ${#story} tests/fixtures/stories260K.txt)" ] || fail "the $bits-bit story starts differently"
done

rejects() { # expected message, arguments...
  want=$1; shift
  if out=$("$LLM" "$@" 2>&1); then fail "accepted: $*"; fi
  case $out in *"$want"*) ;; *) fail "expected '$want', got: $out" ;; esac
}
rejects "longer than" -n 4 -i "Tim had a dog" $MODEL $TOKENIZER
rejects "usage" $MODEL
rejects "allowed range" -t warm $MODEL $TOKENIZER
rejects "allowed range" -p 1.5 $MODEL $TOKENIZER
rejects "allowed range" -n 1.9 $MODEL $TOKENIZER
rejects "allowed range" -s 9007199254740993 $MODEL $TOKENIZER
rejects "not a kernel" -k fast $MODEL $TOKENIZER
rejects "not a kernel" -k accelerate $SMALL $TOKENIZER
rejects "from 1 to 64" -j 0 $MODEL $TOKENIZER
rejects "not a model file" $TOKENIZER $TOKENIZER
rejects "only works with -t 0" -d $MODEL $MODEL $TOKENIZER
rejects "same vocabulary" -t 0 -d $SMALL $MODEL $TOKENIZER
rejects "allowed range" -t 0 -g 0 -d $MODEL $MODEL $TOKENIZER
rejects "allowed range" -t 0 -g 16 -d $MODEL $MODEL $TOKENIZER
rejects "not a model file" -t 0 -d $TOKENIZER $MODEL $TOKENIZER
rejects "not a tokenizer" $MODEL $MODEL
echo "llm ok"
