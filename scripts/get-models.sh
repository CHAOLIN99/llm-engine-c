#!/bin/sh
# Downloads the models and tokenizers into models/ (about 500 MB) and checks their SHA-256.
# Both sources are pinned to a commit. A file that is already there is only checked.
set -e
MODELS=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add
LLAMA2C=https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb
cd "$(dirname "$0")/.."
mkdir -p models

check() { echo "$1  $2" | shasum -a 256 -c -; }

get() { # name, sha256, url
  if [ -f "models/$1" ]; then
    check "$2" "models/$1"
  else
    curl -fL --progress-bar -o "models/$1.part" "$3"
    check "$2" "models/$1.part"
    mv "models/$1.part" "models/$1"
  fi
}

get stories260K.bin b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696 $MODELS/stories260K/stories260K.bin
get tok512.bin 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312 $MODELS/stories260K/tok512.bin
get stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a $MODELS/stories15M.bin
get stories110M.bin 515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24 $MODELS/stories110M.bin
get tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 $LLAMA2C/tokenizer.bin
