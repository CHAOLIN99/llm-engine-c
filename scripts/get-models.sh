#!/bin/sh
# Downloads the models, tokenizers and validation stories into models/ (about 580 MB) and checks
# their SHA-256. Every source is pinned to a commit. A file that is already there is only checked.
set -e
MODELS=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add
LLAMA2C=https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb
STORIES=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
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
get stories260K.pt eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1 $MODELS/stories260K/stories260K.pt
get tok512.bin 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312 $MODELS/stories260K/tok512.bin
get stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a $MODELS/stories15M.bin
get stories15M.pt 3da00c0fef684f3f83b457736837c46ab55e92a26662b61d6104de2d271c708d $MODELS/stories15M.pt
get stories110M.bin 515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24 $MODELS/stories110M.bin
get tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 $LLAMA2C/tokenizer.bin
get TinyStories-valid.txt 94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4 $STORIES/TinyStories-valid.txt
