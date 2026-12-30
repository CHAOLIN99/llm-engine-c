#!/bin/sh
# Downloads llama2.c and llama.cpp into engines/, builds them, and converts our models for llama.cpp.
# tools/compare.py measures them next to our engine. Needs cmake (brew install cmake) and scripts/get-models.sh.
set -e
cd "$(dirname "$0")/.."
mkdir -p engines

get() { # name, url, commit
  [ -d "engines/$1" ] || git clone -q "$2" "engines/$1"
  git -C "engines/$1" checkout -q "$3"
}
get llama2.c https://github.com/karpathy/llama2.c 350e04fe35433e6d2941dce5a1f53308f87058eb
get llama.cpp https://github.com/ggml-org/llama.cpp 7b923e60af99239b876f33c192b736623ab573cf # v1.2.0

make -C engines/llama2.c run && mv engines/llama2.c/run engines/run-O3
make -C engines/llama2.c runfast && mv engines/llama2.c/run engines/run-Ofast
cmake -S engines/llama.cpp -B engines/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build engines/llama.cpp/build -j 8 -t llama-bench llama-convert-llama2c-to-ggml llama-quantize

for model in stories15M stories110M; do
  engines/llama.cpp/build/bin/llama-convert-llama2c-to-ggml --copy-vocab-from-model models/tokenizer.bin \
    --llama2c-model models/$model.bin --llama2c-output-model engines/$model.gguf
  for kind in Q8_0 Q4_0; do
    engines/llama.cpp/build/bin/llama-quantize engines/$model.gguf engines/$model.$kind.gguf $kind
  done
done
