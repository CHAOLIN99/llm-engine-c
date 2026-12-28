`stories260K.bin` and its tokenizer `tok512.bin` are from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas) at commit `0bd21da7698eaf29a0d7de3992de8a46ef624add`, published by Andrej Karpathy under the MIT licence.

`stories260K.logits` is the output of `uv run tools/reference.py models/stories260K.pt tests/fixtures/stories260K.logits`.

`stories260K.txt` is the sample story from that model's readme, also MIT.

`loss.txt` was written for this project. Its expected loss, 0.954385 per token over 565 tokens (0.560450 over 26 for the first story alone), was computed once with `forward` from `tools/reference.py` on `stories260K.pt`, with the text encoded by sentencepiece: for each story, the begin token, then at most 512 tokens.

`tests/test_loss.sh` expects 0.090198 for "Once upon a" with 8-bit weights and 0.059439 with 4-bit weights. Both were computed the same way, with every matrix row rounded or packed as `src/kernels.h` describes, by separate Python code, and every matrix input rounded to bytes.
