CFLAGS = -std=c17 -O2 -g -Wall -Wextra -Wconversion -Wcast-qual -Wmissing-prototypes -Werror
SANITIZE = -fsanitize=address,undefined -fno-sanitize-recover=all
PARTS = $(filter-out src/main.c,$(wildcard src/*.c))
TESTS = $(patsubst tests/%.c,build/%,$(wildcard tests/test_*.c))

build/llm: $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(wildcard src/*.c) -o $@

build/bench build/loss: build/%: tools/%.c $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) -Isrc $< $(PARTS) -o $@

.PHONY: verify test test-15m unused duplicates complexity clean

verify: test unused duplicates complexity

test: $(TESTS) build/llm-sanitized build/loss-sanitized
	for t in $(TESTS); do ./$$t || exit 1; done
	sh tests/test_llm.sh ./build/llm-sanitized
	sh tests/test_loss.sh ./build/loss-sanitized
	python3 tools/bench.py --runs 2 --pause 0 --out build/bench.json tests/fixtures/stories260K.bin

# Needs scripts/get-models.sh and the logits from tools/reference.py, so CI does not run it.
test-15m: build/test_forward
	./build/test_forward models/stories15M.bin models/stories15M.logits

build/test_%: tests/test_%.c tests/expect.h $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) -Isrc $< $(PARTS) -o $@

build/loss-sanitized: tools/loss.c $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) -Isrc $< $(PARTS) -o $@

build/llm-sanitized: $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) $(wildcard src/*.c) -o $@

unused:
	cppcheck --quiet --std=c17 --enable=warning,performance,portability,unusedFunction --error-exitcode=1 -Isrc src tests tools

duplicates:
	npx --yes jscpd@5.4.4 src tests tools --formats-exts 'c:c,h' --min-lines 8 --threshold 0

complexity:
	uvx lizard@1.26.2 -w -C 15 -L 80 -ENS -T max_nested_structures=4 src tests tools

clean:
	rm -rf build
