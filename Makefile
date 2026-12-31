CFLAGS = -std=c17 -O2 -g -DACCELERATE_NEW_LAPACK -Wall -Wextra -Wconversion -Wcast-qual -Wmissing-prototypes -Werror
LDLIBS = -framework Accelerate
SANITIZE = -fsanitize=address,undefined -fno-sanitize-recover=all
PARTS = $(filter-out src/main.c,$(wildcard src/*.c))
TESTS = $(patsubst tests/%.c,build/%,$(wildcard tests/test_*.c))

build/llm: $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(wildcard src/*.c) $(LDLIBS) -o $@

build/bench build/draft build/loss build/convert: build/%: tools/%.c $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) -Isrc $< $(PARTS) $(LDLIBS) -o $@

.PHONY: verify test test-15m unused duplicates complexity clean

verify: test unused duplicates complexity

test: $(TESTS) build/test_team-threads build/llm-sanitized build/loss-sanitized build/convert-sanitized
	for t in $(TESTS); do ./$$t || exit 1; done
	./build/test_team-threads
	sh tests/test_llm.sh ./build/llm-sanitized
	sh tests/test_loss.sh ./build/loss-sanitized
	python3 tools/bench.py --runs 2 --pause 0 --out build/bench.json tests/fixtures/stories260K.bin
	python3 tests/test_compare.py
	python3 tools/report.py results/2026-12-29-1834-abdc4cb-compare-cold.json results/2026-12-29-1934-abdc4cb-compare-hot.json build/chart.svg
	cmp build/chart.svg docs/final-comparison.svg
	cp tests/fixtures/stories260K.bin build/small.bin
	rm -f build/small.q8 build/small.q4
	./build/convert-sanitized build/small.bin build/small.q8
	./build/convert-sanitized build/small.bin build/small.q4 4
	python3 tools/compare.py --quick --out build/compare-cold.json build/small
	python3 tools/compare.py --quick --hot --out build/compare-hot.json build/small
	python3 tools/compare.py --quick --draft build/small --tokenizer tests/fixtures/tok512.bin --out build/draft.json build/small

# Needs scripts/get-models.sh and the logits from tools/reference.py, so CI does not run it.
test-15m: build/test_forward build/convert-sanitized
	./build/test_forward models/stories15M.bin models/stories15M.logits

build/test_%: tests/test_%.c tests/expect.h $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) -Isrc $< $(PARTS) $(LDLIBS) -o $@

# Looks for two threads touching the same memory, which the other sanitizers cannot see.
build/test_team-threads: tests/test_team.c tests/expect.h $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) -fsanitize=thread -Isrc $< $(PARTS) $(LDLIBS) -o $@

build/loss-sanitized build/convert-sanitized: build/%-sanitized: tools/%.c $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) -Isrc $< $(PARTS) $(LDLIBS) -o $@

build/llm-sanitized: $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) $(wildcard src/*.c) $(LDLIBS) -o $@

unused:
	cppcheck --quiet --std=c17 --enable=warning,performance,portability,unusedFunction --error-exitcode=1 -Isrc src tests tools

duplicates:
	npx --yes jscpd@5.4.4 src tests tools --formats-exts 'c:c,h' --min-lines 8 --threshold 0

complexity:
	uvx lizard@1.26.2 -w -C 15 -L 80 -ENS -T max_nested_structures=4 src tests tools

clean:
	rm -rf build
