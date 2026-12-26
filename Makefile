CFLAGS = -std=c17 -O2 -g -Wall -Wextra -Wconversion -Wcast-qual -Wmissing-prototypes -Werror
SANITIZE = -fsanitize=address,undefined -fno-sanitize-recover=all
TESTS = $(patsubst tests/%.c,build/%,$(wildcard tests/test_*.c))

.PHONY: verify test unused duplicates complexity clean

verify: test unused duplicates complexity

test: $(TESTS)
	for t in $(TESTS); do ./$$t || exit 1; done

build/test_%: tests/test_%.c tests/expect.h $(wildcard src/*) Makefile
	mkdir -p build
	$(CC) $(CFLAGS) $(SANITIZE) -Isrc $< $(wildcard src/*.c) -o $@

unused:
	cppcheck --quiet --std=c17 --enable=warning,performance,portability,unusedFunction --error-exitcode=1 -Isrc src tests

duplicates:
	npx --yes jscpd@5.4.4 src tests tools --formats-exts 'c:c,h' --min-lines 8 --threshold 0

complexity:
	uvx lizard@1.26.2 -w -C 15 -L 80 -ENS -T max_nested_structures=4 src tests tools

clean:
	rm -rf build
