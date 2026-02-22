# Gorilla Time Series Compression Library
# ========================================

CC      ?= gcc
CFLAGS  ?= -Wall -Wextra -Wpedantic -std=c11 -O2
AR      ?= ar

# AVX-512 flags for the library (auto-detected)
AVX512_SUPPORTED := $(shell grep -q avx512f /proc/cpuinfo 2>/dev/null && echo 1)
ifeq ($(AVX512_SUPPORTED),1)
  AVX512_FLAGS = -mavx512f -mavx512cd
else
  AVX512_FLAGS =
endif

LIB     = libgorilla.a
TEST    = gorilla_test
BENCH   = gorilla_bench
SRCS    = gorilla.c
OBJS    = $(SRCS:.c=.o)

.PHONY: all clean test bench

all: $(LIB) $(TEST) $(BENCH)

# Static library
$(LIB): $(OBJS)
	$(AR) rcs $@ $^

# Test binary
$(TEST): gorilla_test.c $(LIB)
	$(CC) $(CFLAGS) $(AVX512_FLAGS) -o $@ $< -L. -lgorilla -lm

# Benchmark binary
$(BENCH): gorilla_bench.c $(LIB)
	$(CC) $(CFLAGS) $(AVX512_FLAGS) -o $@ $< -L. -lgorilla -lm

# Object files
%.o: %.c gorilla.h
	$(CC) $(CFLAGS) $(AVX512_FLAGS) -c -o $@ $<

test: $(TEST)
	./$(TEST)

bench: $(BENCH)
	./$(BENCH)

clean:
	rm -f $(OBJS) $(LIB) $(TEST) $(BENCH)
