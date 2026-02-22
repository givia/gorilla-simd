# Gorilla Time Series Compression Library

A C implementation of the Gorilla compression algorithm from Facebook's paper
*"Gorilla: A Fast, Scalable, In-Memory Time Series Database"* (Pelkonen et al., VLDB 2015).

Uses **AVX-512** vectorized batch processing when available for higher throughput.

## Overview

Gorilla compression achieves high compression ratios on time series data using two
complementary techniques:

- **Delta-of-delta encoding** for timestamps — exploits the fact that most time
  series are sampled at regular intervals.
- **XOR-based encoding** for IEEE 754 double values — exploits the fact that
  consecutive values in a time series are often similar.

The compression is **lossless** — decoded values are bit-exact copies of the originals.

## Building

```bash
make        # builds libgorilla.a, gorilla_test, and gorilla_bench
make test   # builds and runs the test suite
make bench  # builds and runs the benchmark
make clean  # removes build artifacts
```

AVX-512 support is auto-detected from `/proc/cpuinfo`. On CPUs with AVX-512F and
AVX-512CD, the library is compiled with `-mavx512f -mavx512cd` for vectorized
batch operations. On other CPUs, a scalar fallback is used transparently.

## API

### Per-point Encoder

```c
#include "gorilla.h"

uint8_t buf[8192];
gorilla_encoder_t enc;

// Initialize with output buffer and block header timestamp
gorilla_encoder_init(&enc, buf, sizeof(buf), base_timestamp);

// Add data points one at a time (timestamp must be non-decreasing)
gorilla_encoder_add(&enc, timestamp, value);

// Finalize and get compressed size
size_t bits;
gorilla_encoder_finish(&enc, &bits);
```

### Batch Encoder (AVX-512 accelerated)

```c
// Add many points at once — uses AVX-512 vectorized lzcnt/tzcnt
// when available, with automatic scalar fallback
gorilla_encoder_add_batch(&enc, timestamps, values, count);
```

### Decoder

```c
gorilla_decoder_t dec;
gorilla_decoder_init(&dec, buf, bits);

int64_t ts;
double val;
while (gorilla_decoder_next(&dec, &ts, &val)) {
    // process (ts, val)
}

// Or decode all at once:
int64_t ts_out[N];
double  val_out[N];
int     decoded;
gorilla_decoder_read_all(&dec, ts_out, val_out, N, &decoded);
```

### Error Handling

All encoder functions return `gorilla_status_t`. Use `gorilla_strerror()` for
human-readable messages:

| Code                    | Meaning                        |
|-------------------------|--------------------------------|
| `GORILLA_OK`            | Success                        |
| `GORILLA_ERR_NULL`      | NULL pointer argument          |
| `GORILLA_ERR_OVERFLOW`  | Output buffer too small        |
| `GORILLA_ERR_CORRUPT`   | Malformed compressed stream    |
| `GORILLA_ERR_FINISHED`  | Encoder/decoder already closed |

## Performance

### Compression Ratios

| Data pattern       | Bits/point | Compression ratio |
|--------------------|------------|-------------------|
| Constant values    | ~2.0       | 1.6%              |
| Sparse changes     | ~2.7       | 2.1%              |
| Regular sensor     | ~67        | 52%               |
| Stock-like prices  | ~67        | 52%               |
| Random data        | ~75        | 59%               |

### Throughput (100K points, AVX-512 enabled)

| Mode           | Encode Mpt/s | Decode Mpt/s |
|----------------|--------------|--------------|
| Scalar (const) | 309          | 159          |
| Batch (const)  | 408          | 158          |
| Scalar (avg)   | 166          | 130          |
| Batch (avg)    | 227          | 130          |

Optimizations applied:
- **Word-level bitstream I/O** — 64-bit read-modify-write with `bswap` instead of per-bit operations
- **AVX-512 buffer zeroing** — 512-bit stores for buffer initialization
- **AVX-512 batch lzcnt** — `_mm512_lzcnt_epi64` computes 8 leading-zero counts in one instruction (AVX-512CD)
- **AVX-512 batch tzcnt** — vectorized trailing-zero via `x & -x` + lzcnt

## Files

| File               | Description                                |
|--------------------|--------------------------------------------|
| `gorilla.h`        | Public API header                          |
| `gorilla.c`        | Implementation (AVX-512 + scalar fallback) |
| `gorilla_test.c`   | Test suite / usage examples                |
| `gorilla_bench.c`  | Benchmark (scalar vs batch comparison)     |
| `Makefile`          | Build system with AVX-512 auto-detection   |

## License

Public domain / MIT — use however you like.
