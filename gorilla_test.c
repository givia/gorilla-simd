/*
 * gorilla_test.c - Test / example program for the Gorilla compression library
 *
 * Demonstrates encoding and decoding of time series data, and prints
 * compression statistics.
 */

#include "gorilla.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <inttypes.h>

/* ── Helpers ────────────────────────────────────────────────────────── */

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

static void check(gorilla_status_t rc, const char *ctx)
{
    if (rc != GORILLA_OK) {
        fprintf(stderr, "ERROR [%s]: %s\n", ctx, gorilla_strerror(rc));
        exit(EXIT_FAILURE);
    }
}

/* ── Test 1: fixed-interval sensor data ─────────────────────────────── */

static void test_fixed_interval(void)
{
    printf("=== Test 1: Fixed-interval sensor data ===\n");

    /* Simulate a temperature sensor sampling every 60 s for 2 hours */
    const int64_t base_ts  = 1700000000;  /* some Unix epoch          */
    const int     interval = 60;          /* seconds                  */
    const int     n_points = 120;

    /* Generate synthetic data */
    int64_t timestamps[120];
    double  values[120];

    srand(42);
    for (int i = 0; i < n_points; i++) {
        timestamps[i] = base_ts + (int64_t)i * interval;
        /* Slowly drifting temperature with small noise */
        values[i] = 20.0 + 5.0 * sin((double)i / 20.0)
                         + ((double)(rand() % 100) - 50.0) / 500.0;
    }

    /* Encode */
    uint8_t buf[8192];
    gorilla_encoder_t enc;
    check(gorilla_encoder_init(&enc, buf, sizeof(buf), base_ts), "enc_init");

    for (int i = 0; i < n_points; i++)
        check(gorilla_encoder_add(&enc, timestamps[i], values[i]), "enc_add");

    size_t bits;
    check(gorilla_encoder_finish(&enc, &bits), "enc_finish");

    size_t raw_size = (size_t)n_points * (sizeof(int64_t) + sizeof(double));
    size_t comp_bytes = (bits + 7) / 8;

    printf("  Points:           %d\n", n_points);
    printf("  Raw size:         %zu bytes\n", raw_size);
    printf("  Compressed:       %zu bytes (%zu bits)\n", comp_bytes, bits);
    printf("  Ratio:            %.2f%%\n",
           100.0 * (double)comp_bytes / (double)raw_size);
    printf("  Bits per point:   %.1f\n", (double)bits / n_points);

    /* Decode and verify */
    gorilla_decoder_t dec;
    check(gorilla_decoder_init(&dec, buf, bits), "dec_init");

    int count = 0;
    int64_t ts;
    double val;
    int mismatches = 0;

    while (gorilla_decoder_next(&dec, &ts, &val)) {
        if (ts != timestamps[count] || val != values[count]) {
            fprintf(stderr, "  MISMATCH at point %d: "
                    "ts=%" PRId64 "/%" PRId64 " val=%.15g/%.15g\n",
                    count, ts, timestamps[count], val, values[count]);
            mismatches++;
        }
        count++;
    }

    printf("  Decoded points:   %d\n", count);
    printf("  Result:           %s\n\n",
           (count == n_points && mismatches == 0) ? "PASS" : "FAIL");
}

/* ── Test 2: constant values ────────────────────────────────────────── */

static void test_constant_values(void)
{
    printf("=== Test 2: Constant values (best case) ===\n");

    const int64_t base_ts = 1700000000;
    const int n_points = 1000;

    uint8_t buf[8192];
    gorilla_encoder_t enc;
    check(gorilla_encoder_init(&enc, buf, sizeof(buf), base_ts), "enc_init");

    for (int i = 0; i < n_points; i++)
        check(gorilla_encoder_add(&enc, base_ts + i * 60, 42.0), "enc_add");

    size_t bits;
    check(gorilla_encoder_finish(&enc, &bits), "enc_finish");

    size_t raw_size = (size_t)n_points * 16;
    size_t comp_bytes = (bits + 7) / 8;

    printf("  Points:           %d\n", n_points);
    printf("  Raw size:         %zu bytes\n", raw_size);
    printf("  Compressed:       %zu bytes (%zu bits)\n", comp_bytes, bits);
    printf("  Ratio:            %.2f%%\n",
           100.0 * (double)comp_bytes / (double)raw_size);
    printf("  Bits per point:   %.1f\n", (double)bits / n_points);

    /* Decode and verify */
    gorilla_decoder_t dec;
    check(gorilla_decoder_init(&dec, buf, bits), "dec_init");

    int count = 0;
    int64_t ts;
    double val;
    int pass = 1;

    while (gorilla_decoder_next(&dec, &ts, &val)) {
        if (ts != base_ts + count * 60 || val != 42.0)
            pass = 0;
        count++;
    }

    printf("  Decoded points:   %d\n", count);
    printf("  Result:           %s\n\n",
           (count == n_points && pass) ? "PASS" : "FAIL");
}

/* ── Test 3: random data (worst case) ───────────────────────────────── */

static void test_random_data(void)
{
    printf("=== Test 3: Random values (worst case) ===\n");

    const int64_t base_ts = 1700000000;
    const int n_points = 500;

    int64_t timestamps[500];
    double  values[500];

    srand(123);
    for (int i = 0; i < n_points; i++) {
        timestamps[i] = base_ts + i * 60 + (rand() % 30) - 15;
        values[i] = (double)rand() / RAND_MAX * 1000.0 - 500.0;
    }

    uint8_t buf[65536];
    gorilla_encoder_t enc;
    check(gorilla_encoder_init(&enc, buf, sizeof(buf), base_ts), "enc_init");

    for (int i = 0; i < n_points; i++)
        check(gorilla_encoder_add(&enc, timestamps[i], values[i]), "enc_add");

    size_t bits;
    check(gorilla_encoder_finish(&enc, &bits), "enc_finish");

    size_t raw_size = (size_t)n_points * 16;
    size_t comp_bytes = (bits + 7) / 8;

    printf("  Points:           %d\n", n_points);
    printf("  Raw size:         %zu bytes\n", raw_size);
    printf("  Compressed:       %zu bytes (%zu bits)\n", comp_bytes, bits);
    printf("  Ratio:            %.2f%%\n",
           100.0 * (double)comp_bytes / (double)raw_size);
    printf("  Bits per point:   %.1f\n", (double)bits / n_points);

    /* Decode and verify */
    gorilla_decoder_t dec;
    check(gorilla_decoder_init(&dec, buf, bits), "dec_init");

    int count = 0;
    int64_t ts;
    double val;
    int mismatches = 0;

    while (gorilla_decoder_next(&dec, &ts, &val)) {
        if (ts != timestamps[count] || val != values[count])
            mismatches++;
        count++;
    }

    printf("  Decoded points:   %d\n", count);
    printf("  Result:           %s\n\n",
           (count == n_points && mismatches == 0) ? "PASS" : "FAIL");
}

/* ── Test 4: edge cases ─────────────────────────────────────────────── */

static void test_edge_cases(void)
{
    printf("=== Test 4: Edge cases ===\n");

    double edge_values[] = {
        0.0, -0.0, 1.0, -1.0,
        1e-300, 1e+300,
        (double)0x7FF0000000000000ULL,  /* will be a large double */
        3.14159265358979323846,
        2.71828182845904523536,
    };
    const int n_points = (int)ARRAY_LEN(edge_values);
    const int64_t base_ts = 1000;

    uint8_t buf[4096];
    gorilla_encoder_t enc;
    check(gorilla_encoder_init(&enc, buf, sizeof(buf), base_ts), "enc_init");

    for (int i = 0; i < n_points; i++)
        check(gorilla_encoder_add(&enc, base_ts + i, edge_values[i]),
              "enc_add");

    size_t bits;
    check(gorilla_encoder_finish(&enc, &bits), "enc_finish");

    /* Decode and verify exact bit-for-bit match */
    gorilla_decoder_t dec;
    check(gorilla_decoder_init(&dec, buf, bits), "dec_init");

    int count = 0;
    int64_t ts;
    double val;
    int pass = 1;

    while (gorilla_decoder_next(&dec, &ts, &val)) {
        uint64_t orig_bits, dec_bits;
        memcpy(&orig_bits, &edge_values[count], 8);
        memcpy(&dec_bits, &val, 8);
        if (orig_bits != dec_bits) {
            fprintf(stderr, "  MISMATCH at point %d: "
                    "0x%016" PRIX64 " vs 0x%016" PRIX64 "\n",
                    count, orig_bits, dec_bits);
            pass = 0;
        }
        count++;
    }

    printf("  Points:           %d\n", n_points);
    printf("  Decoded points:   %d\n", count);
    printf("  Result:           %s (bit-exact)\n\n",
           (count == n_points && pass) ? "PASS" : "FAIL");
}

/* ── Test 5: single point ───────────────────────────────────────────── */

static void test_single_point(void)
{
    printf("=== Test 5: Single data point ===\n");

    uint8_t buf[256];
    gorilla_encoder_t enc;
    check(gorilla_encoder_init(&enc, buf, sizeof(buf), 1000), "enc_init");
    check(gorilla_encoder_add(&enc, 1060, 99.5), "enc_add");

    size_t bits;
    check(gorilla_encoder_finish(&enc, &bits), "enc_finish");

    gorilla_decoder_t dec;
    check(gorilla_decoder_init(&dec, buf, bits), "dec_init");

    int64_t ts;
    double val;
    int pass = 0;

    if (gorilla_decoder_next(&dec, &ts, &val)) {
        if (ts == 1060 && val == 99.5)
            pass = 1;
    }
    /* Should be no more points */
    if (gorilla_decoder_next(&dec, &ts, &val))
        pass = 0;

    printf("  Compressed:       %zu bytes (%zu bits)\n", (bits + 7) / 8, bits);
    printf("  Result:           %s\n\n", pass ? "PASS" : "FAIL");
}

/* ── Main ───────────────────────────────────────────────────────────── */

int main(void)
{
    printf("Gorilla Time Series Compression Library - Test Suite\n");
    printf("====================================================\n\n");

    test_fixed_interval();
    test_constant_values();
    test_random_data();
    test_edge_cases();
    test_single_point();

    printf("All tests complete.\n");
    return 0;
}
