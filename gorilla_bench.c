/*
 * gorilla_bench.c - Benchmark for the Gorilla compression library
 *
 * Measures encoding/decoding throughput and compression ratio across
 * several data patterns.
 */

#define _POSIX_C_SOURCE 199309L

#include "gorilla.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <inttypes.h>

/* ── Timing ─────────────────────────────────────────────────────────── */

static double time_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* ── Data generators ────────────────────────────────────────────────── */

typedef struct {
    const char *name;
    int64_t    *timestamps;
    double     *values;
    int         n;
} dataset_t;

static void gen_constant(dataset_t *ds, int n)
{
    ds->name = "constant";
    ds->n    = n;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 60;
        ds->values[i]     = 42.0;
    }
}

static void gen_regular_sensor(dataset_t *ds, int n)
{
    ds->name = "regular_sensor";
    ds->n    = n;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 60;
        ds->values[i]     = 20.0 + 5.0 * sin((double)i / 30.0)
                                 + ((double)(rand() % 100) - 50.0) / 1000.0;
    }
}

static void gen_jittery_ts(dataset_t *ds, int n)
{
    ds->name = "jittery_timestamps";
    ds->n    = n;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 60
                            + (rand() % 11) - 5;
        ds->values[i]     = 100.0 + 0.5 * sin((double)i / 50.0);
    }
}

static void gen_stock_like(dataset_t *ds, int n)
{
    ds->name = "stock_price";
    ds->n    = n;
    double price = 150.0;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 1;
        price += ((double)(rand() % 200) - 100.0) / 1000.0;
        ds->values[i] = price;
    }
}

static void gen_sparse_change(dataset_t *ds, int n)
{
    ds->name = "sparse_changes";
    ds->n    = n;
    double val = 1.0;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 60;
        if (i % 100 == 0)
            val = (double)(rand() % 1000) / 10.0;
        ds->values[i] = val;
    }
}

static void gen_integers(dataset_t *ds, int n)
{
    ds->name = "integer_values";
    ds->n    = n;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 60;
        ds->values[i]     = (double)(rand() % 256);
    }
}

static void gen_random(dataset_t *ds, int n)
{
    ds->name = "random";
    ds->n    = n;
    for (int i = 0; i < n; i++) {
        ds->timestamps[i] = 1700000000LL + (int64_t)i * 60
                            + (rand() % 61) - 30;
        ds->values[i]     = ((double)rand() / RAND_MAX) * 2000.0 - 1000.0;
    }
}

/* ── Benchmark runner ───────────────────────────────────────────────── */

typedef struct {
    const char *name;
    int         n_points;
    size_t      raw_bytes;
    size_t      comp_bits;
    size_t      comp_bytes;
    double      encode_ns;
    double      decode_ns;
    int         iters;
    int         verified;
} bench_result_t;

static void run_bench(dataset_t *ds, uint8_t *buf, size_t buf_size,
                      int iters, bench_result_t *res, int use_batch)
{
    int n = ds->n;
    int64_t base_ts = ds->timestamps[0];

    res->name       = ds->name;
    res->n_points   = n;
    res->raw_bytes  = (size_t)n * (sizeof(int64_t) + sizeof(double));
    res->iters      = iters;

    /* ── Encode benchmark ─────────────────────────────────────────── */
    size_t bits = 0;
    double t0 = time_ns();
    for (int it = 0; it < iters; it++) {
        gorilla_encoder_t enc;
        gorilla_encoder_init(&enc, buf, buf_size, base_ts);
        if (use_batch) {
            gorilla_encoder_add_batch(&enc, ds->timestamps, ds->values, n);
        } else {
            for (int i = 0; i < n; i++)
                gorilla_encoder_add(&enc, ds->timestamps[i], ds->values[i]);
        }
        gorilla_encoder_finish(&enc, &bits);
    }
    double t1 = time_ns();
    res->encode_ns = (t1 - t0) / iters;
    res->comp_bits  = bits;
    res->comp_bytes = (bits + 7) / 8;

    /* ── Decode benchmark ─────────────────────────────────────────── */
    t0 = time_ns();
    int64_t ts;
    double  val;
    for (int it = 0; it < iters; it++) {
        gorilla_decoder_t dec;
        gorilla_decoder_init(&dec, buf, bits);
        while (gorilla_decoder_next(&dec, &ts, &val))
            ;  /* consume all */
    }
    t1 = time_ns();
    res->decode_ns = (t1 - t0) / iters;

    /* ── Verify correctness (once) ────────────────────────────────── */
    {
        gorilla_encoder_t enc;
        gorilla_encoder_init(&enc, buf, buf_size, base_ts);
        if (use_batch) {
            gorilla_encoder_add_batch(&enc, ds->timestamps, ds->values, n);
        } else {
            for (int i = 0; i < n; i++)
                gorilla_encoder_add(&enc, ds->timestamps[i], ds->values[i]);
        }
        gorilla_encoder_finish(&enc, &bits);

        gorilla_decoder_t dec;
        gorilla_decoder_init(&dec, buf, bits);
        int count = 0;
        res->verified = 1;
        while (gorilla_decoder_next(&dec, &ts, &val)) {
            if (count < n) {
                uint64_t a, b;
                memcpy(&a, &ds->values[count], 8);
                memcpy(&b, &val, 8);
                if (ts != ds->timestamps[count] || a != b)
                    res->verified = 0;
            }
            count++;
        }
        if (count != n)
            res->verified = 0;
    }
}

/* ── Pretty printing ────────────────────────────────────────────────── */

static void print_header(void)
{
    printf("%-22s %8s %10s %10s %7s %8s "
           "%10s %10s %10s %10s %10s %10s %5s\n",
           "Dataset", "Points", "Raw (B)", "Comp (B)", "Ratio",
           "Bits/pt",
           "Enc (us)", "Dec (us)",
           "Enc MB/s", "Dec MB/s",
           "Enc Mpt/s", "Dec Mpt/s", "OK");
    printf("%-22s %8s %10s %10s %7s %8s "
           "%10s %10s %10s %10s %10s %10s %5s\n",
           "----------------------", "--------",
           "----------", "----------", "-------", "--------",
           "----------", "----------",
           "----------", "----------",
           "----------", "----------", "-----");
}

static void print_result(const bench_result_t *r)
{
    double ratio     = 100.0 * (double)r->comp_bytes / (double)r->raw_bytes;
    double bits_pt   = (double)r->comp_bits / r->n_points;
    double enc_us    = r->encode_ns / 1e3;
    double dec_us    = r->decode_ns / 1e3;
    double enc_mbps  = (double)r->raw_bytes / r->encode_ns * 1e3;
    double dec_mbps  = (double)r->raw_bytes / r->decode_ns * 1e3;
    double enc_mpts  = (double)r->n_points / r->encode_ns * 1e3;
    double dec_mpts  = (double)r->n_points / r->decode_ns * 1e3;

    printf("%-22s %8d %10zu %10zu %6.1f%% %8.1f "
           "%10.1f %10.1f %10.1f %10.1f %10.2f %10.2f %5s\n",
           r->name, r->n_points, r->raw_bytes, r->comp_bytes,
           ratio, bits_pt,
           enc_us, dec_us,
           enc_mbps, dec_mbps,
           enc_mpts, dec_mpts,
           r->verified ? "yes" : "FAIL");
}

/* ── Main ───────────────────────────────────────────────────────────── */

int main(int argc, char **argv)
{
    int n_points = 100000;
    int iters    = 100;

    if (argc > 1) n_points = atoi(argv[1]);
    if (argc > 2) iters    = atoi(argv[2]);
    if (n_points < 1) n_points = 100000;
    if (iters    < 1) iters    = 100;

    printf("Gorilla Compression Benchmark\n");
    printf("Points per dataset: %d   Iterations: %d\n", n_points, iters);
#if defined(__AVX512F__) && defined(__AVX512CD__)
    printf("AVX-512:            enabled (F + CD)\n");
#else
    printf("AVX-512:            not available (scalar only)\n");
#endif
    printf("\n");

    /* Allocate shared buffers */
    int64_t *ts_buf  = malloc((size_t)n_points * sizeof(int64_t));
    double  *val_buf = malloc((size_t)n_points * sizeof(double));
    /* Worst case: ~17 bytes/point (header bits for every field) */
    size_t  buf_size = (size_t)n_points * 20 + 256;
    uint8_t *comp_buf = malloc(buf_size);

    if (!ts_buf || !val_buf || !comp_buf) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    dataset_t ds;
    ds.timestamps = ts_buf;
    ds.values     = val_buf;

    typedef void (*gen_fn)(dataset_t *, int);
    gen_fn generators[] = {
        gen_constant,
        gen_regular_sensor,
        gen_jittery_ts,
        gen_stock_like,
        gen_sparse_change,
        gen_integers,
        gen_random,
    };
    int n_gen = (int)(sizeof(generators) / sizeof(generators[0]));

    /* ── Per-point (scalar) benchmark ────────────────────────────── */
    printf("Per-point encoder (scalar):\n");
    bench_result_t results_scalar[7];
    int nr_s = 0;
    srand(42);
    print_header();
    for (int g = 0; g < n_gen; g++) {
        generators[g](&ds, n_points);
        run_bench(&ds, comp_buf, buf_size, iters, &results_scalar[nr_s], 0);
        print_result(&results_scalar[nr_s]);
        nr_s++;
    }

    /* ── Batch (AVX-512) benchmark ───────────────────────────────── */
    printf("\nBatch encoder (AVX-512):\n");
    bench_result_t results_batch[7];
    int nr_b = 0;
    srand(42);
    print_header();
    for (int g = 0; g < n_gen; g++) {
        generators[g](&ds, n_points);
        run_bench(&ds, comp_buf, buf_size, iters, &results_batch[nr_b], 1);
        print_result(&results_batch[nr_b]);
        nr_b++;
    }

    /* ── Speedup comparison ──────────────────────────────────────── */
    printf("\n--- Batch vs Scalar Speedup ---\n");
    printf("%-22s %10s %10s %10s\n",
           "Dataset", "Scalar us", "Batch us", "Speedup");
    printf("%-22s %10s %10s %10s\n",
           "----------------------",
           "----------", "----------", "----------");
    double total_scalar = 0, total_batch = 0;
    for (int i = 0; i < nr_s; i++) {
        double s = results_scalar[i].encode_ns / 1e3;
        double b = results_batch[i].encode_ns / 1e3;
        total_scalar += results_scalar[i].encode_ns;
        total_batch  += results_batch[i].encode_ns;
        printf("%-22s %10.1f %10.1f %9.2fx\n",
               results_scalar[i].name, s, b, s / b);
    }
    printf("%-22s %10.1f %10.1f %9.2fx\n",
           "AVERAGE",
           total_scalar / nr_s / 1e3,
           total_batch  / nr_b / 1e3,
           total_scalar / total_batch);

    /* Verify all */
    int all_ok = 1;
    for (int i = 0; i < nr_s; i++)
        if (!results_scalar[i].verified) all_ok = 0;
    for (int i = 0; i < nr_b; i++)
        if (!results_batch[i].verified) all_ok = 0;
    printf("\nAll verified: %s\n", all_ok ? "yes" : "FAIL");

    free(ts_buf);
    free(val_buf);
    free(comp_buf);
    return all_ok ? 0 : 1;
}
