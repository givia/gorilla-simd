/*
 * gorilla.h - Gorilla Time Series Compression Library
 *
 * Implementation of the compression algorithm described in:
 * "Gorilla: A Fast, Scalable, In-Memory Time Series Database"
 * (Pelkonen et al., VLDB 2015)
 *
 * Two complementary schemes:
 *   1. Delta-of-delta encoding for timestamps
 *   2. XOR-based encoding for floating-point values
 *
 * Usage:
 *   // --- Compression ---
 *   gorilla_encoder_t enc;
 *   gorilla_encoder_init(&enc, buf, buf_size, first_timestamp);
 *   gorilla_encoder_add(&enc, timestamp, value);
 *   ...
 *   size_t compressed_bits = gorilla_encoder_finish(&enc);
 *
 *   // --- Decompression ---
 *   gorilla_decoder_t dec;
 *   gorilla_decoder_init(&dec, buf, compressed_bits);
 *   int64_t ts; double val;
 *   while (gorilla_decoder_next(&dec, &ts, &val)) { ... }
 */

#ifndef GORILLA_H
#define GORILLA_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Error codes ────────────────────────────────────────────────────── */

typedef enum {
    GORILLA_OK            =  0,
    GORILLA_ERR_NULL      = -1,  /* NULL pointer argument               */
    GORILLA_ERR_OVERFLOW  = -2,  /* output buffer too small              */
    GORILLA_ERR_CORRUPT   = -3,  /* malformed compressed stream          */
    GORILLA_ERR_FINISHED  = -4,  /* encoder/decoder already finalised    */
} gorilla_status_t;

/* ── Bit-stream writer (internal, exposed for advanced use) ─────── */

typedef struct {
    uint8_t *buf;       /* output byte buffer                           */
    size_t   cap_bits;  /* capacity in bits                             */
    size_t   pos;       /* current write position in bits               */
} gorilla_bw_t;

/* ── Bit-stream reader (internal, exposed for advanced use) ─────── */

typedef struct {
    const uint8_t *buf;
    size_t         len_bits;
    size_t         pos;
} gorilla_br_t;

/* ── Encoder ────────────────────────────────────────────────────────── */

typedef struct {
    gorilla_bw_t bw;

    /* Timestamp state */
    int64_t  t0;            /* block header timestamp                   */
    int64_t  t_prev;        /* previous timestamp                       */
    int64_t  delta_prev;    /* previous delta                           */

    /* Value state */
    uint64_t v_prev;        /* previous value (as raw bits)             */
    uint8_t  leading_zeros; /* previous leading-zero count              */
    uint8_t  trailing_zeros;/* previous trailing-zero count             */

    uint32_t count;         /* number of data points written            */
    bool     finished;
} gorilla_encoder_t;

/* ── Decoder ────────────────────────────────────────────────────────── */

typedef struct {
    gorilla_br_t br;

    /* Timestamp state */
    int64_t  t_prev;
    int64_t  delta_prev;

    /* Value state */
    uint64_t v_prev;
    uint8_t  leading_zeros;
    uint8_t  trailing_zeros;

    uint32_t count;         /* number of points decoded so far          */
    bool     first_read;    /* true before the first value is read      */
    bool     finished;
} gorilla_decoder_t;

/* ── Encoder API ────────────────────────────────────────────────────── */

/**
 * Initialise an encoder.
 *
 * @param enc             Encoder state (caller-allocated).
 * @param buf             Output buffer for compressed data.
 * @param buf_size        Size of output buffer in bytes.
 * @param first_timestamp The block-header timestamp (written uncompressed).
 * @return GORILLA_OK on success.
 */
gorilla_status_t gorilla_encoder_init(gorilla_encoder_t *enc,
                                      uint8_t *buf, size_t buf_size,
                                      int64_t first_timestamp);

/**
 * Append a (timestamp, value) pair to the compressed stream.
 *
 * Timestamps must be monotonically non-decreasing.
 *
 * @return GORILLA_OK, or GORILLA_ERR_OVERFLOW if the buffer is full.
 */
gorilla_status_t gorilla_encoder_add(gorilla_encoder_t *enc,
                                     int64_t timestamp,
                                     double value);

/**
 * Finalise the compressed stream.
 *
 * @param out_bits  If non-NULL, receives the total number of bits written.
 * @return GORILLA_OK on success.
 */
gorilla_status_t gorilla_encoder_finish(gorilla_encoder_t *enc,
                                        size_t *out_bits);

/**
 * @return Number of data points written so far.
 */
uint32_t gorilla_encoder_count(const gorilla_encoder_t *enc);

/**
 * @return Number of bits written so far.
 */
size_t gorilla_encoder_bits(const gorilla_encoder_t *enc);

/* ── Decoder API ────────────────────────────────────────────────────── */

/**
 * Initialise a decoder.
 *
 * @param dec       Decoder state (caller-allocated).
 * @param buf       Compressed data produced by the encoder.
 * @param len_bits  Length of compressed data in bits (from gorilla_encoder_finish).
 * @return GORILLA_OK on success.
 */
gorilla_status_t gorilla_decoder_init(gorilla_decoder_t *dec,
                                      const uint8_t *buf, size_t len_bits);

/**
 * Decode the next (timestamp, value) pair.
 *
 * @param out_ts   Receives the decoded timestamp.
 * @param out_val  Receives the decoded value.
 * @return true if a pair was decoded, false if the stream is exhausted.
 */
bool gorilla_decoder_next(gorilla_decoder_t *dec,
                          int64_t *out_ts, double *out_val);

/**
 * @return Number of data points decoded so far.
 */
uint32_t gorilla_decoder_count(const gorilla_decoder_t *dec);

/* ── Batch API ──────────────────────────────────────────────────────── */

/**
 * Append a batch of (timestamp, value) pairs.
 *
 * Uses AVX-512 vectorised preprocessing when available for significantly
 * higher throughput than per-point gorilla_encoder_add().
 *
 * @param enc        Encoder state.
 * @param timestamps Array of timestamps (monotonically non-decreasing).
 * @param values     Array of double values.
 * @param count      Number of data points.
 * @return GORILLA_OK, or GORILLA_ERR_OVERFLOW if the buffer fills up.
 */
gorilla_status_t gorilla_encoder_add_batch(gorilla_encoder_t *enc,
                                           const int64_t *timestamps,
                                           const double *values,
                                           int count);

/**
 * Decode all remaining points into caller-provided arrays.
 *
 * @param dec        Decoder state.
 * @param out_ts     Array to receive timestamps (must have capacity for max_count).
 * @param out_vals   Array to receive values.
 * @param max_count  Capacity of output arrays.
 * @param out_count  Receives actual number of points decoded.
 * @return GORILLA_OK on success.
 */
gorilla_status_t gorilla_decoder_read_all(gorilla_decoder_t *dec,
                                          int64_t *out_ts, double *out_vals,
                                          int max_count, int *out_count);

/* ── Utility ────────────────────────────────────────────────────────── */

/**
 * Return a human-readable string for a status code.
 */
const char *gorilla_strerror(gorilla_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* GORILLA_H */
