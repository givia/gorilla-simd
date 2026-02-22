/*
 * gorilla.c - Gorilla Time Series Compression Library (implementation)
 *
 * Algorithms based on:
 *   "Gorilla: A Fast, Scalable, In-Memory Time Series Database"
 *   (Pelkonen et al., VLDB 2015)
 *
 * Timestamp compression  – delta-of-delta with variable-length encoding
 * Value compression      – XOR with run-length leading/trailing zero tracking
 *
 * Optimisations:
 *   - Word-level bitstream I/O (up to 8x fewer memory ops than bit-level)
 *   - AVX-512 vectorised batch preprocessing (XOR, lzcnt, tzcnt, deltas)
 *   - AVX-512 accelerated buffer operations
 */

#include "gorilla.h"
#include <string.h>

/* ════════════════════════════════════════════════════════════════════════
 *  AVX-512 detection and includes
 * ════════════════════════════════════════════════════════════════════════ */

#if defined(__AVX512F__) && defined(__AVX512CD__)
#include <immintrin.h>
#define GORILLA_AVX512 1
#else
#define GORILLA_AVX512 0
#endif

/* ════════════════════════════════════════════════════════════════════════
 *  Helpers
 * ════════════════════════════════════════════════════════════════════════ */

static inline int clz64(uint64_t x)
{
    return x ? __builtin_clzll(x) : 64;
}

static inline int ctz64(uint64_t x)
{
    return x ? __builtin_ctzll(x) : 64;
}

/* ════════════════════════════════════════════════════════════════════════
 *  Bit-stream writer — word-level I/O
 *
 *  Instead of setting individual bits, we left-align the value in a
 *  64-bit word and OR it into the buffer with a single 64-bit
 *  read-modify-write (bswap + OR) or a short byte loop near the end.
 * ════════════════════════════════════════════════════════════════════════ */

static void bw_init(gorilla_bw_t *bw, uint8_t *buf, size_t cap_bytes)
{
    bw->buf      = buf;
    bw->cap_bits = cap_bytes * 8;
    bw->pos      = 0;

#if GORILLA_AVX512
    /* Zero buffer using 512-bit stores */
    size_t i = 0;
    const __m512i zero = _mm512_setzero_si512();
    for (; i + 64 <= cap_bytes; i += 64)
        _mm512_storeu_si512((__m512i *)(buf + i), zero);
    if (i < cap_bytes)
        memset(buf + i, 0, cap_bytes - i);
#else
    memset(buf, 0, cap_bytes);
#endif
}

/*
 * Write n bits (1..64) from the LSBs of val, MSB-first into the stream.
 *
 * Strategy: left-align val in a 64-bit word, shift it to the current
 * bit offset within the target byte, then OR into the buffer.  This
 * touches at most 9 bytes and avoids per-bit branching.
 */
static gorilla_status_t bw_write(gorilla_bw_t *bw, uint64_t val, int n)
{
    if (bw->pos + (size_t)n > bw->cap_bits)
        return GORILLA_ERR_OVERFLOW;

    /* Left-align the n-bit value in a 64-bit word */
    uint64_t v = (n < 64) ? (val << (64 - n)) : val;

    size_t   idx = bw->pos >> 3;
    unsigned off = bw->pos & 7;

    uint64_t hi = (off == 0) ? v : (v >> off);

    /*
     * Fast path: if we can safely read/write 8 bytes from idx,
     * use a single 64-bit read-modify-write with bswap.
     */
    size_t cap_bytes = bw->cap_bits >> 3;
    if (idx + 8 <= cap_bytes) {
        uint64_t existing;
        memcpy(&existing, bw->buf + idx, 8);
        existing |= __builtin_bswap64(hi);
        memcpy(bw->buf + idx, &existing, 8);
    } else {
        /* Near buffer end: byte-by-byte */
        unsigned span = (off + (unsigned)n + 7) >> 3;
        unsigned wb = (span < 8) ? span : 8;
        for (unsigned i = 0; i < wb; i++)
            bw->buf[idx + i] |= (uint8_t)(hi >> (56 - i * 8));
    }

    /* 9th byte when off + n > 64 */
    if (off > 0 && off + (unsigned)n > 64)
        bw->buf[idx + 8] |= (uint8_t)(v << (8 - off));

    bw->pos += (size_t)n;
    return GORILLA_OK;
}

static gorilla_status_t bw_write_bit(gorilla_bw_t *bw, int bit)
{
    if (bw->pos >= bw->cap_bits)
        return GORILLA_ERR_OVERFLOW;

    if (bit)
        bw->buf[bw->pos >> 3] |= (uint8_t)(0x80u >> (bw->pos & 7));
    bw->pos++;
    return GORILLA_OK;
}

/* ════════════════════════════════════════════════════════════════════════
 *  Bit-stream reader — word-level I/O
 * ════════════════════════════════════════════════════════════════════════ */

static void br_init(gorilla_br_t *br, const uint8_t *buf, size_t len_bits)
{
    br->buf      = buf;
    br->len_bits = len_bits;
    br->pos      = 0;
}

/*
 * Read n bits (1..64), MSB-first, into the LSBs of *out.
 *
 * Loads an aligned 64-bit word from the buffer, shifts to extract the
 * desired bits.  Handles the edge case where the field spans a 9th byte.
 */
static bool br_read(gorilla_br_t *br, int n, uint64_t *out)
{
    if (br->pos + (size_t)n > br->len_bits)
        return false;

    size_t   idx = br->pos >> 3;
    unsigned off = br->pos & 7;

    size_t total_bytes = (br->len_bits + 7) >> 3;
    uint64_t hi;

    /* Fast path: 8-byte unaligned load + bswap */
    if (idx + 8 <= total_bytes) {
        memcpy(&hi, br->buf + idx, 8);
        hi = __builtin_bswap64(hi);
    } else {
        /* Near end: assemble byte-by-byte */
        hi = 0;
        size_t avail = total_bytes - idx;
        for (size_t i = 0; i < avail && i < 8; i++)
            hi = (hi << 8) | br->buf[idx + i];
        if (avail < 8)
            hi <<= (unsigned)(8 - avail) * 8;
    }

    uint64_t result;
    if (off == 0) {
        result = hi;
    } else {
        uint8_t extra = (idx + 8 < total_bytes) ? br->buf[idx + 8] : 0;
        result = (hi << off) | ((uint64_t)extra >> (8 - off));
    }

    *out = result >> (64 - n);
    br->pos += (size_t)n;
    return true;
}

static bool br_read_bit(gorilla_br_t *br, int *bit)
{
    if (br->pos >= br->len_bits)
        return false;

    *bit = (br->buf[br->pos >> 3] >> (7 - (br->pos & 7))) & 1;
    br->pos++;
    return true;
}

/* ════════════════════════════════════════════════════════════════════════
 *  Timestamp encoding helpers (delta-of-delta)
 *
 *  Encoding table for delta-of-delta (dod):
 *    dod == 0              → '0'
 *    dod in [-63, 64]      → '10'  + 7-bit value
 *    dod in [-255, 256]    → '110' + 9-bit value
 *    dod in [-2047, 2048]  → '1110' + 12-bit value
 *    otherwise             → '1111' + 32-bit value
 * ════════════════════════════════════════════════════════════════════════ */

static gorilla_status_t encode_timestamp(gorilla_encoder_t *enc, int64_t ts)
{
    gorilla_status_t rc;

    if (enc->count == 0) {
        int64_t delta = ts - enc->t0;
        rc = bw_write(&enc->bw, (uint64_t)delta, 64);
        if (rc != GORILLA_OK) return rc;
        enc->t_prev     = ts;
        enc->delta_prev = delta;
        return GORILLA_OK;
    }

    int64_t delta = ts - enc->t_prev;
    int64_t dod   = delta - enc->delta_prev;

    if (dod == 0) {
        rc = bw_write_bit(&enc->bw, 0);
    } else if (dod >= -63 && dod <= 64) {
        rc = bw_write(&enc->bw, 0x02, 2);  /* '10' */
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(dod + 63) & 0x7F, 7);
    } else if (dod >= -255 && dod <= 256) {
        rc = bw_write(&enc->bw, 0x06, 3);  /* '110' */
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(dod + 255) & 0x1FF, 9);
    } else if (dod >= -2047 && dod <= 2048) {
        rc = bw_write(&enc->bw, 0x0E, 4);  /* '1110' */
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(dod + 2047) & 0xFFF, 12);
    } else {
        rc = bw_write(&enc->bw, 0x0F, 4);  /* '1111' */
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(int32_t)dod, 32);
    }

    enc->t_prev     = ts;
    enc->delta_prev = delta;
    return rc;
}

/*
 * Encode a timestamp using a pre-computed delta and delta-of-delta.
 * Used by the batch API to avoid recomputing DODs.
 */
static inline gorilla_status_t encode_timestamp_dod(gorilla_encoder_t *enc,
                                             int64_t ts, int64_t delta,
                                             int64_t dod)
{
    gorilla_status_t rc;

    if (dod == 0) {
        rc = bw_write_bit(&enc->bw, 0);
    } else if (dod >= -63 && dod <= 64) {
        rc = bw_write(&enc->bw, 0x02, 2);
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(dod + 63) & 0x7F, 7);
    } else if (dod >= -255 && dod <= 256) {
        rc = bw_write(&enc->bw, 0x06, 3);
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(dod + 255) & 0x1FF, 9);
    } else if (dod >= -2047 && dod <= 2048) {
        rc = bw_write(&enc->bw, 0x0E, 4);
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(dod + 2047) & 0xFFF, 12);
    } else {
        rc = bw_write(&enc->bw, 0x0F, 4);
        if (rc == GORILLA_OK)
            rc = bw_write(&enc->bw, (uint64_t)(int32_t)dod, 32);
    }

    enc->t_prev     = ts;
    enc->delta_prev = delta;
    return rc;
}

/*
 * Encode a value using pre-computed XOR, leading, and trailing zero counts.
 * Used by the batch API to skip redundant scalar XOR/clz/ctz.
 */
static inline gorilla_status_t encode_value_precomp(gorilla_encoder_t *enc,
                                             uint64_t cur,
                                             uint64_t xor_val,
                                             int leading, int trailing)
{
    gorilla_status_t rc;

    if (xor_val == 0) {
        rc = bw_write_bit(&enc->bw, 0);
    } else {
        rc = bw_write_bit(&enc->bw, 1);
        if (rc != GORILLA_OK) goto done;

        if (leading > 31) leading = 31;
        int center = 64 - leading - trailing;

        if (leading >= enc->leading_zeros &&
            trailing >= enc->trailing_zeros) {
            /* Control bit '0': reuse previous window */
            rc = bw_write_bit(&enc->bw, 0);
            if (rc != GORILLA_OK) goto done;
            int prev_center = 64 - enc->leading_zeros - enc->trailing_zeros;
            rc = bw_write(&enc->bw, xor_val >> enc->trailing_zeros,
                          prev_center);
        } else {
            /* Control bit '1': new window */
            rc = bw_write_bit(&enc->bw, 1);
            if (rc != GORILLA_OK) goto done;
            rc = bw_write(&enc->bw, (uint64_t)leading, 5);
            if (rc != GORILLA_OK) goto done;
            rc = bw_write(&enc->bw, (uint64_t)(center & 0x3F), 6);
            if (rc != GORILLA_OK) goto done;
            rc = bw_write(&enc->bw, xor_val >> trailing, center);
            if (rc != GORILLA_OK) goto done;
            enc->leading_zeros  = (uint8_t)leading;
            enc->trailing_zeros = (uint8_t)trailing;
        }
    }

done:
    enc->v_prev = cur;
    return rc;
}

static bool decode_timestamp(gorilla_decoder_t *dec, int64_t *out_ts)
{
    if (dec->count == 0) {
        uint64_t raw;
        if (!br_read(&dec->br, 64, &raw))
            return false;
        int64_t delta = (int64_t)raw;
        dec->t_prev    += delta;
        dec->delta_prev = delta;
        *out_ts = dec->t_prev;
        return true;
    }

    int bit;
    if (!br_read_bit(&dec->br, &bit))
        return false;

    int64_t dod;

    if (bit == 0) {
        dod = 0;
    } else {
        if (!br_read_bit(&dec->br, &bit))
            return false;
        if (bit == 0) {
            uint64_t raw;
            if (!br_read(&dec->br, 7, &raw))
                return false;
            dod = (int64_t)raw - 63;
        } else {
            if (!br_read_bit(&dec->br, &bit))
                return false;
            if (bit == 0) {
                uint64_t raw;
                if (!br_read(&dec->br, 9, &raw))
                    return false;
                dod = (int64_t)raw - 255;
            } else {
                if (!br_read_bit(&dec->br, &bit))
                    return false;
                if (bit == 0) {
                    uint64_t raw;
                    if (!br_read(&dec->br, 12, &raw))
                        return false;
                    dod = (int64_t)raw - 2047;
                } else {
                    uint64_t raw;
                    if (!br_read(&dec->br, 32, &raw))
                        return false;
                    dod = (int64_t)(int32_t)(uint32_t)raw;
                }
            }
        }
    }

    int64_t delta = dec->delta_prev + dod;
    dec->t_prev     += delta;
    dec->delta_prev  = delta;
    *out_ts = dec->t_prev;
    return true;
}

/* ════════════════════════════════════════════════════════════════════════
 *  Value encoding/decoding
 * ════════════════════════════════════════════════════════════════════════ */

static gorilla_status_t encode_value(gorilla_encoder_t *enc, double value)
{
    uint64_t cur;
    memcpy(&cur, &value, 8);

    if (enc->count == 0) {
        gorilla_status_t rc = bw_write(&enc->bw, cur, 64);
        enc->v_prev = cur;
        return rc;
    }

    uint64_t xor_val = cur ^ enc->v_prev;
    int leading  = clz64(xor_val);
    int trailing = ctz64(xor_val);

    return encode_value_precomp(enc, cur, xor_val, leading, trailing);
}

static bool decode_value(gorilla_decoder_t *dec, double *out_val)
{
    if (dec->count == 0) {
        uint64_t raw;
        if (!br_read(&dec->br, 64, &raw))
            return false;
        dec->v_prev = raw;
        memcpy(out_val, &raw, 8);
        return true;
    }

    int bit;
    if (!br_read_bit(&dec->br, &bit))
        return false;

    if (bit == 0) {
        memcpy(out_val, &dec->v_prev, 8);
        return true;
    }

    if (!br_read_bit(&dec->br, &bit))
        return false;

    uint64_t xor_val;

    if (bit == 0) {
        int center = 64 - dec->leading_zeros - dec->trailing_zeros;
        uint64_t raw;
        if (!br_read(&dec->br, center, &raw))
            return false;
        xor_val = raw << dec->trailing_zeros;
    } else {
        uint64_t lead_raw, center_raw;
        if (!br_read(&dec->br, 5, &lead_raw))
            return false;
        if (!br_read(&dec->br, 6, &center_raw))
            return false;

        int leading  = (int)lead_raw;
        int center   = (int)center_raw;
        if (center == 0) center = 64;
        int trailing = 64 - leading - center;

        uint64_t raw;
        if (!br_read(&dec->br, center, &raw))
            return false;
        xor_val = raw << trailing;

        dec->leading_zeros  = (uint8_t)leading;
        dec->trailing_zeros = (uint8_t)trailing;
    }

    dec->v_prev ^= xor_val;
    memcpy(out_val, &dec->v_prev, 8);
    return true;
}

/* ════════════════════════════════════════════════════════════════════════
 *  AVX-512 batch precomputation
 *
 *  Computes XOR values, leading/trailing zero counts, timestamp deltas,
 *  and delta-of-deltas for groups of 8 points simultaneously using
 *  AVX-512F and AVX-512CD instructions.
 * ════════════════════════════════════════════════════════════════════════ */

#if GORILLA_AVX512

/*
 * Compute XOR of 8 consecutive value pairs: xor[i] = cur[i] ^ prev[i]
 */
static inline __m512i avx512_xor_8(const uint64_t *cur, const uint64_t *prev)
{
    __m512i vc = _mm512_loadu_si512((const __m512i *)cur);
    __m512i vp = _mm512_loadu_si512((const __m512i *)prev);
    return _mm512_xor_si512(vc, vp);
}

/*
 * Compute trailing zero counts for 8 uint64_t values via AVX-512CD.
 * tzcnt(x) = 63 - lzcnt(x & -x) for x != 0, 64 for x == 0.
 */
static inline __m512i avx512_tzcnt_8(__m512i v)
{
    __m512i neg  = _mm512_sub_epi64(_mm512_setzero_si512(), v);
    __m512i low  = _mm512_and_si512(v, neg);           /* isolate lowest bit */
    __m512i lzc  = _mm512_lzcnt_epi64(low);
    __m512i c63  = _mm512_set1_epi64(63);
    __m512i tz   = _mm512_sub_epi64(c63, lzc);         /* 63 - lzcnt(low) */

    /* Fix zero inputs: lzcnt(0)=64 → tz=-1, should be 64 */
    __mmask8 zero_mask = _mm512_cmpeq_epi64_mask(v, _mm512_setzero_si512());
    return _mm512_mask_mov_epi64(tz, zero_mask, _mm512_set1_epi64(64));
}

/*
 * Compute timestamp deltas for 8 points.
 * delta[i] = ts[i] - prev, where prev is [prev_ts, ts[0]..ts[6]].
 */
static inline void avx512_deltas_8(const int64_t *ts, int64_t prev_ts,
                                   int64_t *deltas)
{
    int64_t prev_arr[8] __attribute__((aligned(64)));
    prev_arr[0] = prev_ts;
    memcpy(prev_arr + 1, ts, 7 * sizeof(int64_t));

    __m512i vts   = _mm512_loadu_si512((const __m512i *)ts);
    __m512i vprev = _mm512_load_si512((const __m512i *)prev_arr);
    __m512i vd    = _mm512_sub_epi64(vts, vprev);
    _mm512_storeu_si512((__m512i *)deltas, vd);
}

/*
 * Compute delta-of-deltas for 8 deltas.
 * dod[i] = delta[i] - prev, where prev is [prev_delta, delta[0]..delta[6]].
 */
static inline void avx512_dods_8(const int64_t *deltas, int64_t prev_delta,
                                 int64_t *dods)
{
    int64_t prev_arr[8] __attribute__((aligned(64)));
    prev_arr[0] = prev_delta;
    memcpy(prev_arr + 1, deltas, 7 * sizeof(int64_t));

    __m512i vd    = _mm512_loadu_si512((const __m512i *)deltas);
    __m512i vprev = _mm512_load_si512((const __m512i *)prev_arr);
    __m512i vdod  = _mm512_sub_epi64(vd, vprev);
    _mm512_storeu_si512((__m512i *)dods, vdod);
}

/*
 * Batch precompute XOR metadata for 8 value pairs.
 * Computes XOR values, leading zeros (via lzcnt), and trailing zeros
 * simultaneously using AVX-512CD.
 */
static inline void avx512_precomp_values_8(const uint64_t *cur,
                                           const uint64_t *prev,
                                           uint64_t *xors,
                                           int *leading,
                                           int *trailing)
{
    __m512i vxor = avx512_xor_8(cur, prev);
    _mm512_storeu_si512((__m512i *)xors, vxor);

    __m512i vlz = _mm512_lzcnt_epi64(vxor);
    __m512i vtz = avx512_tzcnt_8(vxor);

    int64_t lz_arr[8], tz_arr[8];
    _mm512_storeu_si512((__m512i *)lz_arr, vlz);
    _mm512_storeu_si512((__m512i *)tz_arr, vtz);

    for (int i = 0; i < 8; i++) {
        leading[i]  = (int)lz_arr[i];
        trailing[i] = (int)tz_arr[i];
    }
}

#endif /* GORILLA_AVX512 */

/* ════════════════════════════════════════════════════════════════════════
 *  Public encoder API
 * ════════════════════════════════════════════════════════════════════════ */

gorilla_status_t gorilla_encoder_init(gorilla_encoder_t *enc,
                                      uint8_t *buf, size_t buf_size,
                                      int64_t first_timestamp)
{
    if (!enc || !buf)
        return GORILLA_ERR_NULL;

    memset(enc, 0, sizeof(*enc));
    bw_init(&enc->bw, buf, buf_size);

    enc->t0       = first_timestamp;
    enc->t_prev   = first_timestamp;
    enc->finished = false;

    return bw_write(&enc->bw, (uint64_t)first_timestamp, 64);
}

gorilla_status_t gorilla_encoder_add(gorilla_encoder_t *enc,
                                     int64_t timestamp,
                                     double value)
{
    if (!enc)
        return GORILLA_ERR_NULL;
    if (enc->finished)
        return GORILLA_ERR_FINISHED;

    gorilla_status_t rc;

    rc = encode_timestamp(enc, timestamp);
    if (rc != GORILLA_OK) return rc;

    rc = encode_value(enc, value);
    if (rc != GORILLA_OK) return rc;

    enc->count++;
    return GORILLA_OK;
}

/* ── Batch encoder ─────────────────────────────────────────────────── */

gorilla_status_t gorilla_encoder_add_batch(gorilla_encoder_t *enc,
                                           const int64_t *timestamps,
                                           const double *values,
                                           int count)
{
    if (!enc || (!timestamps && count > 0) || (!values && count > 0))
        return GORILLA_ERR_NULL;
    if (enc->finished)
        return GORILLA_ERR_FINISHED;
    if (count <= 0)
        return GORILLA_OK;

    gorilla_status_t rc;

    /* Handle the very first point (raw 64-bit delta + raw 64-bit value) */
    int start = 0;
    if (enc->count == 0) {
        rc = gorilla_encoder_add(enc, timestamps[0], values[0]);
        if (rc != GORILLA_OK) return rc;
        start = 1;
    }

    const uint64_t *val_bits = (const uint64_t *)(const void *)values;

#if GORILLA_AVX512
    /*
     * AVX-512 fast path: process 8 points at a time.
     *
     * Phase 1 (scalar): compute XOR values sequentially (each depends on
     *         the previous value, so this is inherently serial).
     * Phase 2 (AVX-512): batch-compute leading and trailing zero counts
     *         for all 8 XOR values using _mm512_lzcnt_epi64 (AVX-512CD).
     * Phase 3 (scalar): encode using precomputed lz/tz, avoiding per-point
     *         clz64()/ctz64() calls.
     *
     * Timestamp deltas and DODs are computed inline (cheap scalar subtract).
     */
    int i = start;

    for (; i + 8 <= count; i += 8) {
        /* Phase 1: sequential XOR precomputation */
        uint64_t xors[8] __attribute__((aligned(64)));
        uint64_t prev_v = enc->v_prev;
        for (int j = 0; j < 8; j++) {
            xors[j] = val_bits[i + j] ^ prev_v;
            prev_v = val_bits[i + j];
        }

        /* Phase 2: AVX-512 batch lzcnt + tzcnt */
        __m512i vxor = _mm512_load_si512((const __m512i *)xors);
        __m512i vlz  = _mm512_lzcnt_epi64(vxor);
        __m512i vtz  = avx512_tzcnt_8(vxor);

        int64_t lz_arr[8], tz_arr[8];
        _mm512_storeu_si512((__m512i *)lz_arr, vlz);
        _mm512_storeu_si512((__m512i *)tz_arr, vtz);

        /* Phase 3: encode with precomputed metadata */
        for (int j = 0; j < 8; j++) {
            /* Timestamp: inline delta-of-delta */
            int64_t delta = timestamps[i + j] - enc->t_prev;
            int64_t dod   = delta - enc->delta_prev;
            rc = encode_timestamp_dod(enc, timestamps[i + j], delta, dod);
            if (rc != GORILLA_OK) return rc;

            /* Value: use precomputed XOR/lz/tz */
            rc = encode_value_precomp(enc, val_bits[i + j],
                                      xors[j], (int)lz_arr[j], (int)tz_arr[j]);
            if (rc != GORILLA_OK) return rc;

            enc->count++;
        }
    }

    /* Handle remaining points (< 8) scalar */
    for (; i < count; i++) {
        rc = gorilla_encoder_add(enc, timestamps[i], values[i]);
        if (rc != GORILLA_OK) return rc;
    }

#else
    /* Scalar fallback */
    for (int i = start; i < count; i++) {
        rc = gorilla_encoder_add(enc, timestamps[i], values[i]);
        if (rc != GORILLA_OK) return rc;
    }
#endif

    return GORILLA_OK;
}

gorilla_status_t gorilla_encoder_finish(gorilla_encoder_t *enc,
                                        size_t *out_bits)
{
    if (!enc)
        return GORILLA_ERR_NULL;
    if (enc->finished)
        return GORILLA_ERR_FINISHED;

    /* End-of-stream marker: '1111' prefix + 32 bits of 0xFFFFFFFF */
    gorilla_status_t rc;
    rc = bw_write(&enc->bw, 0x0F, 4);
    if (rc == GORILLA_OK)
        rc = bw_write(&enc->bw, 0xFFFFFFFF, 32);

    enc->finished = true;

    if (out_bits)
        *out_bits = enc->bw.pos;

    return rc;
}

uint32_t gorilla_encoder_count(const gorilla_encoder_t *enc)
{
    return enc ? enc->count : 0;
}

size_t gorilla_encoder_bits(const gorilla_encoder_t *enc)
{
    return enc ? enc->bw.pos : 0;
}

/* ════════════════════════════════════════════════════════════════════════
 *  Public decoder API
 * ════════════════════════════════════════════════════════════════════════ */

gorilla_status_t gorilla_decoder_init(gorilla_decoder_t *dec,
                                      const uint8_t *buf, size_t len_bits)
{
    if (!dec || !buf)
        return GORILLA_ERR_NULL;

    memset(dec, 0, sizeof(*dec));
    br_init(&dec->br, buf, len_bits);

    /* Read header timestamp */
    uint64_t raw;
    if (!br_read(&dec->br, 64, &raw))
        return GORILLA_ERR_CORRUPT;

    dec->t_prev     = (int64_t)raw;
    dec->first_read = true;
    dec->finished   = false;
    return GORILLA_OK;
}

bool gorilla_decoder_next(gorilla_decoder_t *dec,
                          int64_t *out_ts, double *out_val)
{
    if (!dec || dec->finished)
        return false;

    /* Save reader state for potential rollback on EOS */
    gorilla_br_t saved_br = dec->br;
    int64_t saved_t = dec->t_prev;
    int64_t saved_d = dec->delta_prev;

    int64_t ts;
    if (!decode_timestamp(dec, &ts)) {
        dec->finished = true;
        return false;
    }

    /* Check EOS sentinel for non-first points */
    if (dec->count > 0) {
        size_t bits_consumed = dec->br.pos - saved_br.pos;
        if (bits_consumed == 36) {
            gorilla_br_t check = saved_br;
            uint64_t prefix, payload;
            if (br_read(&check, 4, &prefix) && prefix == 0x0F &&
                br_read(&check, 32, &payload) && payload == 0xFFFFFFFF) {
                dec->finished   = true;
                dec->t_prev     = saved_t;
                dec->delta_prev = saved_d;
                return false;
            }
        }
    }

    double val;
    if (!decode_value(dec, &val)) {
        dec->finished = true;
        return false;
    }

    dec->count++;
    if (out_ts)  *out_ts  = ts;
    if (out_val) *out_val = val;
    return true;
}

gorilla_status_t gorilla_decoder_read_all(gorilla_decoder_t *dec,
                                          int64_t *out_ts, double *out_vals,
                                          int max_count, int *out_count)
{
    if (!dec || !out_ts || !out_vals || !out_count)
        return GORILLA_ERR_NULL;

    int n = 0;
    while (n < max_count && gorilla_decoder_next(dec, &out_ts[n], &out_vals[n]))
        n++;

    *out_count = n;
    return GORILLA_OK;
}

uint32_t gorilla_decoder_count(const gorilla_decoder_t *dec)
{
    return dec ? dec->count : 0;
}

/* ════════════════════════════════════════════════════════════════════════
 *  Utility
 * ════════════════════════════════════════════════════════════════════════ */

const char *gorilla_strerror(gorilla_status_t status)
{
    switch (status) {
    case GORILLA_OK:           return "success";
    case GORILLA_ERR_NULL:     return "NULL pointer argument";
    case GORILLA_ERR_OVERFLOW: return "output buffer overflow";
    case GORILLA_ERR_CORRUPT:  return "corrupt or truncated stream";
    case GORILLA_ERR_FINISHED: return "encoder/decoder already finished";
    default:                   return "unknown error";
    }
}