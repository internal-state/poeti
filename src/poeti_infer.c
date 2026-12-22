/*
 * poeti_infer.c - Zero-dependency C inference engine for Poeti (600,480-param Transformer).
 * Loads `poeti_f16.bin` (FP16 weights unpacked to float32 in RAM, ~2.4 MB)
 * and runs KV-cached causal decoding at >1,000 tokens/sec on CPU.
 */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t vocab_size;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t max_seq_len;
    float rope_theta;

    /* Weights (float32 unpacked from fp16) */
    float *tok_emb;   /* [vocab_size, d_model] */
    float *norm1;     /* [n_layer, d_model] */
    float *wq;        /* [n_layer, d_model, d_model] */
    float *wk;        /* [n_layer, d_model, d_model] */
    float *wv;        /* [n_layer, d_model, d_model] */
    float *wo;        /* [n_layer, d_model, d_model] */
    float *norm2;     /* [n_layer, d_model] */
    float *w_gate;    /* [n_layer, d_ff, d_model] */
    float *w_up;      /* [n_layer, d_ff, d_model] */
    float *w_down;    /* [n_layer, d_model, d_ff] */
    float *norm_f;    /* [d_model] */

    /* KV cache: [n_layer, max_seq_len, d_model] */
    float *key_cache;
    float *val_cache;

    /* Scratch buffers */
    float *x;
    float *xb;
    float *xb2;
    float *q;
    float *att;
    float *hb;
    float *hb2;
    float *logits;
} PoetiCtx;

void poeti_free(PoetiCtx *c);

static int mul_size_ok(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int mul3_size_ok(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0;
    if (!mul_size_ok(a, b, &ab)) return 0;
    return mul_size_ok(ab, c, out);
}

static int add_size_ok(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return 0;
    *out = a + b;
    return 1;
}

static float *alloc_f32(size_t count) {
    size_t bytes = 0;
    if (count == 0 || !mul_size_ok(count, sizeof(float), &bytes)) return NULL;
    return (float *)malloc(bytes);
}

static float *calloc_f32(size_t count) {
    if (count == 0 || count > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)calloc(count, sizeof(float));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            /* subnormal */
            float v = ldexpf((float)frac, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int read_f16_array(FILE *f, float *dst, size_t n) {
    if (!f || !dst || n == 0 || n > SIZE_MAX / sizeof(uint16_t)) return -1;
    uint16_t *tmp = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!tmp) return -1;
    if (fread(tmp, sizeof(uint16_t), n, f) != n) {
        free(tmp);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        dst[i] = f16_to_f32(tmp[i]);
    }
    free(tmp);
    return 0;
}

PoetiCtx *poeti_load(const char *path) {
    if (!path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    char magic[4];
    uint32_t hdr[8];
    float rope_theta = 10000.0f;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "POET", 4) != 0) {
        fclose(f);
        return NULL;
    }
    if (fread(hdr, sizeof(uint32_t), 8, f) != 8 || fread(&rope_theta, sizeof(float), 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    /* version == 1, quant == 16 (FP16) */
    if (hdr[0] != 1 || hdr[1] != 16) {
        fclose(f);
        return NULL;
    }

    uint32_t V32 = hdr[2];
    uint32_t L32 = hdr[3];
    uint32_t H32 = hdr[4];
    uint32_t D32 = hdr[5];
    uint32_t F32 = hdr[6];
    uint32_t T32 = hdr[7];

    /* Strict architecture validation (prevents div-by-zero, odd head_dim RoPE OOB, or absurd allocs) */
    if (V32 < 1 || V32 > 262144 ||
        L32 < 1 || L32 > 256 ||
        H32 < 1 || H32 > 256 ||
        D32 < 2 || D32 > 16384 ||
        F32 < 1 || F32 > 65536 ||
        T32 < 1 || T32 > 32768 ||
        (D32 % H32) != 0 ||
        ((D32 / H32) % 2) != 0 ||
        !isfinite(rope_theta) || rope_theta <= 0.0f) {
        fclose(f);
        return NULL;
    }

    size_t V = V32, L = L32, H = H32, D = D32, F = F32, T = T32;
    size_t vd = 0, ld = 0, dd = 0, ldd = 0, fd = 0, lfd = 0, ltd = 0, ht = 0;
    if (!mul_size_ok(V, D, &vd) ||
        !mul_size_ok(L, D, &ld) ||
        !mul_size_ok(D, D, &dd) ||
        !mul_size_ok(L, dd, &ldd) ||
        !mul_size_ok(F, D, &fd) ||
        !mul_size_ok(L, fd, &lfd) ||
        !mul3_size_ok(L, T, D, &ltd) ||
        !mul_size_ok(H, T, &ht)) {
        fclose(f);
        return NULL;
    }

    /* Verify exact binary file size before allocating buffers */
    size_t per_layer = 0, layers_total = 0, expected_elems = 0, expected_bytes = 0;
    size_t dd4 = 0, fd3 = 0, d2 = 0;
    if (!mul_size_ok(dd, 4, &dd4) ||
        !mul_size_ok(fd, 3, &fd3) ||
        !mul_size_ok(D, 2, &d2) ||
        !add_size_ok(d2, dd4, &per_layer) ||
        !add_size_ok(per_layer, fd3, &per_layer) ||
        !mul_size_ok(L, per_layer, &layers_total) ||
        !add_size_ok(vd, layers_total, &expected_elems) ||
        !add_size_ok(expected_elems, D, &expected_elems) ||
        !mul_size_ok(expected_elems, sizeof(uint16_t), &expected_bytes) ||
        !add_size_ok(expected_bytes, 40, &expected_bytes)) {
        fclose(f);
        return NULL;
    }

    if (fseek(f, 0, SEEK_END) == 0) {
        long fsz = ftell(f);
        if (fsz < 0 || (size_t)fsz != expected_bytes) {
            fclose(f);
            return NULL;
        }
        if (fseek(f, 40, SEEK_SET) != 0) {
            fclose(f);
            return NULL;
        }
    }

    PoetiCtx *c = (PoetiCtx *)calloc(1, sizeof(PoetiCtx));
    if (!c) {
        fclose(f);
        return NULL;
    }
    c->vocab_size  = V32;
    c->n_layer     = L32;
    c->n_head      = H32;
    c->d_model     = D32;
    c->d_ff        = F32;
    c->max_seq_len = T32;
    c->rope_theta  = rope_theta;

    c->tok_emb   = alloc_f32(vd);
    c->norm1     = alloc_f32(ld);
    c->wq        = alloc_f32(ldd);
    c->wk        = alloc_f32(ldd);
    c->wv        = alloc_f32(ldd);
    c->wo        = alloc_f32(ldd);
    c->norm2     = alloc_f32(ld);
    c->w_gate    = alloc_f32(lfd);
    c->w_up      = alloc_f32(lfd);
    c->w_down    = alloc_f32(lfd);
    c->norm_f    = alloc_f32(D);

    c->key_cache = calloc_f32(ltd);
    c->val_cache = calloc_f32(ltd);

    c->x      = alloc_f32(D);
    c->xb     = alloc_f32(D);
    c->xb2    = alloc_f32(D);
    c->q      = alloc_f32(D);
    c->att    = alloc_f32(ht);
    c->hb     = alloc_f32(F);
    c->hb2    = alloc_f32(F);
    c->logits = alloc_f32(V);

    if (!c->tok_emb || !c->norm1 || !c->wq || !c->wk || !c->wv || !c->wo ||
        !c->norm2 || !c->w_gate || !c->w_up || !c->w_down || !c->norm_f ||
        !c->key_cache || !c->val_cache || !c->x || !c->xb || !c->xb2 ||
        !c->q || !c->att || !c->hb || !c->hb2 || !c->logits) {
        fclose(f);
        poeti_free(c);
        return NULL;
    }

    int err = 0;
    err |= read_f16_array(f, c->tok_emb, vd);
    for (size_t l = 0; l < L && !err; l++) {
        err |= read_f16_array(f, c->norm1 + l * D, D);
        err |= read_f16_array(f, c->wq + l * dd, dd);
        err |= read_f16_array(f, c->wk + l * dd, dd);
        err |= read_f16_array(f, c->wv + l * dd, dd);
        err |= read_f16_array(f, c->wo + l * dd, dd);
        err |= read_f16_array(f, c->norm2 + l * D, D);
        err |= read_f16_array(f, c->w_gate + l * fd, fd);
        err |= read_f16_array(f, c->w_up + l * fd, fd);
        err |= read_f16_array(f, c->w_down + l * fd, fd);
    }
    if (!err) {
        err |= read_f16_array(f, c->norm_f, D);
    }
    fclose(f);

    if (err) {
        poeti_free(c);
        return NULL;
    }
    return c;
}

void poeti_free(PoetiCtx *c) {
    if (!c) return;
    free(c->tok_emb); free(c->norm1); free(c->wq); free(c->wk); free(c->wv); free(c->wo);
    free(c->norm2); free(c->w_gate); free(c->w_up); free(c->w_down); free(c->norm_f);
    free(c->key_cache); free(c->val_cache);
    free(c->x); free(c->xb); free(c->xb2); free(c->q); free(c->att);
    free(c->hb); free(c->hb2); free(c->logits);
    free(c);
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * ss * w[i];
}

static void matmul(float *out, const float *x, const float *w, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; r++) {
        const float *wr = w + (size_t)r * cols;
        float acc = 0.0f;
        for (uint32_t j = 0; j < cols; j++) {
            acc += wr[j] * x[j];
        }
        out[r] = acc;
    }
}

static void softmax(float *x, uint32_t n) {
    float maxv = x[0];
    for (uint32_t i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxv);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

float *poeti_forward(PoetiCtx *c, uint32_t token, uint32_t pos) {
    if (!c) return NULL;
    uint32_t D = c->d_model;
    uint32_t F = c->d_ff;
    uint32_t H = c->n_head;
    uint32_t HD = D / H;
    uint32_t T = c->max_seq_len;

    if (token >= c->vocab_size || pos >= T) return NULL;
    memcpy(c->x, c->tok_emb + (size_t)token * D, D * sizeof(float));

    for (uint32_t l = 0; l < c->n_layer; l++) {
        rmsnorm(c->xb, c->x, c->norm1 + (size_t)l * D, D);

        size_t loff = (size_t)l * T * D;
        float *k_pos = c->key_cache + loff + (size_t)pos * D;
        float *v_pos = c->val_cache + loff + (size_t)pos * D;

        matmul(c->q, c->xb, c->wq + (size_t)l * D * D, D, D);
        matmul(k_pos, c->xb, c->wk + (size_t)l * D * D, D, D);
        matmul(v_pos, c->xb, c->wv + (size_t)l * D * D, D, D);

        /* RoPE on Q and K */
        for (uint32_t h = 0; h < H; h++) {
            float *qh = c->q + (size_t)h * HD;
            float *kh = k_pos + (size_t)h * HD;
            for (uint32_t i = 0; i + 1 < HD; i += 2) {
                float freq = (float)pos / powf(c->rope_theta, (float)i / (float)HD);
                float fcr = cosf(freq);
                float fci = sinf(freq);
                float q0 = qh[i], q1 = qh[i + 1];
                qh[i]     = q0 * fcr - q1 * fci;
                qh[i + 1] = q0 * fci + q1 * fcr;
                float k0 = kh[i], k1 = kh[i + 1];
                kh[i]     = k0 * fcr - k1 * fci;
                kh[i + 1] = k0 * fci + k1 * fcr;
            }
        }

        /* Multi-head causal attention */
        float inv_sqrt = 1.0f / sqrtf((float)HD);
        for (uint32_t h = 0; h < H; h++) {
            float *qh = c->q + (size_t)h * HD;
            float *att = c->att + (size_t)h * T;
            for (uint32_t t = 0; t <= pos; t++) {
                const float *kh = c->key_cache + loff + (size_t)t * D + (size_t)h * HD;
                float score = 0.0f;
                for (uint32_t i = 0; i < HD; i++) score += qh[i] * kh[i];
                att[t] = score * inv_sqrt;
            }
            softmax(att, pos + 1);
            float *out_h = c->xb + (size_t)h * HD;
            memset(out_h, 0, HD * sizeof(float));
            for (uint32_t t = 0; t <= pos; t++) {
                const float *vh = c->val_cache + loff + (size_t)t * D + (size_t)h * HD;
                float a = att[t];
                for (uint32_t i = 0; i < HD; i++) out_h[i] += a * vh[i];
            }
        }

        matmul(c->xb2, c->xb, c->wo + (size_t)l * D * D, D, D);
        for (uint32_t i = 0; i < D; i++) c->x[i] += c->xb2[i];

        /* SwiGLU FFN */
        rmsnorm(c->xb, c->x, c->norm2 + (size_t)l * D, D);
        matmul(c->hb, c->xb, c->w_gate + (size_t)l * F * D, F, D);
        matmul(c->hb2, c->xb, c->w_up + (size_t)l * F * D, F, D);
        for (uint32_t i = 0; i < F; i++) {
            float g = c->hb[i];
            float silu = g / (1.0f + expf(-g));
            c->hb[i] = silu * c->hb2[i];
        }
        matmul(c->xb, c->hb, c->w_down + (size_t)l * D * F, D, F);
        for (uint32_t i = 0; i < D; i++) c->x[i] += c->xb[i];
    }

    rmsnorm(c->xb, c->x, c->norm_f, D);
    matmul(c->logits, c->xb, c->tok_emb, c->vocab_size, D);
    return c->logits;
}

uint32_t poeti_vocab_size(PoetiCtx *c) { return c ? c->vocab_size : 0; }
uint32_t poeti_max_seq_len(PoetiCtx *c) { return c ? c->max_seq_len : 0; }
