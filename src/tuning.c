/* tuning.c - process-global algorithm switches used by the benchmark harness.
 *
 * Deliberately not thread-local: a plan reads these once at creation time and
 * a fastchi2() call reads the defer switch once at entry, so a setter racing
 * with a running call can only change which variant the *next* call uses.
 * Plain int stores are atomic enough for that contract.
 */

#include <float.h>
#include <math.h>
#include <nanofft.h>
#include <stdatomic.h>
#include <stdint.h>
#include <tls_internal.h>
#include <tls_tuning.h>

#ifndef NANOFFT_FFT_FUSE_MAX
#    define NANOFFT_FFT_FUSE_MAX 4
#endif

#if defined(_MSC_VER)
#    define TLS_THREAD_LOCAL __declspec(thread)
#else
#    define TLS_THREAD_LOCAL _Thread_local
#endif

static atomic_int tuning_fft_fuse = TLS_TUNING_FFT_FUSE_DEFAULT;
static atomic_int tuning_fft_bfuse = TLS_TUNING_FFT_FUSE_DEFAULT;
static atomic_int tuning_fft_order = TLS_FFT_ORDER_END;
static atomic_int tuning_cobravo = TLS_TUNING_COBRAVO_DEFAULT;
static atomic_int tuning_defer = TLS_TUNING_DEFER_DEFAULT;
static atomic_int tuning_ihs_deconv = TLS_IHS_DECONV_POST;
static atomic_int tuning_permute = TLS_PERMUTE_AUTO;
static atomic_int tuning_spread = TLS_SPREAD_AUTO;
static atomic_int tuning_vectorize = TLS_VEC_AUTO;
static TLS_THREAD_LOCAL unsigned long long tuning_work_bytes = 0;

int tls_tuning_fft_fuse(void) { return atomic_load_explicit(&tuning_fft_fuse, memory_order_relaxed); }

void tls_tuning_set_fft_fuse(int fuse) {
    if (fuse < 0) fuse = TLS_TUNING_FFT_FUSE_AUTO;
    if (fuse > NANOFFT_FFT_FUSE_MAX) fuse = NANOFFT_FFT_FUSE_MAX;
    atomic_store_explicit(&tuning_fft_fuse, fuse, memory_order_relaxed);
}

int tls_tuning_fft_bfuse(void) { return atomic_load_explicit(&tuning_fft_bfuse, memory_order_relaxed); }

void tls_tuning_set_fft_bfuse(int fuse) {
    if (fuse < 0) fuse = TLS_TUNING_FFT_FUSE_AUTO;
    if (fuse > NANOFFT_FFT_FUSE_MAX) fuse = NANOFFT_FFT_FUSE_MAX;
    atomic_store_explicit(&tuning_fft_bfuse, fuse, memory_order_relaxed);
}

int tls_tuning_fft_order(void) { return atomic_load_explicit(&tuning_fft_order, memory_order_relaxed); }

void tls_tuning_set_fft_order(int order) {
    atomic_store_explicit(&tuning_fft_order, (order == TLS_FFT_ORDER_FRONT) ? TLS_FFT_ORDER_FRONT : TLS_FFT_ORDER_END, memory_order_relaxed);
}

int tls_tuning_cobravo(void) { return atomic_load_explicit(&tuning_cobravo, memory_order_relaxed); }

void tls_tuning_set_cobravo(int on) { atomic_store_explicit(&tuning_cobravo, on ? 1 : 0, memory_order_relaxed); }

int tls_tuning_defer(void) { return atomic_load_explicit(&tuning_defer, memory_order_relaxed); }

void tls_tuning_set_defer(int on) { atomic_store_explicit(&tuning_defer, on ? 1 : 0, memory_order_relaxed); }

int tls_tuning_ihs_deconv(void) { return atomic_load_explicit(&tuning_ihs_deconv, memory_order_relaxed); }

void tls_tuning_set_ihs_deconv(int mode) {
    atomic_store_explicit(&tuning_ihs_deconv, (mode == TLS_IHS_DECONV_PRE) ? TLS_IHS_DECONV_PRE : TLS_IHS_DECONV_POST, memory_order_relaxed);
}

int tls_tuning_permute(void) { return atomic_load_explicit(&tuning_permute, memory_order_relaxed); }

void tls_tuning_set_permute(int mode) {
    if (mode < TLS_PERMUTE_AUTO) mode = TLS_PERMUTE_AUTO;
    if (mode > TLS_PERMUTE_COBRAVO) mode = TLS_PERMUTE_COBRAVO;
    atomic_store_explicit(&tuning_permute, mode, memory_order_relaxed);
}

int tls_tuning_spread(void) { return atomic_load_explicit(&tuning_spread, memory_order_relaxed); }

void tls_tuning_set_spread(int mode) {
    if (mode < TLS_SPREAD_AUTO) mode = TLS_SPREAD_AUTO;
    if (mode > TLS_SPREAD_PIECEWISE) mode = TLS_SPREAD_PIECEWISE;
    atomic_store_explicit(&tuning_spread, mode, memory_order_relaxed);
}

int tls_tuning_vectorize(void) { return atomic_load_explicit(&tuning_vectorize, memory_order_relaxed); }

void tls_tuning_set_vectorize(int mode) {
    if (mode < TLS_VEC_AUTO) mode = TLS_VEC_AUTO;
    if (mode > TLS_VEC_BREADTH) mode = TLS_VEC_BREADTH;
    atomic_store_explicit(&tuning_vectorize, mode, memory_order_relaxed);
}

unsigned long long tls_tuning_work_bytes(void) { return tuning_work_bytes; }

/* Internal: chi2per reports the size of the work arrays it just allocated. */
void tls_tuning_report_work_bytes(unsigned long long bytes) { tuning_work_bytes = bytes; }

/* --------------------------------------------------------------------------
 * Precision-independent bit-reversal & PSWF monomial tables (compiled once)
 * -------------------------------------------------------------------------- */

int tls_cobravo_gather_idx[TLS_COBRAVO_IDX_LEN] __attribute__((aligned(64)));
uint16_t tls_bcobra_rev_idx[TLS_BCOBRA_IDX_LEN] __attribute__((aligned(64)));

static inline uint32_t tuning_reverse_bits(uint32_t x, uint32_t bits) {
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < bits; ++i) {
        r = (r << 1u) | (x & 1u);
        x >>= 1u;
    }
    return r;
}

__attribute__((constructor)) static void tls_build_rev_idx_tables(void) {
    const uint32_t w4_len = 1u << 8;
    const uint32_t w5_len = 1u << 10;
    const uint32_t w6_len = 1u << 12;
    for (uint32_t i = 0u; i < w4_len; ++i) tls_cobravo_gather_idx[i] = (int)tuning_reverse_bits(i, 8u);
    for (uint32_t i = 0u; i < w5_len; ++i) tls_cobravo_gather_idx[w4_len + i] = (int)tuning_reverse_bits(i, 10u);
    for (uint32_t i = 0u; i < w6_len; ++i) tls_cobravo_gather_idx[w4_len + w5_len + i] = (int)tuning_reverse_bits(i, 12u);

    const uint32_t bw3_len = 1u << 6;
    const uint32_t bw4_len = 1u << 8;
    for (uint32_t i = 0u; i < bw3_len; ++i) tls_bcobra_rev_idx[i] = (uint16_t)tuning_reverse_bits(i, 6u);
    for (uint32_t i = 0u; i < bw4_len; ++i) tls_bcobra_rev_idx[bw3_len + i] = (uint16_t)tuning_reverse_bits(i, 8u);
}

enum { TLS_PSWF_PROL_MAX_M = 160, TLS_PSWF_PPOLY_MAX_NC = 16, TLS_PSWF_MAX_W = 36 };

static inline double tls_hypot2_safe(double a, double b) {
    double aa = fabs(a);
    double bb = fabs(b);
    if (aa < bb) {
        double tmp = aa;
        aa = bb;
        bb = tmp;
    }
    if (aa == 0.0) return 0.0;
    double r = bb / aa;
    return aa * sqrt(1.0 + r * r);
}

static int tls_prol_tql1(int m, double *d, double *e) {
    e[m - 1] = 0.0;
    for (int l = 0; l < m; ++l) {
        int iter = 0;
        for (;;) {
            int k = l;
            while (k < m - 1) {
                double dd = fabs(d[k]) + fabs(d[k + 1]);
                if (fabs(e[k]) <= DBL_EPSILON * dd) break;
                ++k;
            }
            if (k == l) break;
            if (++iter > 40) return 0;

            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = tls_hypot2_safe(g, 1.0);
            double shift = (g >= 0.0) ? (g + r) : (g - r);
            g = d[k] - d[l] + e[l] / shift;

            double s = 1.0;
            double c = 1.0;
            double p = 0.0;
            int broken = 0;
            for (int i = k - 1; i >= l; --i) {
                double f = s * e[i];
                double b = c * e[i];
                r = tls_hypot2_safe(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[k] = 0.0;
                    broken = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if (!broken) {
                d[l] -= p;
                e[l] = g;
                e[k] = 0.0;
            }
        }
    }
    return 1;
}

typedef struct {
    int n_terms;
    double leg_c[TLS_PSWF_PROL_MAX_M];
    double rec_a[TLS_PSWF_PROL_MAX_M];
    double rec_b[TLS_PSWF_PROL_MAX_M];
    double rec_c[TLS_PSWF_PROL_MAX_M];
    double inv_val0;
} tls_pswf_leg_data;

static int tls_pswf_leg_init(tls_pswf_leg_data *out, double c) {
    static const int ns[20] = {48, 64, 80, 92, 106, 120, 130, 144, 156, 168, 178, 190, 202, 214, 224, 236, 248, 258, 268, 280};
    int n_full;
    if (c < 200.0) {
        int idx = (int)(c / 10.0);
        if (idx < 0) idx = 0;
        if (idx > 19) idx = 19;
        n_full = ns[idx];
    } else {
        n_full = (int)(c * 1.5);
    }
    int m = (n_full + 1) / 2;
    if (m < 24) m = 24;
    if (m > TLS_PSWF_PROL_MAX_M) m = TLS_PSWF_PROL_MAX_M;

    double diag[TLS_PSWF_PROL_MAX_M];
    double off[TLS_PSWF_PROL_MAX_M];
    double d_work[TLS_PSWF_PROL_MAX_M];
    double e_work[TLS_PSWF_PROL_MAX_M];

    double c2 = c * c;
    double max_entry = 0.0;
    for (int i = 0; i < m; ++i) {
        double k = 2.0 * (double)i;
        double beta0 = (i == 0) ? (1.0 / 3.0) : (((k + 1.0) * (k + 1.0) / (2.0 * k + 3.0) + k * k / (2.0 * k - 1.0)) / (2.0 * k + 1.0));
        diag[i] = k * (k + 1.0) + c2 * beta0;
        if (fabs(diag[i]) > max_entry) max_entry = fabs(diag[i]);
        if (i < m - 1) {
            double gamma0 = (k + 1.0) * (k + 2.0) / ((2.0 * k + 1.0) * (2.0 * k + 3.0));
            double scale = sqrt((k + 0.5) / (k + 2.5));
            off[i] = c2 * gamma0 * scale;
            if (fabs(off[i]) > max_entry) max_entry = fabs(off[i]);
        } else {
            off[i] = 0.0;
        }
        d_work[i] = diag[i];
        e_work[i] = off[i];
    }

    if (!tls_prol_tql1(m, d_work, e_work)) return 0;

    double lambda = d_work[0];
    for (int i = 1; i < m; ++i) {
        if (d_work[i] < lambda) lambda = d_work[i];
    }

    double u0[TLS_PSWF_PROL_MAX_M];
    double u1[TLS_PSWF_PROL_MAX_M];
    double u2[TLS_PSWF_PROL_MAX_M];
    double lfac[TLS_PSWF_PROL_MAX_M];
    unsigned char swap_row[TLS_PSWF_PROL_MAX_M];

    double sub_next = (m > 1) ? off[0] : 0.0;
    double cur0 = diag[0] - lambda;
    double cur1 = (m > 1) ? off[0] : 0.0;
    double piv_floor = (max_entry > 0.0 ? max_entry : 1.0) * 1e-30;

    for (int i = 0; i < m - 1; ++i) {
        double next0 = diag[i + 1] - lambda;
        double next1 = (i + 2 < m) ? off[i + 1] : 0.0;
        if (fabs(sub_next) > fabs(cur0)) {
            swap_row[i] = 1;
            u0[i] = sub_next;
            u1[i] = next0;
            u2[i] = next1;
            double fac = cur0 / u0[i];
            lfac[i] = fac;
            cur0 = cur1 - fac * u1[i];
            cur1 = -fac * u2[i];
        } else {
            swap_row[i] = 0;
            if (fabs(cur0) < piv_floor) cur0 = (cur0 >= 0.0) ? piv_floor : -piv_floor;
            u0[i] = cur0;
            u1[i] = cur1;
            u2[i] = 0.0;
            double fac = sub_next / u0[i];
            lfac[i] = fac;
            cur0 = next0 - fac * u1[i];
            cur1 = next1;
        }
        sub_next = (i + 2 < m) ? off[i + 1] : 0.0;
    }
    if (fabs(cur0) < piv_floor) cur0 = (cur0 >= 0.0) ? piv_floor : -piv_floor;
    u0[m - 1] = cur0;
    u1[m - 1] = 0.0;
    u2[m - 1] = 0.0;
    swap_row[m - 1] = 0;
    lfac[m - 1] = 0.0;

    double vec[TLS_PSWF_PROL_MAX_M];
    for (int i = 0; i < m; ++i) vec[i] = 1.0 / (double)(i + 1);

    for (int it = 0; it < 4; ++it) {
        for (int i = 0; i < m - 1; ++i) {
            if (swap_row[i]) {
                double tmp = vec[i];
                vec[i] = vec[i + 1];
                vec[i + 1] = tmp;
            }
            vec[i + 1] -= lfac[i] * vec[i];
        }
        vec[m - 1] /= u0[m - 1];
        if (m >= 2) vec[m - 2] = (vec[m - 2] - u1[m - 2] * vec[m - 1]) / u0[m - 2];
        for (int i = m - 3; i >= 0; --i) vec[i] = (vec[i] - u1[i] * vec[i + 1] - u2[i] * vec[i + 2]) / u0[i];

        double norm2 = 0.0;
        for (int i = 0; i < m; ++i) norm2 += vec[i] * vec[i];
        if (!(norm2 > 0.0)) return 0;
        double inv_norm = 1.0 / sqrt(norm2);
        for (int i = 0; i < m; ++i) vec[i] *= inv_norm;
    }

    double max_c = 0.0;
    for (int i = 0; i < m; ++i) {
        out->leg_c[i] = vec[i] * sqrt(2.0 * (double)i + 0.5);
        double ac = fabs(out->leg_c[i]);
        if (ac > max_c) max_c = ac;
    }
    if (!(max_c > 0.0)) return 0;

    int n_terms = m;
    double trim_tol = max_c * 1e-16;
    while (n_terms > 1 && fabs(out->leg_c[n_terms - 1]) <= trim_tol) --n_terms;
    out->n_terms = n_terms;

    for (int i = 1; i < n_terms - 1; ++i) {
        double n = 2.0 * (double)i;
        double denom_a = (n + 2.0) * (n + 1.0);
        double denom_bc = denom_a * (2.0 * n - 1.0);
        out->rec_a[i] = (2.0 * n + 3.0) * (2.0 * n + 1.0) / denom_a;
        out->rec_b[i] = -(2.0 * n + 1.0) * (2.0 * n * n + 2.0 * n - 1.0) / denom_bc;
        out->rec_c[i] = -n * (n - 1.0) * (2.0 * n + 3.0) / denom_bc;
    }

    out->inv_val0 = 1.0;
    double val0 = out->leg_c[0];
    if (n_terms > 1) {
        double p_prev = 1.0;
        double p_curr = -0.5;
        val0 += out->leg_c[1] * p_curr;
        for (int i = 1; i < n_terms - 1; ++i) {
            double p_next = out->rec_b[i] * p_curr + out->rec_c[i] * p_prev;
            val0 += out->leg_c[i + 1] * p_next;
            p_prev = p_curr;
            p_curr = p_next;
        }
    }
    if (fabs(val0) < 1e-30) return 0;
    out->inv_val0 = 1.0 / val0;
    return 1;
}

static inline double tls_pswf_leg_eval(const tls_pswf_leg_data *data, double x) {
    double x2 = x * x;
    double sum = data->leg_c[0];
    if (data->n_terms > 1) {
        double p_prev = 1.0;
        double p_curr = 1.5 * x2 - 0.5;
        sum += data->leg_c[1] * p_curr;
        for (int i = 1; i < data->n_terms - 1; ++i) {
            double p_next = (data->rec_a[i] * x2 + data->rec_b[i]) * p_curr + data->rec_c[i] * p_prev;
            sum += data->leg_c[i + 1] * p_next;
            p_prev = p_curr;
            p_curr = p_next;
        }
    }
    return sum * data->inv_val0;
}

int tls_pswf_build_ppoly_mono(int w, int mode43, double tol, int *out_nc, int *out_nc_fit, double panel_mono_out[36][16]) {
    if (w < 1 || w > TLS_PSWF_MAX_W) return 0;
    double c = NANOFFT_PI * (double)w * (mode43 ? 0.625 : 0.75) - 0.05;
    tls_pswf_leg_data leg;
    if (!tls_pswf_leg_init(&leg, c)) return 0;

    int nc_fit = w + 3;
    if (nc_fit > TLS_PSWF_PPOLY_MAX_NC) nc_fit = TLS_PSWF_PPOLY_MAX_NC;
    if (nc_fit < 4) nc_fit = 4;

    double nodes[TLS_PSWF_PPOLY_MAX_NC];
    for (int k = 0; k < nc_fit; ++k) {
        nodes[k] = cos(NANOFFT_PI * (double)(2 * k + 1) / (double)(2 * nc_fit));
    }

    int half_w = (w + 1) / 2;
    const double cutoff = tol * 0.05;
    int nc_needed = 4;

    double inv_w = 1.0 / (double)w;
    for (int j = 0; j < half_w; ++j) {
        double shift = (double)(2 * j + 1 - w);
        double dd[TLS_PSWF_PPOLY_MAX_NC];
        for (int k = 0; k < nc_fit; ++k) {
            double z = (nodes[k] + shift) * inv_w;
            dd[k] = tls_pswf_leg_eval(&leg, z);
        }
        for (int step = 1; step < nc_fit; ++step) {
            for (int k = nc_fit - 1; k >= step; --k) {
                dd[k] = (dd[k] - dd[k - 1]) / (nodes[k] - nodes[k - step]);
            }
        }
        double mono[TLS_PSWF_PPOLY_MAX_NC];
        for (int k = 0; k < nc_fit; ++k) mono[k] = 0.0;
        mono[0] = dd[nc_fit - 1];
        for (int step = nc_fit - 2; step >= 0; --step) {
            double xk = nodes[step];
            for (int k = nc_fit - 1; k >= 1; --k) mono[k] = mono[k - 1] - xk * mono[k];
            mono[0] = dd[step] - xk * mono[0];
        }

        int deg_j = nc_fit - 1;
        while (deg_j >= 4 && fabs(mono[deg_j]) < cutoff) --deg_j;
        if (deg_j + 1 > nc_needed) nc_needed = deg_j + 1;

        for (int k = 0; k < nc_fit; ++k) panel_mono_out[j][k] = mono[k];
        int mirror = w - 1 - j;
        if (mirror != j) {
            for (int k = 0; k < nc_fit; ++k) panel_mono_out[mirror][k] = (k & 1) ? -mono[k] : mono[k];
        }
    }

    int nc = nc_needed;
    if (nc & 1) ++nc;
    if (nc > TLS_PSWF_PPOLY_MAX_NC) nc = TLS_PSWF_PPOLY_MAX_NC;
    *out_nc = nc;
    *out_nc_fit = nc_fit;
    return 1;
}
