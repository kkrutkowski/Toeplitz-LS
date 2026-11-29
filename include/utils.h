#ifndef TLS_UTILS_H
#define TLS_UTILS_H

#include <nanofft.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { TLS_UTIL_OK = 0, TLS_UTIL_ERR_ARGUMENT = -1, TLS_UTIL_ERR_ALLOC = -3 };

TLS_API double tls_approximate_cost(int N, int M, int block, int degree, double alpha, double beta, double gamma, int backend);
TLS_API int tls_optimize_plan_size(int N, int M, int degree, double alpha, double beta, double gamma, int backend);

typedef struct {
    int block;
    int spread_mode;
    double cost;
} tls_pswf_plan_choice;

TLS_API double tls_approximate_pswf_cost(int N, int M, int block, int degree, int is_ihs, int backend, double alpha, double beta, double gamma, double pre_m,
                                         double const_cost);
TLS_API tls_pswf_plan_choice tls_optimize_pswf_plan(int N, int M, int degree, int is_ihs, int backend, double alpha, double gamma, double beta_mm,
                                                    double pre_mm, double beta_pp, double pre_pp, double ppoly_const, int forced_spread_mode);

typedef struct {
    int block;
    int spread_mode;
    int vec_mode;
    double cost;
} tls_plan_choice;

TLS_API double tls_approximate_breadth_cost(int N, int M, int block, int degree, int is_ihs, int backend, int vec_len, double alpha, double b_alpha,
                                            double b_fft_ratio, double b_beta, double gamma, double b_pre_m, double const_cost);
TLS_API tls_plan_choice tls_optimize_plan(int N, int M, int degree, int is_ihs, int backend, int vec_len, int min_block_breadth, int is_dd, double alpha,
                                          double gamma, double beta_mm, double pre_mm, double beta_pp, double pre_pp, double ppoly_const, double b_alpha,
                                          double b_fft_ratio, double b_beta_mm, double b_pre_mm, double b_beta_pp, double b_pre_pp, int forced_spread_mode,
                                          int forced_vec_mode);
TLS_API int tls_pswf43_plan_len_from_base(int base_len);
TLS_API int tls_pswf43_output_len_for_plan(int plan_len);
TLS_API int tls_twiddle_ladder_levels(int N, int block);
TLS_API int tls_twiddle_ladder_carry_level(size_t next_block, int levels);
TLS_API double tls_twiddle_ladder_advance(int block, int level);

TLS_PY_API int tlsf_get_peaks(const float *freq, const float *power, const float *cond, int n, int max_peaks, float threshold, float *out_freq,
                              float *out_power, float *out_cond, int *out_count);
TLS_PY_API int tls_get_peaks(const double *freq, const double *power, const double *cond, int n, int max_peaks, double threshold, double *out_freq,
                             double *out_power, double *out_cond, int *out_count);
TLS_PY_API int tlsdd_get_peaks(const dd_t *freq, const dd_t *power, const dd_t *cond, int n, int max_peaks, dd_t threshold, dd_t *out_freq, dd_t *out_power,
                               dd_t *out_cond, int *out_count);

#ifdef __cplusplus
}
#endif

#endif /* TLS_UTILS_H */

#if defined(FLOAT) && defined(FCAST) && defined(ADD) && defined(SUB) && defined(MUL) && !defined(NANOFFT_TRIPLE_ANGLE_DEFINED)
#define NANOFFT_TRIPLE_ANGLE_DEFINED
static inline void nanofft_triple_angle(FLOAT c, FLOAT s, FLOAT *c3, FLOAT *s3) {
    *c3 = SUB(MUL(FCAST(4.0), MUL(MUL(c, c), c)), MUL(FCAST(3.0), c));
    *s3 = SUB(MUL(FCAST(3.0), s), MUL(FCAST(4.0), MUL(MUL(s, s), s)));
}
#endif
