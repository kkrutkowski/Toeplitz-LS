#ifndef TLS_INTERNAL_H
#define TLS_INTERNAL_H

/*
 * Internal interfaces shared between the library translation units.
 *
 * This header is not part of the installed API; it only exists so chi2per.c
 * can drive the slot-order (deferred bit reversal) NuFFT output without
 * putting those entry points in the public nufft1.h.
 */

#include <nanofft.h>
#include <nufft1.h>

#ifdef __cplusplus
extern "C" {
#endif

/* How a PSWF NuFFT hands one block back to the caller. */
enum {
    TLS_NUFFT_OUT_NATURAL = 0,  /* frequency order, Nout entries (classic contract) */
    TLS_NUFFT_OUT_SLOTS = 1,    /* kept FFT positions only, Nout entries, deconvolved */
    TLS_NUFFT_OUT_SLOTS_RAW = 2 /* kept FFT positions only, Nout entries, un-deconvolved */
};

/*
 * SLOTS writes the deconvolved spectrum of the kept FFT positions in slot
 * order (position p holds bin reverse_bits(p)); TLS_*_nufft_pswf_finish_slots()
 * turns such a block back into frequency order.  SLOTS is only honoured when
 * the plan found the periodic kept-bin pattern, which
 * TLS_*_nufft_pswf_slots_available() reports.
 */
#define TLS_INTERNAL_PSWF_DECL(export_attr, prefix, type, input_type, bvec_type, plan_type, lra_plan_type)                                                     \
    export_attr plan_type *prefix##_nufft_pswf_initialize_mode(int Mpoints, int N, int w, double df, int freq_factor, const char upsamp[2], int spread_mode);  \
    export_attr plan_type *prefix##_nufft_pswf_initialize_opts(int Mpoints, int N, int w, double df, int freq_factor, const char upsamp[2], int spread_mode,   \
                                                               int vec_mode);                                                                                  \
    export_attr void prefix##_nufft_pswf_execute_mode(plan_type *plan, const type *y_real, const type *y_imag, type *out_real, type *out_imag,                 \
                                                      int freq_factor, int mode);                                                                              \
    export_attr void prefix##_nufft_pswf_execute_mode_pair(plan_type *plan, const type *y1_real, const type *y1_imag, const type *y2_real,                     \
                                                           const type *y2_imag, type *out1_real, type *out1_imag, type *out2_real, type *out2_imag,            \
                                                           int freq_factor, int mode);                                                                         \
    export_attr void prefix##_nufft_pswf_execute_breadth(plan_type *plan, const input_type *x, const type *val, double f0, int block, int block_base,          \
                                                         int freq_factor, int mode, bvec_type *out_real, bvec_type *out_imag);                                 \
    export_attr void prefix##_nufft_pswf_execute_breadth_pair(plan_type *plan, const input_type *x, const type *val1, const type *val2, double f0, int block,  \
                                                              int block_base, int freq_factor, int mode, bvec_type *out1_real, bvec_type *out1_imag,           \
                                                              bvec_type *out2_real, bvec_type *out2_imag);                                                     \
    export_attr int prefix##_nufft_pswf_slots_available(plan_type *plan);                                                                                      \
    export_attr const type *prefix##_nufft_pswf_slot_phi_hat(plan_type *plan);                                                                                 \
    export_attr const type *prefix##_nufft_pswf_slot_deconv(plan_type *plan);                                                                                  \
    export_attr const type *prefix##_nufft_pswf_deconv(const plan_type *plan);                                                                                 \
    export_attr void prefix##_nufft_pswf_finish_slots(plan_type *plan, const type *compact, type *out, int count);                                             \
    export_attr void prefix##_nufft_pswf_finish_slots_breadth(plan_type *plan, const bvec_type *compact, type *out, int block, int active_lanes,               \
                                                              int total_remaining);                                                                            \
    export_attr lra_plan_type *prefix##_nufft_lra_initialize_opts(int max_Mpoints, int max_N, int max_rank, double df, int freq_factor, int vec_mode);         \
    export_attr void prefix##_nufft_lra_execute_breadth(const lra_plan_type *plan, const input_type *x, const type *val, double f0, int block, int block_base, \
                                                        int freq_factor, bvec_type *out_real, bvec_type *out_imag);

TLS_INTERNAL_PSWF_DECL(, tlsf, float, double, VECF, tlsf_nufft_pswf_plan, tlsf_nufft_lra_plan)
TLS_INTERNAL_PSWF_DECL(, tls, double, double, VEC, tls_nufft_pswf_plan, tls_nufft_lra_plan)
TLS_INTERNAL_PSWF_DECL(, tlsdd, dd_t, dd_t, VECDD, tlsdd_nufft_pswf_plan, tlsdd_nufft_lra_plan)
TLS_INTERNAL_PSWF_DECL(, tlsh, tls_f16_t, double, VECH, tlsh_nufft_pswf_plan, tlsh_nufft_lra_plan)
#ifdef HALF_NATIVE_EMBED
TLS_INTERNAL_PSWF_DECL(, tlsh_nat, tls_f16_t, double, VECH, tlsh_nat_nufft_pswf_plan, tlsh_nat_nufft_lra_plan)
#endif

#undef TLS_INTERNAL_PSWF_DECL

int tlsf_nufft_pswf_bench_ppoly_gen(int w, const char upsamp[2], int reps);
int tls_nufft_pswf_bench_ppoly_gen(int w, const char upsamp[2], int reps);
int tlsh_nufft_pswf_bench_ppoly_gen(int w, const char upsamp[2], int reps);
#ifdef HALF_NATIVE_EMBED
int tlsh_nat_nufft_pswf_bench_ppoly_gen(int w, const char upsamp[2], int reps);
#endif

tlsh_nufft_pswf_plan *tlsh_nufft_pswf_initialize_geo_opts(int Mpoints, int N, int w, double df, int freq_factor, const char upsamp[2], int spread_mode,
                                                          int vec_mode);
const float *tlsh_nufft_pswf_deconv_f32(const tlsh_nufft_pswf_plan *plan);
const float *tlsh_nufft_pswf_slot_deconv_f32(tlsh_nufft_pswf_plan *plan);
void tlsh_nufft_pswf_set_output_scale(tlsh_nufft_pswf_plan *plan, double scale);
void tlsh_nufft_pswf_finish_slots_f32(tlsh_nufft_pswf_plan *plan, const float *compact, float *out, int count);
void tlsh_nufft_pswf_finish_slots_breadth_f32(tlsh_nufft_pswf_plan *plan, const float *compact, float *out, int block, int active_lanes, int total_remaining);
#ifdef HALF_NATIVE_EMBED
tlsh_nat_nufft_pswf_plan *tlsh_nat_nufft_pswf_initialize_geo_opts(int Mpoints, int N, int w, double df, int freq_factor, const char upsamp[2], int spread_mode,
                                                                  int vec_mode);
const float *tlsh_nat_nufft_pswf_deconv_f32(const tlsh_nat_nufft_pswf_plan *plan);
const float *tlsh_nat_nufft_pswf_slot_deconv_f32(tlsh_nat_nufft_pswf_plan *plan);
void tlsh_nat_nufft_pswf_set_output_scale(tlsh_nat_nufft_pswf_plan *plan, double scale);
void tlsh_nat_nufft_pswf_finish_slots_f32(tlsh_nat_nufft_pswf_plan *plan, const float *compact, float *out, int count);
void tlsh_nat_nufft_pswf_finish_slots_breadth_f32(tlsh_nat_nufft_pswf_plan *plan, const float *compact, float *out, int block, int active_lanes,
                                                  int total_remaining);
#endif

#if defined(HALF_NATIVE_EMBED) || defined(TLS_HALF_HAS_NATIVE_EMBED)
int tlsh_nat_fastchi2_opts(const double *t, const float *y, const float *dy, int M, double f0, double df, int N, int degree, int backend, int solver,
                           int normalization, int spreading, int vectorize, float *power, float *cond);
int tlsh_nat_fastchi2_opts_d(const double *t, const double *y, const double *dy, int M, double f0, double df, int N, int degree, int backend, int solver,
                             int normalization, int spreading, int vectorize, float *power, float *cond);
int tlsh_nat_ihs_opts(const double *t, const float *y, const float *dy, int M, double f0, double df, int N, int degree, int backend, int normalization,
                      int spreading, int vectorize, float *power);
int tlsh_nat_ihs_opts_d(const double *t, const double *y, const double *dy, int M, double f0, double df, int N, int degree, int backend, int normalization,
                        int spreading, int vectorize, float *power);
#endif

/* chi2per reports the size of the work arrays it allocated (benchmark stats). */
void tls_tuning_report_work_bytes(unsigned long long bytes);

/* Precision-independent bit-reversal & PSWF setup shared across TUs. */
enum { TLS_COBRAVO_IDX_LEN = (1u << 8) + (1u << 10) + (1u << 12), TLS_BCOBRA_IDX_LEN = (1u << 6) + (1u << 8) };
extern int tls_cobravo_gather_idx[TLS_COBRAVO_IDX_LEN];
extern uint16_t tls_bcobra_rev_idx[TLS_BCOBRA_IDX_LEN];
int tls_pswf_build_ppoly_mono(int w, int mode43, double tol, int *out_nc, int *out_nc_fit, double panel_mono_out[36][16]);

#ifdef __cplusplus
}
#endif

#endif /* TLS_INTERNAL_H */
