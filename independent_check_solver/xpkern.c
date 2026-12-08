/* Extended-precision linear-algebra kernels for the independent CR reference solver (ref_solver.py).
 *
 * The scalar type T is either double-double (default: unevaluated sum hi + lo of two doubles, |lo| <= ulp(hi)/2,
 * about 106 bits; error-free transformations TwoSum / FMA-based TwoProd, "accurate" addition of Hida-Li-Bailey QD)
 * or, with -DUSE_F128, IEEE binary128 (__float128, 113 bits, software arithmetic from libquadmath/libgcc).
 * Both types occupy 16 bytes, so the Python side stores them in numpy complex128 buffers.
 * Compile with -ffp-contract=off (no FMA contraction outside the explicit fma() calls).
 *
 * Kernels: banded Cholesky (lower band, column storage L[j*(w+1)+i] = A[j+i,j]); banded triangular solves and
 * L^T-multiplication with many right-hand sides (row-major X, optional row map); CSR matrix-vector product;
 * Householder QR of a dense row-major matrix with power-of-two column scaling; application of Q, Q^T; dense upper
 * triangular solves; dot products.  OpenMP is used only across independent columns.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef int64_t I;

#ifdef USE_F128
typedef __float128 T;
static inline T t_add(T a, T b) { return a + b; }
static inline T t_sub(T a, T b) { return a - b; }
static inline T t_mul(T a, T b) { return a * b; }
static inline T t_div(T a, T b) { return a / b; }
static inline T t_neg(T a) { return -a; }
static inline T t_zero(void) { return (T)0; }
static inline T t_d(double a) { return (T)a; }
static inline double t_hi(T a) { return (double)a; }
static inline T t_from(double hi, double lo) { return (T)hi + (T)lo; }
static inline void t_to(T a, double *hi, double *lo) { double h = (double)a; *hi = h; *lo = (double)(a - (T)h); }
/* Newton square root in binary128 from a double start (avoids linking libquadmath's sqrtq) */
static inline T t_sqrt(T a) {
    if (!(a > 0)) return (T)0;
    T x = (T)sqrt((double)a);
    for (int k = 0; k < 3; k++) x = (x + a / x) * (T)0.5;
    return x;
}
#else
typedef struct { double hi, lo; } T;
static inline T mk(double h, double l) { T r; r.hi = h; r.lo = l; return r; }
static inline T two_sum(double a, double b) {
    double s = a + b, bb = s - a;
    return mk(s, (a - (s - bb)) + (b - bb));
}
static inline T quick_two_sum(double a, double b) {
    double s = a + b;
    return mk(s, b - (s - a));
}
static inline T t_add(T a, T b) {               /* accurate (IEEE-style) double-double addition */
    T s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    double e = s.lo + t.hi;
    s = quick_two_sum(s.hi, e);
    e = s.lo + t.lo;
    return quick_two_sum(s.hi, e);
}
static inline T t_neg(T a) { return mk(-a.hi, -a.lo); }
static inline T t_sub(T a, T b) { return t_add(a, t_neg(b)); }
static inline T t_mul(T a, T b) {
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p);
    e += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p, e);
}
static inline T t_muld(T a, double b) {
    double p = a.hi * b;
    double e = fma(a.hi, b, -p);
    e += a.lo * b;
    return quick_two_sum(p, e);
}
static inline T t_div(T a, T b) {
    double q1 = a.hi / b.hi;
    T r = t_sub(a, t_muld(b, q1));
    double q2 = r.hi / b.hi;
    r = t_sub(r, t_muld(b, q2));
    double q3 = r.hi / b.hi;
    T q = quick_two_sum(q1, q2);
    return t_add(q, mk(q3, 0.0));
}
static inline T t_sqrt(T a) {
    if (!(a.hi > 0)) return mk(0.0, 0.0);
    double x = 1.0 / sqrt(a.hi);
    double ax = a.hi * x;
    T ax2 = t_mul(mk(ax, 0.0), mk(ax, 0.0));
    double d = t_sub(a, ax2).hi * (x * 0.5);
    return two_sum(ax, d);
}
static inline T t_zero(void) { return mk(0.0, 0.0); }
static inline T t_d(double a) { return mk(a, 0.0); }
static inline double t_hi(T a) { return a.hi; }
static inline T t_from(double hi, double lo) { return two_sum(hi, lo); }
static inline void t_to(T a, double *hi, double *lo) { *hi = a.hi; *lo = a.lo; }
#endif

static inline T t_fms(T c, T a, T b) { return t_sub(c, t_mul(a, b)); }   /* c - a*b */

/* ------------------------------------------------------------------ conversions */
void conv_from(I n, const double *hi, const double *lo, T *out) {
    for (I i = 0; i < n; i++) out[i] = t_from(hi[i], lo[i]);
}
void conv_to(I n, const T *in, double *hi, double *lo) {
    for (I i = 0; i < n; i++) t_to(in[i], hi + i, lo + i);
}
int elem_size(void) { return (int)sizeof(T); }

/* ------------------------------------------------------------------ banded Cholesky, A = L L^T */
I band_chol(I n, I w, T *L) {
    const I ld = w + 1;
    for (I j = 0; j < n; j++) {
        T *cj = L + j * ld;
        if (!(t_hi(cj[0]) > 0)) return j + 1;
        T d = t_sqrt(cj[0]);
        cj[0] = d;
        I m = w < n - 1 - j ? w : n - 1 - j;
        for (I i = 1; i <= m; i++) cj[i] = t_div(cj[i], d);
        /* rank-1 update of the trailing band triangle */
#pragma omp parallel for schedule(static) if (m > 64)
        for (I l = 1; l <= m; l++) {
            T *cl = L + (j + l) * ld;
            T f = cj[l];
            for (I i = l; i <= m; i++) cl[i - l] = t_fms(cl[i - l], cj[i], f);
        }
    }
    return 0;
}

static inline I rowof(const I *map, I j) { return map ? map[j] : j; }

/* forward solve L Y = B (in place), X row-major with m columns, logical row j stored at physical row map[j] */
void band_fsolve(I n, I w, const T *L, T *X, I m, const I *map) {
    const I ld = w + 1;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    if (m < 2 * nt) nt = 1;
#pragma omp parallel num_threads(nt)
    {
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        I c0 = m * id / nt, c1 = m * (id + 1) / nt;
        for (I j = 0; j < n; j++) {
            const T *cj = L + j * ld;
            T *xj = X + rowof(map, j) * m;
            for (I c = c0; c < c1; c++) xj[c] = t_div(xj[c], cj[0]);
            I mm = w < n - 1 - j ? w : n - 1 - j;
            for (I i = 1; i <= mm; i++) {
                T l = cj[i];
                if (t_hi(l) == 0.0) continue;
                T *xi = X + rowof(map, j + i) * m;
                for (I c = c0; c < c1; c++) xi[c] = t_fms(xi[c], l, xj[c]);
            }
        }
    }
}

/* backward solve L^T X = Y (in place) */
void band_bsolve(I n, I w, const T *L, T *X, I m, const I *map) {
    const I ld = w + 1;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    if (m < 2 * nt) nt = 1;
#pragma omp parallel num_threads(nt)
    {
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        I c0 = m * id / nt, c1 = m * (id + 1) / nt;
        for (I j = n - 1; j >= 0; j--) {
            const T *cj = L + j * ld;
            T *xj = X + rowof(map, j) * m;
            I mm = w < n - 1 - j ? w : n - 1 - j;
            for (I i = 1; i <= mm; i++) {
                T l = cj[i];
                if (t_hi(l) == 0.0) continue;
                const T *xi = X + rowof(map, j + i) * m;
                for (I c = c0; c < c1; c++) xj[c] = t_fms(xj[c], l, xi[c]);
            }
            for (I c = c0; c < c1; c++) xj[c] = t_div(xj[c], cj[0]);
        }
    }
}

/* X <- L^T X in place (top-down), row-major, m columns */
void band_ltmul(I n, I w, const T *L, T *X, I m) {
    const I ld = w + 1;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    if (m < 2 * nt) nt = 1;
#pragma omp parallel num_threads(nt)
    {
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        I c0 = m * id / nt, c1 = m * (id + 1) / nt;
        for (I j = 0; j < n; j++) {
            const T *cj = L + j * ld;
            T *xj = X + j * m;
            for (I c = c0; c < c1; c++) xj[c] = t_mul(xj[c], cj[0]);
            I mm = w < n - 1 - j ? w : n - 1 - j;
            for (I i = 1; i <= mm; i++) {
                T l = cj[i];
                if (t_hi(l) == 0.0) continue;
                const T *xi = X + (j + i) * m;
                for (I c = c0; c < c1; c++) xj[c] = t_add(xj[c], t_mul(l, xi[c]));
            }
        }
    }
}

/* y = A x, A in CSR (all entries stored) */
void csr_mv(I nr, const I *indptr, const I *indices, const T *vals, const T *x, T *y) {
#pragma omp parallel for schedule(static)
    for (I i = 0; i < nr; i++) {
        T s = t_zero();
        for (I k = indptr[i]; k < indptr[i + 1]; k++) s = t_add(s, t_mul(vals[k], x[indices[k]]));
        y[i] = s;
    }
}

void vdot(I n, const T *x, const T *y, T *out) {
    T s = t_zero();
    for (I i = 0; i < n; i++) s = t_add(s, t_mul(x[i], y[i]));
    *out = s;
}

/* ------------------------------------------------------------------ Householder QR (row-major nr x nc, nr >= nc)
 * Columns are first scaled by powers of two (exact) to unit norm order; scale[j] returns the factor.
 * On exit the upper triangle holds R (of the scaled matrix), the part below the diagonal the Householder vectors
 * (v_k = 1 implicit), tau[k] the coefficients: H_k = I - tau_k v_k v_k^T, Q = H_0 H_1 ... H_{nc-1}. */
I house_qr(I nr, I nc, T *Y, T *tau, double *scale) {
    for (I j = 0; j < nc; j++) {
        double s = 0.0;
        for (I i = 0; i < nr; i++) { double v = t_hi(Y[i * nc + j]); s += v * v; }
        int e;
        frexp(sqrt(s), &e);
        scale[j] = ldexp(1.0, -e);
    }
#pragma omp parallel for schedule(static)
    for (I i = 0; i < nr; i++)
        for (I j = 0; j < nc; j++) {
#ifdef USE_F128
            Y[i * nc + j] = Y[i * nc + j] * (T)scale[j];
#else
            Y[i * nc + j] = t_muld(Y[i * nc + j], scale[j]);
#endif
        }
    T *wv = (T *)malloc(sizeof(T) * nc);
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    for (I k = 0; k < nc; k++) {
        T sig = t_zero();
        for (I i = k + 1; i < nr; i++) { T v = Y[i * nc + k]; sig = t_add(sig, t_mul(v, v)); }
        T alpha = Y[k * nc + k];
        if (t_hi(sig) == 0.0) { tau[k] = t_zero(); continue; }
        T nrm = t_sqrt(t_add(t_mul(alpha, alpha), sig));
        T beta = t_hi(alpha) >= 0 ? t_neg(nrm) : nrm;
        T v0 = t_sub(alpha, beta);
        tau[k] = t_div(t_sub(beta, alpha), beta);
        for (I i = k + 1; i < nr; i++) Y[i * nc + k] = t_div(Y[i * nc + k], v0);
        Y[k * nc + k] = beta;
        I ncol = nc - k - 1;
        if (ncol <= 0) continue;
        int ntk = ncol >= 2 * nt ? nt : 1;
#pragma omp parallel num_threads(ntk)
        {
            int id = 0;
#ifdef _OPENMP
            id = omp_get_thread_num();
#endif
            I c0 = k + 1 + ncol * id / ntk, c1 = k + 1 + ncol * (id + 1) / ntk;
            for (I c = c0; c < c1; c++) wv[c] = Y[k * nc + c];
            for (I i = k + 1; i < nr; i++) {
                T vi = Y[i * nc + k];
                const T *yi = Y + i * nc;
                for (I c = c0; c < c1; c++) wv[c] = t_add(wv[c], t_mul(vi, yi[c]));
            }
            for (I c = c0; c < c1; c++) wv[c] = t_mul(wv[c], tau[k]);
            for (I c = c0; c < c1; c++) Y[k * nc + c] = t_sub(Y[k * nc + c], wv[c]);
            for (I i = k + 1; i < nr; i++) {
                T vi = Y[i * nc + k];
                T *yi = Y + i * nc;
                for (I c = c0; c < c1; c++) yi[c] = t_fms(yi[c], vi, wv[c]);
            }
        }
    }
    free(wv);
    return 0;
}

static void apply_h(I nr, I nc, const T *Y, const T *tau, I k, T *b) {
    T s = b[k];
    for (I i = k + 1; i < nr; i++) s = t_add(s, t_mul(Y[i * nc + k], b[i]));
    s = t_mul(s, tau[k]);
    b[k] = t_sub(b[k], s);
    for (I i = k + 1; i < nr; i++) b[i] = t_fms(b[i], Y[i * nc + k], s);
}
void qr_qt(I nr, I nc, const T *Y, const T *tau, T *b) { for (I k = 0; k < nc; k++) apply_h(nr, nc, Y, tau, k, b); }
void qr_q(I nr, I nc, const T *Y, const T *tau, T *b) { for (I k = nc - 1; k >= 0; k--) apply_h(nr, nc, Y, tau, k, b); }

/* dense upper triangular R stored in the first nc rows of Y (row-major, stride nc): trans=0 solves R x = b,
 * trans=1 solves R^T x = b (in place) */
void tri_solve(I nc, const T *Y, T *b, int trans) {
    if (!trans) {
        for (I i = nc - 1; i >= 0; i--) {
            T s = b[i];
            for (I j = i + 1; j < nc; j++) s = t_fms(s, Y[i * nc + j], b[j]);
            b[i] = t_div(s, Y[i * nc + i]);
        }
    } else {
        for (I i = 0; i < nc; i++) {
            T s = b[i];
            for (I j = 0; j < i; j++) s = t_fms(s, Y[j * nc + i], b[j]);
            b[i] = t_div(s, Y[i * nc + i]);
        }
    }
}

/* ------------------------------------------------------------------ vector helpers */
void vsub(I n, const T *x, const T *y, T *z) { for (I i = 0; i < n; i++) z[i] = t_sub(x[i], y[i]); }
void vneg(I n, T *x) { for (I i = 0; i < n; i++) x[i] = t_neg(x[i]); }
/* x_i <- x_i * (1 + d_i) for double d_i (used for controlled relative perturbations) */
void vpert(I n, T *x, const double *d) { for (I i = 0; i < n; i++) x[i] = t_add(x[i], t_mul(x[i], t_d(d[i]))); }
/* x_i <- x_i rounded to double */
void vround(I n, T *x) { for (I i = 0; i < n; i++) x[i] = t_d(t_hi(x[i])); }
/* y = R x with the dense upper triangle R in the first nc rows of Y (trans=1: y = R^T x) */
void tri_mul(I nc, const T *Y, const T *x, T *y, int trans) {
    for (I i = 0; i < nc; i++) {
        T s = t_zero();
        if (!trans) for (I j = i; j < nc; j++) s = t_add(s, t_mul(Y[i * nc + j], x[j]));
        else for (I j = 0; j <= i; j++) s = t_add(s, t_mul(Y[j * nc + i], x[j]));
        y[i] = s;
    }
}
