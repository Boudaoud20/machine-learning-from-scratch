/* gradient_descent.c : batch gradient descent for linear and logistic regression, parallelized with OpenMP.
 *
 * One call trains the whole model (all iterations), so Python is entered once and the GIL is released for the
 * whole training. Each iteration, for the current weights w and bias b:
 *     z_i    = x_i . w + b
 *     pred_i = z_i                      (linear)       or   1 / (1 + exp(-z_i))   (logistic)
 *     e_i    = pred_i - y_i
 *     g_w    = scale * sum_i e_i * x_i      g_b = scale * sum_i e_i       scale = 2/n (linear), 1/n (logistic)
 *     w -= lr * g_w                         b -= lr * g_b
 * This is exactly the update of the Python versions.
 *
 * Parallel design: the samples are split into contiguous blocks (schedule(static)); every thread accumulates its own
 * partial gradient (no sharing, no locks); one thread adds the partial gradients IN THREAD ORDER and updates w and b.
 * One parallel region lives for all iterations (threads are not recreated every iteration). X is read once per
 * iteration (z, e and the gradient are computed in the same pass).
 *
 * Build: see ../../build.sh
 */
#include <math.h>
#include <stdlib.h>
#include <omp.h>

/* Timers for the Amdahl experiment (seconds). Updated atomically. */
static double g_region_seconds = 0.0;   /* the whole parallel region (all iterations) */
static double g_serial_seconds = 0.0;   /* inside it: the single-thread update of w and b */
double gd_region_seconds(void) { return g_region_seconds; }
double gd_serial_seconds(void) { return g_serial_seconds; }
void gd_reset_timers(void) {
    #pragma omp atomic write
    g_region_seconds = 0.0;
    #pragma omp atomic write
    g_serial_seconds = 0.0;
}

/* X: n x d, row-major, float64.  y: n.  w: d (in/out).  b: 1 value (in/out).  logistic: 0 = linear, 1 = logistic. */
void gd_fit(const double *X, const double *y, int n, int d, double lr, int iters,
            int n_threads, int logistic, double *w, double *b)
{
    if (n <= 0 || d <= 0 || iters <= 0) return;

    omp_set_dynamic(0);                          /* "p threads" must really mean p threads */
    int p = n_threads < 1 ? 1 : n_threads;
    if (p > n) p = n;                            /* never more threads than samples */

    /* one block of partial sums per thread; the stride is a multiple of 8 doubles (64 bytes) plus one extra cache
       line, so two threads never write to the same cache line (no false sharing) */
    size_t stride = (((size_t)d + 1 + 7) / 8) * 8 + 8;
    double *partials = calloc(stride * (size_t)p, sizeof(double));
    if (partials == NULL) return;

    double scale = (logistic ? 1.0 : 2.0) / (double)n;
    double serial = 0.0;
    double t_region = omp_get_wtime();

    #pragma omp parallel num_threads(p)
    {
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();
        double *loc = partials + (size_t)tid * stride;

        for (int it = 0; it < iters; it++) {
            for (int k = 0; k <= d; k++) loc[k] = 0.0;
            double bias = *b;                    /* written only inside the single block below, then a barrier */

            #pragma omp for schedule(static) nowait
            for (int i = 0; i < n; i++) {
                const double *xi = X + (size_t)i * d;
                double z = bias;
                #pragma omp simd reduction(+:z)
                for (int j = 0; j < d; j++) z += xi[j] * w[j];
                double pred = logistic ? 1.0 / (1.0 + exp(-z)) : z;
                double e = pred - y[i];
                #pragma omp simd
                for (int j = 0; j < d; j++) loc[j] += e * xi[j];
                loc[d] += e;
            }

            #pragma omp barrier                  /* every partial gradient is complete */

            #pragma omp single                   /* implicit barrier at the end: new w and b visible to all */
            {
                double t0 = omp_get_wtime();
                for (int k = 0; k <= d; k++) {
                    double g = 0.0;
                    for (int t = 0; t < nt; t++) g += partials[(size_t)t * stride + k];   /* fixed order */
                    g *= scale;
                    if (k < d) w[k] -= lr * g; else *b -= lr * g;
                }
                serial += omp_get_wtime() - t0;
            }
        }
    }

    double region = omp_get_wtime() - t_region;
    #pragma omp atomic
    g_region_seconds += region;
    #pragma omp atomic
    g_serial_seconds += serial;
    free(partials);
}
