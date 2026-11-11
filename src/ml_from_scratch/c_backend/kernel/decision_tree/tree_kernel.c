/* tree_kernel.c : batched information gain for the decision tree, with OpenMP over the candidate features.
 *
 * Why batched: the Python tree used to call C once per (node, feature) and rebuild pandas objects every time.
 * Here Python encodes the data once (integer category codes) and asks for the gain of ALL candidate features of a
 * node in a single call. Each feature is independent, so the loop over features is the parallel loop.
 *
 * Build together with information_gain.c:  see ../../build.sh
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <omp.h>

/* Seconds spent in the feature loop (the part that OpenMP can parallelize). Used by the Amdahl experiment:
 * f = this time at 1 thread / total fit time. Updated atomically, so concurrent callers are safe. */
static double g_parallel_seconds = 0.0;
double get_parallel_seconds(void)   { return g_parallel_seconds; }
void   reset_parallel_seconds(void) {
    #pragma omp atomic write
    g_parallel_seconds = 0.0;
}

static double entropy_from_counts(const int64_t *counts, int k, int64_t total) {
    double h = 0.0;
    for (int j = 0; j < k; j++) {
        if (counts[j] > 0) {
            double p = (double)counts[j] / (double)total;
            h -= p * log2(p);
        }
    }
    return h;
}

/* Information gain of n_cand features for the n_idx rows listed in idx.
 *   X               : n_rows_total x n_features, row-major, int32 category codes (>= 0)
 *   y               : n_rows_total int32 class codes (0 .. n_classes-1)
 *   idx             : rows of the current node
 *   features        : candidate feature columns
 *   n_values        : number of categories of every feature
 *   n_threads       : threads for the loop over features (1 = serial)
 *   min_parallel_work : only go parallel if n_idx * n_cand >= this value (small nodes stay serial,
 *                       because starting threads costs more than the work)
 *   out_gain        : one gain per candidate feature (output)
 * Every iteration reads shared data and writes only out_gain[c]; there is no sum across threads, so the result
 * is identical for any number of threads. */
void info_gain_batch(const int32_t *X, int n_features, const int32_t *y,
                     const int32_t *idx, int n_idx,
                     const int32_t *features, int n_cand,
                     const int32_t *n_values, int n_classes,
                     int n_threads, int64_t min_parallel_work, double *out_gain)
{
    /* The older kernels in information_gain.c call omp_set_dynamic(1), which is a global setting: it would let the
       runtime use fewer threads than requested. Switch it off so that "p threads" really means p threads. */
    omp_set_dynamic(0);

    int64_t *cls = calloc((size_t)n_classes, sizeof(int64_t));
    for (int i = 0; i < n_idx; i++) cls[y[idx[i]]]++;
    double h_parent = entropy_from_counts(cls, n_classes, n_idx);
    free(cls);

    int go_parallel = n_threads > 1 && n_cand > 1 && !omp_in_parallel()
                      && (int64_t)n_idx * n_cand >= min_parallel_work;

    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic) num_threads(n_threads) if(go_parallel)
    for (int c = 0; c < n_cand; c++) {
        int f = features[c], nv = n_values[f];
        int64_t *tab = calloc((size_t)nv * n_classes, sizeof(int64_t));   /* (category, class) counts */
        int64_t *tot = calloc((size_t)nv, sizeof(int64_t));               /* rows per category */
        for (int i = 0; i < n_idx; i++) {
            int r = idx[i];
            int v = X[(size_t)r * n_features + f];
            tab[(size_t)v * n_classes + y[r]]++;
            tot[v]++;
        }
        double h_cond = 0.0;
        for (int v = 0; v < nv; v++)
            if (tot[v] > 0)
                h_cond += ((double)tot[v] / n_idx) *
                          entropy_from_counts(tab + (size_t)v * n_classes, n_classes, tot[v]);
        out_gain[c] = h_parent - h_cond;
        free(tab);
        free(tot);
    }

    double dt = omp_get_wtime() - t0;
    #pragma omp atomic
    g_parallel_seconds += dt;
}
