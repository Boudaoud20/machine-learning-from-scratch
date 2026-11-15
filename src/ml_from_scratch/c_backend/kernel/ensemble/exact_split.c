/* exact_split.c : best split of every candidate feature for one node of an XGBoost tree.
 *
 * For one feature we sort the rows of the node by the value and go through them one time, keeping the sums
 * G (gradients) and H (hessians) of the left part. The gain of a cut between two rows is
 *
 *     GL^2/(HL+lambda) + GR^2/(HR+lambda) - (GL+GR)^2/(HL+HR+lambda) - gamma
 *
 * (the paper has a factor 0.5, the xgboost library does not, we do like the library).
 * The features are independent, so the loop over the features is the OpenMP loop.
 * Every feature writes its own result, so the answer does not depend on the number of threads.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <omp.h>

typedef struct {
    double value;
    double g;
    double h;
} Item;

static int by_value(const void *a, const void *b)
{
    double x = ((const Item *)a)->value;
    double y = ((const Item *)b)->value;
    return (x > y) - (x < y);
}

/* time spent in the feature loop, for the Amdahl measurements */
static double g_seconds = 0.0;
double exact_split_seconds(void) { return g_seconds; }
void reset_exact_split_seconds(void) {
    #pragma omp atomic write
    g_seconds = 0.0;
}

/* returns the best gain of one feature (-1e300 if no cut is allowed) and writes the threshold */
static double best_cut(const double *X, int n_features, int feature, const double *g, const double *h,
                       const int32_t *rows, int n_rows, double lambda, double gamma,
                       double min_child_weight, double *threshold)
{
    Item *items = malloc((size_t)n_rows * sizeof(Item));
    double G = 0.0, H = 0.0;
    for (int i = 0; i < n_rows; i++) {
        int r = rows[i];
        items[i].value = X[(size_t)r * n_features + feature];
        items[i].g = g[r];
        items[i].h = h[r];
        G += g[r];
        H += h[r];
    }
    qsort(items, (size_t)n_rows, sizeof(Item), by_value);

    double parent = G * G / (H + lambda);
    double best = -1e300, GL = 0.0, HL = 0.0;
    for (int i = 0; i < n_rows - 1; i++) {
        GL += items[i].g;
        HL += items[i].h;
        if (items[i].value >= items[i + 1].value) continue;            /* the next row has the same value */
        double GR = G - GL, HR = H - HL;
        if (HL < min_child_weight || HR < min_child_weight) continue;
        double gain = GL * GL / (HL + lambda) + GR * GR / (HR + lambda) - parent - gamma;
        if (gain > best + 1e-12 * fmax(1.0, fabs(best))) {         /* clearly better: rounding noise must not decide */
            best = gain;
            double t = (items[i].value + items[i + 1].value) / 2.0;
            if (t >= items[i + 1].value) t = items[i].value;             /* neighbours in floating point */
            *threshold = t;
        }
    }
    free(items);
    return best;
}

void exact_best_splits(const double *X, int n_features, const double *g, const double *h,
                       const int32_t *rows, int n_rows, const int32_t *features, int n_cand,
                       double lambda, double gamma, double min_child_weight,
                       int n_threads, int64_t min_parallel_work,
                       double *out_gain, double *out_threshold)
{
    omp_set_dynamic(0);
    int go_parallel = n_threads > 1 && n_cand > 1 && !omp_in_parallel()
                      && (int64_t)n_rows * n_cand >= min_parallel_work;
    double t0 = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic) num_threads(n_threads) if(go_parallel)
    for (int c = 0; c < n_cand; c++) {
        out_threshold[c] = 0.0;
        out_gain[c] = best_cut(X, n_features, features[c], g, h, rows, n_rows,
                               lambda, gamma, min_child_weight, &out_threshold[c]);
    }

    double dt = omp_get_wtime() - t0;
    #pragma omp atomic
    g_seconds += dt;
}
