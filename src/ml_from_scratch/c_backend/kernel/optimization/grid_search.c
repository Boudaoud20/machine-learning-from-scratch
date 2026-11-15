/* grid_search.c : the whole grid search of linear and logistic regression, in one C call, with OpenMP.
 *
 * A task is one (candidate, fold) pair: task t = candidate * n_folds + fold. Every task
 *     1. starts from its own initial weights (the same numbers the Python model draws from its random_state)
 *     2. trains with batch gradient descent on the rows that are NOT in its fold
 *     3. predicts the rows of its fold and computes the metric
 * Same gradient descent as gradient_descent.c (one thread per task):
 *     z_i = x_i . w + b      pred_i = z_i (linear) or 1 / (1 + exp(-z_i)) (logistic)      e_i = pred_i - y_i
 *     w -= lr * scale * sum_i e_i * x_i      b -= lr * scale * sum_i e_i      scale = 2/n (linear), 1/n (logistic)
 * with n = the number of training rows. The rows are read in their original order, so the sums are added in the
 * same order as the Python code that trains on the sorted training rows.
 *
 * The tasks do not depend on each other and every task writes only to its own slot of scores, so they run at the
 * same time (schedule(dynamic): a thread that finishes early takes the next task). X is shared and never copied.
 * Python is entered one time and the GIL is released during the call.
 */
#include <math.h>
#include <stdlib.h>
#include <omp.h>

enum { METRIC_MSE = 0, METRIC_RMSE = 1, METRIC_MAE = 2, METRIC_ACCURACY = 3 };

/* X: n x d, row-major.  y: n.  fold_of: n, the fold (0 .. n_folds-1) of every row.
 * lrs, iters: one value per task.  init: n_tasks x (d + 1), the weights then the bias of every task.
 * logistic: 0 = linear, 1 = logistic (the predicted label is 1 when the probability is >= 0.5).
 * scores: n_tasks values (out).  Returns 0, or 1 if the memory could not be allocated. */
int gs_gd_grid(const double *X, const double *y, int n, int d, const int *fold_of, int n_folds,
               int n_tasks, const double *lrs, const int *iters, const double *init,
               int logistic, int metric, int n_threads, double *scores)
{
    if (n <= 0 || d <= 0 || n_folds < 1 || n_tasks <= 0) return 0;

    omp_set_dynamic(0);                          /* "p threads" must really mean p threads */
    int p = n_threads < 1 ? 1 : n_threads;
    if (p > n_tasks) p = n_tasks;                /* never more threads than tasks */
    int failed = 0;

    #pragma omp parallel for schedule(dynamic) num_threads(p)
    for (int t = 0; t < n_tasks; t++) {
        int fold = t % n_folds;
        double *w = malloc(sizeof(double) * (size_t)(2 * d + 1));      /* w (d) then the gradient (d + 1) */
        if (w == NULL) {
            #pragma omp atomic write
            failed = 1;
            continue;
        }
        double *g = w + d;
        double b = init[(size_t)t * (d + 1) + d];
        for (int j = 0; j < d; j++) w[j] = init[(size_t)t * (d + 1) + j];

        int n_train = 0;
        for (int i = 0; i < n; i++) if (fold_of[i] != fold) n_train++;
        double scale = (logistic ? 1.0 : 2.0) / (double)(n_train > 0 ? n_train : 1);
        double lr = lrs[t];

        for (int it = 0; it < iters[t]; it++) {
            for (int k = 0; k <= d; k++) g[k] = 0.0;
            for (int i = 0; i < n; i++) {
                if (fold_of[i] == fold) continue;
                const double *xi = X + (size_t)i * d;
                double z = b;
                #pragma omp simd reduction(+:z)
                for (int j = 0; j < d; j++) z += xi[j] * w[j];
                double e = (logistic ? 1.0 / (1.0 + exp(-z)) : z) - y[i];
                #pragma omp simd
                for (int j = 0; j < d; j++) g[j] += e * xi[j];
                g[d] += e;
            }
            for (int j = 0; j < d; j++) w[j] -= lr * scale * g[j];
            b -= lr * scale * g[d];
        }

        /* score on the rows of the fold */
        double total = 0.0;
        int count = 0;
        for (int i = 0; i < n; i++) {
            if (fold_of[i] != fold) continue;
            const double *xi = X + (size_t)i * d;
            double z = b;
            #pragma omp simd reduction(+:z)
            for (int j = 0; j < d; j++) z += xi[j] * w[j];
            double pred = logistic ? ((1.0 / (1.0 + exp(-z)) >= 0.5) ? 1.0 : 0.0) : z;
            double diff = pred - y[i];
            if (metric == METRIC_MAE) total += fabs(diff);
            else if (metric == METRIC_ACCURACY) total += (pred == y[i]) ? 1.0 : 0.0;
            else total += diff * diff;
            count++;
        }
        double value = count > 0 ? total / (double)count : NAN;
        scores[t] = (metric == METRIC_RMSE) ? sqrt(value) : value;
        free(w);
    }
    return failed;
}
