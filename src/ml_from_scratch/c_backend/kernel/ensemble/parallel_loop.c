/* parallel_loop.c : runs n_tasks independent tasks on n_threads OpenMP threads.
 *
 * The task is a Python function (a ctypes callback) and it writes only to its own slot, so the iterations
 * do not touch the same memory. schedule(dynamic): a thread that finishes early takes the next task,
 * because the trees do not take the same time.
 */
#include <omp.h>

typedef void (*task_callback)(int task_index);

void train_tasks(int n_tasks, int n_threads, task_callback callback)
{
    omp_set_dynamic(0);                  /* "p threads" must really mean p threads */
    #pragma omp parallel for schedule(dynamic) num_threads(n_threads)
    for (int i = 0; i < n_tasks; i++) {
        callback(i);
    }
}
