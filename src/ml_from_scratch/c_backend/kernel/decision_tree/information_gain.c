#include <math.h>
#include <stdlib.h>
#include <omp.h>

double entropy(
    const int *labels,
    int n_classes,
    int n_samples
) {
    if (labels == NULL || n_classes <= 0 || n_samples <= 0) {
        return -1.0;
    }

    double result = 0.0;

    omp_set_dynamic(1);

    #pragma omp parallel for reduction(+:result)
    for (int i = 0; i < n_classes; i++) {

        if (labels[i] <= 0) {
            continue;
        }

        double probability = (double)labels[i] / n_samples;

        result -= probability * log2(probability);
    }

    return result;
}


double information_gain(
    const int *feature,
    const int *target,
    int n_samples,
    int n_categories,
    int n_classes,
    double target_entropy
) {
    if (
        feature == NULL ||
        target == NULL ||
        n_samples <= 0 ||
        n_categories <= 0 ||
        n_classes <= 0
    ) {
        return -1.0;
    }
    
    omp_set_dynamic(1);

    double weighted_entropy = 0.0;

    #pragma omp parallel for schedule(dynamic) reduction(+:weighted_entropy)
    for (int category = 0; category < n_categories; category++) {

        int *class_counts = calloc(n_classes, sizeof(int));

        if (class_counts == NULL)
            continue;

        int category_count = 0;

        for (int i = 0; i < n_samples; i++) {

            if (feature[i] == category) {
                class_counts[target[i]]++;
                category_count++;
            }
        }

        if (category_count > 0) {

            double weight = (double)category_count / n_samples;

            double subset_entropy = entropy(
                class_counts,
                n_classes,
                category_count
            );

            weighted_entropy += weight * subset_entropy;
        }

        free(class_counts);
    }

    return target_entropy - weighted_entropy;
}