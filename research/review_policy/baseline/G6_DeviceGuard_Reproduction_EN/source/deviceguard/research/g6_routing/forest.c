/* IEEE_EDGE inputs are finite float32. Exported thresholds and leaves are double. */
void g6_margin(const float *x, int rows, int cols, const int *roots, int trees,
               const int *feature, const double *value, const int *left,
               const int *right, double *margin) {
    for (int i = 0; i < rows; ++i) {
        const float *row = x + i * cols;
        double score = 0.0;
        for (int tree = 0; tree < trees; ++tree) {
            int node = roots[tree];
            while (feature[node] >= 0) {
                node = row[feature[node]] < value[node] ? left[node] : right[node];
            }
            score += value[node];
        }
        margin[i] = score;
    }
}
