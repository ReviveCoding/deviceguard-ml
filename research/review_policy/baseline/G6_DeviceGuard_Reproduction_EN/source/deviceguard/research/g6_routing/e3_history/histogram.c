#include <stddef.h>
#include <math.h>
#include <stdint.h>

struct node {
    double value, threshold;
    int32_t feature, left, right;
    uint8_t missing_left, leaf;
};

int node_bytes(void) { return (int)sizeof(struct node); }

void margins(const float *inputs, int rows, int columns, const struct node *nodes,
             const int32_t *roots, int trees, double baseline, double *out) {
    for (int i = 0; i < rows; i++) {
        const float *row = inputs + (size_t)i * columns;
        double sum = baseline;
        for (int j = 0; j < trees; j++) {
            const struct node *n = nodes + roots[j];
            while (!n->leaf) {
                const double v = row[n->feature];
                int left = isnan(v) ? n->missing_left : v <= n->threshold;
                n = nodes + (left ? n->left : n->right);
            }
            sum += n->value;
        }
        out[i] = sum;
    }
}
