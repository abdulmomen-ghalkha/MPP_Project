#include "matrix_host.h"

void add_matrix_host(float* A, float* B, float* C, int size) {
    for (int i = 0; i < size; i++) {
        C[i] = A[i] + B[i];
    }
}
