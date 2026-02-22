#include <stdio.h>
#include <stdlib.h>
#include "matrix_host.h"

// Helper to fill arrays
void fill_array(float* arr, int size, float value) {
    for (int i = 0; i < size; i++) {
        arr[i] = value;
    }
}

// Helper to print arrays
void print_array(const char* name, float* arr, int size) {
    printf("%s: ", name);
    for (int i = 0; i < size; i++) {
        printf("%.1f ", arr[i]);
    }
    printf("\n");
}

int main() {
    int size = 10;  // total number of elements (1D flattened matrix)

    float* A = (float*)malloc(size * sizeof(float));
    float* B = (float*)malloc(size * sizeof(float));
    float* C = (float*)malloc(size * sizeof(float));

    fill_array(A, size, 1.0f);   // A = [1,1,1,...]
    fill_array(B, size, 2.0f);   // B = [2,2,2,...]

    add_matrix_host(A, B, C, size);

    print_array("A", A, size);
    print_array("B", B, size);
    print_array("C = A + B", C, size);

    free(A);
    free(B);
    free(C);

    return 0;
}
