#include <stdio.h>
#include <stdlib.h>
#include "matrix_host.h"
#include "matrix_opencl.h"
#include "profiling.h"
#include "opencl_utils.h"

int main() {

    printf("=== OpenCL Framework Test ===\n");

    // Create environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env();

    // Print platform info
    print_platform_info(env);

    // Print device info
    print_device_info(env);





    // Matrix addition in C/C++
    int size = 100 * 100;  
    printf("Matrix size: %d elements\n", size);

    float* A = (float*)malloc(size * sizeof(float));
    float* B = (float*)malloc(size * sizeof(float));
    float* C_host = (float*)malloc(size * sizeof(float));
    float* C_gpu  = (float*)malloc(size * sizeof(float));

    // Initialize data
    for (int i = 0; i < size; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }

    
    // Host implementation
    double t0 = get_time_ms();
    add_matrix_host(A, B, C_host, size);
    double t1 = get_time_ms();

    double host_ms = t1 - t0;
    printf("Host time: %.3f ms\n", host_ms);

    

    // OpenCL implementation on GPU
    add_matrix_opencl(A, B, C_gpu, size); 
    free(A);
    free(B);
    free(C_host);
    free(C_gpu);


    return 0;
}
