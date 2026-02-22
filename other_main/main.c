#include <stdio.h>
#include "opencl_utils.h"

int main() {
    printf("=== OpenCL Framework Test ===\n");

    // Create environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env_from_file("test_kernel.cl");

    printf("\nEnvironment created successfully!\n");
    printf("Platform, device, context, and queue are ready.\n");

    // Build the program again (optional test)
    cl_program program = build_program_from_file(env.context, env.device, "test_kernel.cl");
    printf("Program built successfully!\n");

    // Cleanup
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);

    printf("\nOpenCL framework test completed.\n");
    return 0;
}
