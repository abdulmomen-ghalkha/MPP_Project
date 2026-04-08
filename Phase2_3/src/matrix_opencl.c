#include <stdio.h>
#include <stdlib.h>

#include "opencl_utils.h"
#include "profiling.h"
#include "matrix_opencl.h"  

// Path to your kernel file
typedef enum {
    K_ADD,
    K_SUB,
    K_RESIZE,
    K_GRAY,
    K_FILTER,
    K_DISPARITY,
    K_CROSS_CHECK,
    K_OCCLUSION,
    K_COUNT
} KernelID;

const char* files[K_COUNT] = {
    "../kernels/add_matrix.cl",
    "../kernels/sub_matrix.cl",
    "../kernels/resize_image.cl",
    "../kernels/gray_image.cl",
    "../kernels/filter_image.cl",
    "../kernels/compute_disparity.cl",
    "../kernels/cross_check.cl",
    "../kernels/occl_fill_median.cl"
};

const char* kernel_names[K_COUNT] = {
    "add_matrix",
    "sub_matrix",
    "resize_image",
    "gray_image",
    "filter_image",
    "compute_disparity",
    "cross_check",
    "occlusion_fill_median",
};


void add_matrix_opencl(float* A, float* B, float* C, int size) 
{
    cl_int err;

    // Create OpenCL environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env_from_file(files[K_ADD]);

    // Build program and create kernel
    cl_program program = build_program_from_file(env.context, env.device, files[0]);

    cl_kernel kernel = clCreateKernel(program, kernel_names[K_ADD], &err);
    check_cl_error(err, "clCreateKernel");

    
    // Create device buffers
    cl_mem bufA = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 size * sizeof(float), A, &err);
    check_cl_error(err, "clCreateBuffer A");

    cl_mem bufB = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 size * sizeof(float), B, &err);
    check_cl_error(err, "clCreateBuffer B");

    cl_mem bufC = clCreateBuffer(env.context, CL_MEM_WRITE_ONLY,
                                 size * sizeof(float), NULL, &err);
    check_cl_error(err, "clCreateBuffer C");

    // Set kernel arguments
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufB), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufC), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int),    &size), "arg3");

    // Launch kernel
    size_t global = size;
    cl_event evt;

    err = clEnqueueNDRangeKernel(env.queue, kernel, 1, NULL, &global, NULL,
                                 0, NULL, &evt);
    check_cl_error(err, "clEnqueueNDRangeKernel");

    clFinish(env.queue);

    // Read back results

    cl_event evt2;

    err = clEnqueueReadBuffer(env.queue, bufC, CL_TRUE, 0,
                              size * sizeof(float), C,
                              0, NULL, &evt2);
    check_cl_error(err, "clEnqueueReadBuffer");

    // Profiling
    double kernel_ms = get_event_time_ms(evt);
    printf("OpenCL kernel time: %.3f ms\n", kernel_ms);

    double reading_ms = get_event_time_ms(evt2);
    printf("Reading result data time: %.3f ms\n", reading_ms);
    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 8. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufA);
    clReleaseMemObject(bufB);
    clReleaseMemObject(bufC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
}


void resize_image_opencl(unsigned char* A, unsigned char* out, int w, int h,
    int new_w, int new_h, int scale) 
{
    cl_int err;

    // Create OpenCL environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env_from_file(files[K_RESIZE]);

    // Build program and create kernel
    cl_program program = build_program_from_file(env.context, env.device, files[K_RESIZE]);
    
    //print_program_build_log(program, env.device);
    
    cl_kernel kernel = clCreateKernel(program, kernel_names[K_RESIZE], &err);
    check_cl_error(err, "clCreateKernel");

    
    // Create device buffers
    cl_mem bufA = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 w * h * 4 * sizeof(unsigned char), A, &err);
    check_cl_error(err, "clCreateBuffer A");

    cl_mem bufout = clCreateBuffer(env.context, CL_MEM_WRITE_ONLY,
                                 new_w * new_h * 4 * sizeof(unsigned char), NULL, &err);
    check_cl_error(err, "clCreateBuffer out");

    // Set kernel arguments
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufout), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(int),    &w), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int),    &h), "arg3");
    check_cl_error(clSetKernelArg(kernel, 4, sizeof(int),    &new_w), "arg4");
    check_cl_error(clSetKernelArg(kernel, 5, sizeof(int),    &new_h), "arg5");
    check_cl_error(clSetKernelArg(kernel, 6, sizeof(int),    &scale), "arg6");
    

    // Launch kernel
    size_t global[2] = {new_w, new_h};
    cl_event evt;

    err = clEnqueueNDRangeKernel(env.queue, kernel, 2, NULL, global, NULL,
                                 0, NULL, &evt);
    check_cl_error(err, "clEnqueueNDRangeKernel");

    clFinish(env.queue);

    // Read back results

    cl_event evt2;

    err = clEnqueueReadBuffer(env.queue, bufout, CL_TRUE, 0,
                              new_w * new_h * 4 * sizeof(unsigned char), out,
                              0, NULL, &evt2);
    check_cl_error(err, "clEnqueueReadBuffer");

    // Profiling
    double kernel_ms = get_event_time_ms(evt);
    printf("OpenCL kernel time: %.3f ms\n", kernel_ms);

    double reading_ms = get_event_time_ms(evt2);
    printf("Reading result data time: %.3f ms\n", reading_ms);
    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 8. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufA);
    clReleaseMemObject(bufout);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
}


void toGray_image_opencl(unsigned char* A, unsigned char* out, int w, int h) 
{
    cl_int err;

    // Create OpenCL environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env_from_file(files[K_GRAY]);

    // Build program and create kernel
    cl_program program = build_program_from_file(env.context, env.device, files[K_GRAY]);
    
    //print_program_build_log(program, env.device);
    
    cl_kernel kernel = clCreateKernel(program, kernel_names[K_GRAY], &err);
    check_cl_error(err, "clCreateKernel");

    
    // Create device buffers
    cl_mem bufA = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 w * h * 4 * sizeof(unsigned char), A, &err);

    check_cl_error(err, "clCreateBuffer A");

    cl_mem bufout = clCreateBuffer(env.context, CL_MEM_WRITE_ONLY,
                                 w * h * sizeof(unsigned char), NULL, &err);

    check_cl_error(err, "clCreateBuffer out");

    // Set kernel arguments
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufout), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(int),    &w), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int),    &h), "arg3");

    

    // Launch kernel
    size_t global[2] = {w, h};
    cl_event evt;

    err = clEnqueueNDRangeKernel(env.queue, kernel, 2, NULL, global, NULL,
                                 0, NULL, &evt);
    check_cl_error(err, "clEnqueueNDRangeKernel");

    clFinish(env.queue);

    // Read back results

    cl_event evt2;

    err = clEnqueueReadBuffer(env.queue, bufout, CL_TRUE, 0,
                              w * h * sizeof(unsigned char), out,
                              0, NULL, &evt2);
    check_cl_error(err, "clEnqueueReadBuffer");

    // Profiling
    double kernel_ms = get_event_time_ms(evt);
    printf("OpenCL kernel time: %.3f ms\n", kernel_ms);

    double reading_ms = get_event_time_ms(evt2);
    printf("Reading result data time: %.3f ms\n", reading_ms);
    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 8. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufA);
    clReleaseMemObject(bufout);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
}



void filter_image_opencl(unsigned char* A, unsigned char* out, int w, int h) 
{
    cl_int err;

    // Create OpenCL environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env_from_file(files[K_FILTER]);

    // Build program and create kernel
    cl_program program = build_program_from_file(env.context, env.device, files[K_FILTER]);
    
    //print_program_build_log(program, env.device);
    
    cl_kernel kernel = clCreateKernel(program, kernel_names[K_FILTER], &err);
    check_cl_error(err, "clCreateKernel");

    
    // Create device buffers
    cl_mem bufA = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 w * h * sizeof(unsigned char), A, &err);

    check_cl_error(err, "clCreateBuffer A");

    cl_mem bufout = clCreateBuffer(env.context, CL_MEM_WRITE_ONLY,
                                 w * h * sizeof(unsigned char), NULL, &err);

    check_cl_error(err, "clCreateBuffer out");

    // Set kernel arguments
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufout), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(int),    &w), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int),    &h), "arg3");

    

    // Launch kernel
    size_t global[2] = {w, h};
    cl_event evt;

    err = clEnqueueNDRangeKernel(env.queue, kernel, 2, NULL, global, NULL,
                                 0, NULL, &evt);
    check_cl_error(err, "clEnqueueNDRangeKernel");

    clFinish(env.queue);

    // Read back results

    cl_event evt2;

    err = clEnqueueReadBuffer(env.queue, bufout, CL_TRUE, 0,
                              w * h * sizeof(unsigned char), out,
                              0, NULL, &evt2);
    check_cl_error(err, "clEnqueueReadBuffer");

    // Profiling
    double kernel_ms = get_event_time_ms(evt);
    printf("OpenCL kernel time: %.3f ms\n", kernel_ms);

    double reading_ms = get_event_time_ms(evt2);
    printf("Reading result data time: %.3f ms\n", reading_ms);
    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 8. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufA);
    clReleaseMemObject(bufout);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
}



void compute_disparity_opencl(unsigned char* L, unsigned char* R, unsigned char* out, int w, int h, int half_wind,
    int max_disp, int direction) 
{
    cl_int err;

    // Create OpenCL environment (platform, device, context, queue)
    ocl_env_t env = ocl_create_env_from_file(files[K_DISPARITY]);

    // Build program and create kernel
    cl_program program = build_program_from_file(env.context, env.device, files[K_DISPARITY]);
    
    // print_program_build_log(program, env.device);
    
    cl_kernel kernel = clCreateKernel(program, kernel_names[K_DISPARITY], &err);
    check_cl_error(err, "clCreateKernel");

    
    // Create device buffers
    cl_mem bufL = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 w * h * sizeof(unsigned char), L, &err);

    check_cl_error(err, "clCreateBuffer L");

    // Create device buffers
    cl_mem bufR = clCreateBuffer(env.context, CL_MEM_READ_ONLY  | CL_MEM_COPY_HOST_PTR,
                                 w * h * sizeof(unsigned char), R, &err);

    check_cl_error(err, "clCreateBuffer R");



    cl_mem bufout = clCreateBuffer(env.context, CL_MEM_WRITE_ONLY,
                                 w * h * sizeof(unsigned char), NULL, &err);

    check_cl_error(err, "clCreateBuffer out");

    // Set kernel arguments
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufL), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufR), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufout), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int),    &w), "arg3");
    check_cl_error(clSetKernelArg(kernel, 4, sizeof(int),    &h), "arg4");
    check_cl_error(clSetKernelArg(kernel, 5, sizeof(int),    &half_wind), "arg5");
    check_cl_error(clSetKernelArg(kernel, 6, sizeof(int),    &max_disp), "arg6");
    check_cl_error(clSetKernelArg(kernel, 7, sizeof(int),    &direction), "arg7");

    

    // Launch kernel
    size_t global[2] = {w, h};
    cl_event evt;

    err = clEnqueueNDRangeKernel(env.queue, kernel, 2, NULL, global, NULL,
                                 0, NULL, &evt);
    check_cl_error(err, "clEnqueueNDRangeKernel");

    clFinish(env.queue);

    // Read back results

    cl_event evt2;

    err = clEnqueueReadBuffer(env.queue, bufout, CL_TRUE, 0,
                              w * h * sizeof(unsigned char), out,
                              0, NULL, &evt2);
    check_cl_error(err, "clEnqueueReadBuffer");

    // Profiling
    double kernel_ms = get_event_time_ms(evt);
    printf("OpenCL kernel time: %.3f ms\n", kernel_ms);

    double reading_ms = get_event_time_ms(evt2);
    printf("Reading result data time: %.3f ms\n", reading_ms);
    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 8. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufL);
    clReleaseMemObject(bufR);
    clReleaseMemObject(bufout);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
    

}

void cross_check_opencl(
    unsigned char* dispL,
    unsigned char* dispR,
    unsigned char* out,
    int w,
    int h,
    int threshold)
{
    cl_int err;

    // ------------------------------------------------------------
    // 1. Create OpenCL environment
    // ------------------------------------------------------------
    ocl_env_t env = ocl_create_env_from_file(files[K_CROSS_CHECK]);

    // ------------------------------------------------------------
    // 2. Build program and create kernel
    // ------------------------------------------------------------
    cl_program program =
        build_program_from_file(env.context, env.device, files[K_CROSS_CHECK]);

    // print_program_build_log(program, env.device);

    cl_kernel kernel =
        clCreateKernel(program, kernel_names[K_CROSS_CHECK], &err);
    check_cl_error(err, "clCreateKernel");

    // ------------------------------------------------------------
    // 3. Create device buffers
    // ------------------------------------------------------------
    cl_mem bufL = clCreateBuffer(env.context,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        w * h * sizeof(unsigned char), dispL, &err);
    check_cl_error(err, "clCreateBuffer dispL");

    cl_mem bufR = clCreateBuffer(env.context,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        w * h * sizeof(unsigned char), dispR, &err);
    check_cl_error(err, "clCreateBuffer dispR");

    cl_mem bufOut = clCreateBuffer(env.context,
        CL_MEM_WRITE_ONLY,
        w * h * sizeof(unsigned char), NULL, &err);
    check_cl_error(err, "clCreateBuffer output");

    // ------------------------------------------------------------
    // 4. Set kernel arguments
    // ------------------------------------------------------------
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufL), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufR), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufOut), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int), &w), "arg3");
    check_cl_error(clSetKernelArg(kernel, 4, sizeof(int), &h), "arg4");
    check_cl_error(clSetKernelArg(kernel, 5, sizeof(int), &threshold), "arg5");

    // ------------------------------------------------------------
    // 5. Launch kernel
    // ------------------------------------------------------------
    size_t global[2] = {w, h};
    cl_event evt;

    err = clEnqueueNDRangeKernel(
        env.queue, kernel, 2,
        NULL, global, NULL,
        0, NULL, &evt);

    check_cl_error(err, "clEnqueueNDRangeKernel");

    clFinish(env.queue);

    // ------------------------------------------------------------
    // 6. Read back results
    // ------------------------------------------------------------
    cl_event evt2;

    err = clEnqueueReadBuffer(
        env.queue, bufOut, CL_TRUE, 0,
        w * h * sizeof(unsigned char),
        out,
        0, NULL, &evt2);

    check_cl_error(err, "clEnqueueReadBuffer");

    // ------------------------------------------------------------
    // 7. Profiling
    // ------------------------------------------------------------
    double kernel_ms = get_event_time_ms(evt);
    printf("CrossCheck kernel time: %.3f ms\n", kernel_ms);

    double read_ms = get_event_time_ms(evt2);
    printf("Readback time: %.3f ms\n", read_ms);

    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 8. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufL);
    clReleaseMemObject(bufR);
    clReleaseMemObject(bufOut);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
}


void occlusion_fill_median_opencl(
    unsigned char* disparity,
    unsigned char* out,
    int w,
    int h)
{
    cl_int err;

    // ------------------------------------------------------------
    // 1. OpenCL environment
    // ------------------------------------------------------------
    ocl_env_t env = ocl_create_env_from_file(files[K_OCCLUSION]);

    // ------------------------------------------------------------
    // 2. Build + kernel
    // ------------------------------------------------------------
    cl_program program =
        build_program_from_file(env.context, env.device, files[K_OCCLUSION]);

    // print_program_build_log(program, env.device);

    cl_kernel kernel =
        clCreateKernel(program, kernel_names[K_OCCLUSION], &err);
    check_cl_error(err, "clCreateKernel");

    // ------------------------------------------------------------
    // 3. Buffers
    // ------------------------------------------------------------
    cl_mem bufIn = clCreateBuffer(env.context,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        w * h * sizeof(unsigned char),
        disparity, &err);
    check_cl_error(err, "bufIn");

    cl_mem bufOut = clCreateBuffer(env.context,
        CL_MEM_WRITE_ONLY,
        w * h * sizeof(unsigned char),
        NULL, &err);
    check_cl_error(err, "bufOut");

    // ------------------------------------------------------------
    // 4. Args
    // ------------------------------------------------------------
    check_cl_error(clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufIn), "arg0");
    check_cl_error(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufOut), "arg1");
    check_cl_error(clSetKernelArg(kernel, 2, sizeof(int), &w), "arg2");
    check_cl_error(clSetKernelArg(kernel, 3, sizeof(int), &h), "arg3");

    // ------------------------------------------------------------
    // 5. Launch
    // ------------------------------------------------------------
    size_t global[2] = {w, h};
    cl_event evt;

    err = clEnqueueNDRangeKernel(
        env.queue, kernel, 2,
        NULL, global, NULL,
        0, NULL, &evt);

    check_cl_error(err, "enqueue");

    clFinish(env.queue);

    // ------------------------------------------------------------
    // 6. Read back
    // ------------------------------------------------------------
    cl_event evt2;

    err = clEnqueueReadBuffer(
        env.queue, bufOut, CL_TRUE, 0,
        w * h * sizeof(unsigned char),
        out,
        0, NULL, &evt2);

    check_cl_error(err, "read");

    // Profiling
    printf("OcclusionFill kernel: %.3f ms\n", get_event_time_ms(evt));
    printf("Readback: %.3f ms\n", get_event_time_ms(evt2));

    clReleaseEvent(evt);
    clReleaseEvent(evt2);

    // ------------------------------------------------------------
    // 7. Cleanup
    // ------------------------------------------------------------
    clReleaseMemObject(bufIn);
    clReleaseMemObject(bufOut);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(env.queue);
    clReleaseContext(env.context);
}