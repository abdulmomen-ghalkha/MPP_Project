#include <stdio.h>
#include <stdlib.h>
#include "matrix_host.h"
#include "matrix_opencl.h"
#include "profiling.h"
#include "opencl_utils.h"
#include "utils.h"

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

    // Read/save image, convert to grayscale, reduce size, apply filter in C/C++
    
    unsigned w, h;
    unsigned char* rgba = NULL;
    printf("=== Image Processing Pipeline ===\n");

    // Read image
    t0 = get_time_ms();
    ReadImage("../data/im0.png", &rgba, &w, &h);
    t1 = get_time_ms();
    printf("ReadImage: %.3f ms (size: %u x %u)\n", t1 - t0, w, h);

    // Resize (downscale by 4)
    unsigned new_w = w / 4;
    unsigned new_h = h / 4;

    t0 = get_time_ms();
    unsigned char* rgba_small = ResizeImage(rgba, w, h, new_w, new_h);
    t1 = get_time_ms();
    printf("ResizeImage: %.3f ms (new size: %u x %u)\n",
           t1 - t0, new_w, new_h);

    // Save resized image
    WriteImageRGBA("../data/im0_resized.png", rgba_small, new_w, new_h);

    // Convert to grayscale
    t0 = get_time_ms();
    unsigned char* gray = GrayScaleImage(rgba_small, new_w, new_h);
    t1 = get_time_ms();
    printf("GrayScaleImage: %.3f ms\n", t1 - t0);

    // Save grayscale image
    WriteGrayImage("../data/im0_gray.png", gray, new_w, new_h);

    // Apply 5x5 filtering on the grayscale image
    t0 = get_time_ms();
    unsigned char* filtered = ApplyFilter(gray, new_w, new_h);
    t1 = get_time_ms();
    printf("ApplyFilter: %.3f ms\n", t1 - t0);
    // Save filtered image 
    WriteGrayImage("../data/im0_filtered.png", filtered, new_w, new_h);

    // Freeing up memory
    free(rgba);
    free(rgba_small);
    free(gray);
    free(filtered);
    
    // OpenCL implementations
    rgba = NULL;
    printf("=== Image Processing Pipeline ===\n");

    // Read image
    t0 = get_time_ms();
    ReadImage("../data/im0.png", &rgba, &w, &h);
    t1 = get_time_ms();
    printf("ReadImage: %.3f ms (size: %u x %u)\n", t1 - t0, w, h);

    // Resize OpenCL
    int scale = 4;
    new_w = w / scale;
    new_h = h / scale;
    unsigned char* out = malloc(new_w * new_h * 4);
    printf("ResizeImage with opencl: \n");
    resize_image_opencl(rgba, out, w, h, new_w, new_h, scale);

    
    WriteImageRGBA("../data/im0_resized_ocl.png", out, new_w, new_h);
    

    // Gray OpenCL
    w = new_w;
    h = new_h;
    unsigned char* out_gray = malloc(w * h * 1);
    printf("Transform to gray scale with opencl: \n");
    toGray_image_opencl(out, out_gray, w, h);

    WriteGrayImage("../data/im0_gray_ocl.png", out_gray, w, h);


    // Filter OpenCL
    unsigned char* out_filtered = malloc(w * h * 1);

    printf("Apply blurring filter to gray image with opencl: \n");

    filter_image_opencl(out_gray, out_filtered, w, h);

    WriteGrayImage("../data/im0_filtered_ocl.png", out_filtered, w, h);

    free(rgba);
    free(out);
    free(out_gray);
    free(out_filtered);



    return 0;
}


