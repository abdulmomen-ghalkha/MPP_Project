#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "matrix_host.h"
#include "matrix_opencl.h"
#include "profiling.h"
#include "opencl_utils.h"
#include "utils.h"
// ---------------------
#include "zncc.h"


int main() {

    
    double t0;
    double t1;


    unsigned w, h;    

    unsigned new_w;
    unsigned new_h;
   
    int scale = 4;
    int window_size = 3;
    int half_window = window_size / 2;
    printf("window sizes =  %d,   %d\n", window_size, half_window);
    // optimization flags
    bool openmp = true;
    bool simd = true;
    //--------------------------------        
    unsigned char* rgba = NULL;
    printf("=== Image Processing Pipeline ===\n");
    ReadImage("../data/im0.png", &rgba, &w, &h);

    new_w = w / scale;
    new_h = h / scale;

    printf("=== ZNCC Depth Estimation (Sequential) ===\n");

    int max_disp = 260 / 4; // scale disparity
    printf("Using MAX_DISP = %d\n", max_disp);

    int img_size = new_w * new_h;

    unsigned char* disp_left  = malloc(img_size);
    unsigned char* disp_right = malloc(img_size);
    unsigned char* disp_checked = malloc(img_size);


    // Load left image
    unsigned char* rgba_l = NULL;
    unsigned char* rgba_l_small;
    unsigned char* gray_l;

    unsigned wl, hl;

    ReadImage("../data/im0.png", &rgba_l, &wl, &hl);

    rgba_l_small = ResizeImage(rgba_l, wl, hl, new_w, new_h);
    gray_l = GrayScaleImage(rgba_l_small, new_w, new_h);
    free(rgba_l);
    free(rgba_l_small);



    // Load right image
    unsigned char* rgba_r = NULL;
    unsigned char* rgba_r_small;
    unsigned char* gray_r;

    unsigned wr, hr;

    ReadImage("../data/im1.png", &rgba_r, &wr, &hr);

    rgba_r_small = ResizeImage(rgba_r, wr, hr, new_w, new_h);
    gray_r = GrayScaleImage(rgba_r_small, new_w, new_h);

    free(rgba_r);
    free(rgba_r_small);

    printf("Computing LEFT disparity map...\n");

    t0 = get_time_ms();

    ComputeDisparity(
        gray_l,        // left image
        gray_r,      // right image
        new_w,
        new_h,
        max_disp,
        disp_left,
        0, // direction 0
        openmp,
        simd
    );


    // debugging left disparities
    //for(int i=0;i<100;i++)
    //    printf("%d ", disp_left[i]);

    printf("\n");
    printf("Computing RIGHT disparity map...\n");

    ComputeDisparity(
        gray_l,
        gray_r,
        new_w,
        new_h,
        max_disp,
        disp_right,
        1, // direction 1
        openmp,
        simd
    );
    
    // debugging right disparities
    //for(int i=0;i<100;i++)
    //    printf("%d ", disp_right[i]);

    printf("\n");
    t1 = get_time_ms();
    printf("ZNCC computation time: %.3f ms\n", t1 - t0);


    // Save raw disparity
    WriteGrayImage("../data/disp_left_raw.png", disp_left, new_w, new_h);
    WriteGrayImage("../data/disp_right_raw.png", disp_right, new_w, new_h);
    int maxv = 0;

    for(int i=0;i<new_w * new_h;i++)
        if(disp_left[i] > maxv)
            maxv = disp_left[i];

    printf("Max disparity found in Left: %d\n", maxv);
    
    maxv = 0;

    for(int i=0;i<new_w * new_h;i++)
        if(disp_right[i] > maxv)
            maxv = disp_right[i];

    printf("Max disparity found in Right: %d\n", maxv);
    
    printf("Applying CrossCheck...\n");
    
    
    t0 = get_time_ms();

    CrossCheck(
        disp_left,
        disp_right,
        new_w,
        new_h,
        5,
        disp_checked,
        openmp,
        simd
    );

    t1 = get_time_ms();
    printf("Cross check time: %.3f ms\n", t1 - t0);

    WriteGrayImage("../data/disp_crosscheck.png", disp_checked, new_w, new_h);


    printf("Applying Occlusion Filling...\n");

    // OcclusionFill(
    t0 = get_time_ms();
    OcclusionFillMedian(
        disp_checked,
        new_w,
        new_h,
        openmp
    );
    t1 = get_time_ms();
    printf("Occulusion time: %.3f ms\n", t1 - t0);


    // Normalize to 0-255
    #pragma omp parallel for simd if(openmp && simd)
    for(int i=0;i<img_size;i++)
        disp_checked[i] = (disp_checked[i] * 255) / max_disp;


    
    WriteGrayImage("../data/depthmap.png", disp_checked, new_w, new_h);

    printf("Depth map saved to depthmap.png\n");

    // ---------------------------------------------------------
    printf("=================================\n");
    printf("OpenCL Imlementation\n");

    // OpenCL implementation
    unsigned char* out_disparity_left = malloc(new_w * new_h * 1);
    unsigned char* out_disparity_right = malloc(new_w * new_h * 1);
    printf("Finding left disparity: \n");
    half_window = 3;

    compute_disparity_opencl(gray_l, gray_r, out_disparity_left, new_w, new_h, half_window, max_disp, 0);
    compute_disparity_opencl(gray_l, gray_r, out_disparity_right, new_w, new_h, half_window, max_disp, 1);

    WriteGrayImage("../data/gray_l.png", gray_l, new_w, new_h);
    WriteGrayImage("../data/gray_r.png", gray_r, new_w, new_h);
    // debugging
    //for(int i=0;i<100;i++)
    //    printf("%d ", disp_left[i]);

    //printf("\n");


    WriteGrayImage("../data/im0_disp_left_raw_ocl.png", out_disparity_left, new_w, new_h);
    unsigned char* out_disparity_left_host = malloc(new_w * new_h * 1);
    Host_ComputeDisparity(gray_l, gray_r, out_disparity_left_host, new_w, new_h, half_window, max_disp, 0);

    WriteGrayImage("../data/im0_disp_left_raw_host.png", out_disparity_left_host, new_w, new_h);
    // debugging
    //for(int i=0;i<100;i++)
    //    printf("%d ", out_disparity_left_host[i]);

    unsigned char* out_disp_checked = malloc(new_w * new_h * 1);

    cross_check_opencl(out_disparity_left, out_disparity_right, out_disp_checked, new_w, new_h, 5);

    WriteGrayImage("../data/disp_check_ocl.png", out_disp_checked, new_w, new_h);

    unsigned char* out_disp_filterd = malloc(new_w * new_h * 1);

    occlusion_fill_median_opencl(out_disp_checked, out_disp_filterd, new_w, new_h);

    WriteGrayImage("../data/out_disp_filterd_ocl.png", out_disp_filterd, new_w, new_h);

    for(int i=0;i<img_size;i++)
        out_disp_filterd[i] = (out_disp_filterd[i] * 255) / max_disp;

    WriteGrayImage("../data/depthmap_ocl.png", out_disp_filterd, new_w, new_h);

    free(rgba);
    free(gray_r);
    free(gray_l);
    free(disp_left);
    free(disp_right);
    free(disp_checked);
    free(out_disparity_left);
    free(out_disparity_right);
    free(out_disp_checked);
    free(out_disp_filterd);

    return 0;
}


