#ifndef MATRIX_OPENCL_H
#define MATRIX_OPENCL_H

void add_matrix_opencl(float* A, float* B, float* C, int size);



void resize_image_opencl(unsigned char* A, unsigned char* out, int w, int h, 
    int new_w, int new_h, int scale);


void toGray_image_opencl(unsigned char* A, unsigned char* out, int w, int h);


void filter_image_opencl(unsigned char* A, unsigned char* out, int w, int h);

void compute_disparity_opencl(unsigned char* L, unsigned char* R, unsigned char* out, int w, int h, int half_wind,
    int max_disp, int direction);

void  cross_check_opencl(unsigned char* dispL, unsigned char* dispR, unsigned char* out, int w, int h, int threshold);

void occlusion_fill_median_opencl(unsigned char* disparity, unsigned char* out, int w, int h);

#endif

