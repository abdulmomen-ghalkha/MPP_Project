#ifndef MATRIX_OPENCL_H
#define MATRIX_OPENCL_H

void add_matrix_opencl(float* A, float* B, float* C, int size);



void resize_image_opencl(unsigned char* A, unsigned char* out, int w, int h, 
    int new_w, int new_h, int scale);


void toGray_image_opencl(unsigned char* A, unsigned char* out, int w, int h);


void filter_image_opencl(unsigned char* A, unsigned char* out, int w, int h);
#endif

