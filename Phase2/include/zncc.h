#ifndef ZNCC_H
#define ZNCC_H

#define WIN_SIZE 9
#define HALF_WIN (WIN_SIZE/2)

#define MAX_DISP 64
#define CROSS_CHECK_THRESH 8

float CalcZNCC(
    unsigned char* left,
    unsigned char* right,
    int width,
    int height,
    int x,
    int y,
    int d,
    int direction
);

void ComputeDisparity(
    unsigned char* left,
    unsigned char* right,
    int width,
    int height,
    int max_disp,
    unsigned char* disparity,
    int direction
);

void CrossCheck(
    unsigned char* dispL,
    unsigned char* dispR,
    int width,
    int height,
    int threshold,
    unsigned char* output
);

void OcclusionFill(
    unsigned char* disparity,
    int width,
    int height
);

#endif