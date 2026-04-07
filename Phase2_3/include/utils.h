#ifndef UTILS_H

#define UTILS_H


void ReadImage(const char* filename, 
    unsigned char** out_image, 
    unsigned* out_w, 
    unsigned* out_h);


unsigned char* ResizeImage(const unsigned char* rgba, 
    unsigned w, unsigned h, unsigned new_w, unsigned new_h);


unsigned char* GrayScaleImage(const unsigned char* rgba, 
    unsigned w, unsigned h);


void WriteGrayImage(const char* filename,
            const unsigned char* image,
            unsigned w, unsigned h);

void WriteImageRGBA(const char* filename,
        const unsigned char* rgba,
        unsigned w, unsigned h);

unsigned char* ApplyFilter(const unsigned char* gray,
                           unsigned w, unsigned h);


// ----------------------------------------------
// ----------------- debugging ------------------
typedef unsigned char uchar;

float CalcZNCC_Pixel(
    const uchar* left,
    const uchar* right,
    int width,
    int height,
    int x,
    int y,
    int d,
    int direction,
    int HALF_WIN); 
void Host_ComputeDisparity(
    const uchar* left,
    const uchar* right,
    uchar* disparity,
    int width,
    int height,
    int HALF_WIN,
    int max_disp,
    int direction);       
#endif