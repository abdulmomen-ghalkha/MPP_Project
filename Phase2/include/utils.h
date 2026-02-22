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
#endif