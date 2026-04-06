#include "lodepng.h"
#include <stdio.h>
#include <stdlib.h>
void ReadImage(const char* filename,
               unsigned char** out_image,
               unsigned* out_w,
               unsigned* out_h) {
    unsigned error = lodepng_decode32_file(out_image, out_w, out_h, filename);
    if (error) {
        printf("decode error %u: %s\n", error, lodepng_error_text(error));
        exit(1);
    }
}


unsigned char* ResizeImage(const unsigned char* rgba,
                           unsigned w, unsigned h,
                           unsigned new_w, unsigned new_h) {


    unsigned char* out = malloc(new_w * new_h * 4);
    
    for (unsigned y = 0; y < new_h; y++) {
        for (unsigned x = 0; x < new_w; x++) {
            unsigned src_y = y * 4;
            unsigned src_x = x * 4;
            
            const unsigned char* src_px =
                &rgba[4 * (src_y * w + src_x)];
            unsigned char* dst_px =
                &out[4 * (y * new_w + x)];

            dst_px[0] = src_px[0];
            dst_px[1] = src_px[1];
            dst_px[2] = src_px[2];
            dst_px[3] = src_px[3];
        }
    }
    return out;
}

unsigned char* GrayScaleImage(const unsigned char* rgba,
                              unsigned w, unsigned h)
{
    unsigned char* gray = malloc(w * h);
    for (unsigned i = 0; i < w * h; i++) {
        unsigned char r = rgba[4*i + 0];
        unsigned char g = rgba[4*i + 1];
        unsigned char b = rgba[4*i + 2];

        float y = 0.2126f*r + 0.7152f*g + 0.0722f*b;
        if (y < 0) y = 0;
        if (y > 255) y = 255;

        // Rounding to neareast integer
        gray[i] = (unsigned char)(y + 0.5f);
    }
    return gray;
}

void WriteGrayImage(const char* filename,
                const unsigned char* image,
                unsigned w, unsigned h)
{
    unsigned char* rgba = malloc(w * h * 4);
    for (unsigned i = 0; i < w * h; i++) {
        unsigned char v = image[i];
        rgba[4*i + 0] = v;
        rgba[4*i + 1] = v;
        rgba[4*i + 2] = v;
        rgba[4*i + 3] = 255;
    }

    unsigned error = lodepng_encode32_file(filename, rgba, w, h);
    if (error) {
        printf("encode error %u: %s\n", error, lodepng_error_text(error));
    }
    free(rgba);
}

void WriteImageRGBA(const char* filename,
                    const unsigned char* rgba,
                    unsigned w, unsigned h)
{
    unsigned error = lodepng_encode32_file(filename, rgba, w, h);
    if (error)
        printf("encode error %u: %s\n", error, lodepng_error_text(error));
}

unsigned char* ApplyFilter(const unsigned char* gray,
                           unsigned w, unsigned h)
{
    unsigned char* out = malloc(w * h);
    int radius = 2; // 5x5

    for (unsigned y = 0; y < h; y++) {
        for (unsigned x = 0; x < w; x++) {
            int sum = 0;
            int count = 0;
            for (int dy = -radius; dy <= radius; dy++) {
                int yy = (int)y + dy;
                if (yy < 0 || yy >= (int)h) continue;
                for (int dx = -radius; dx <= radius; dx++) {
                    int xx = (int)x + dx;
                    if (xx < 0 || xx >= (int)w) continue;
                    sum += gray[yy * w + xx];
                    count++;
                }
            }
            out[y * w + x] = (unsigned char)(sum / count);
        }
    }
    return out;
}

