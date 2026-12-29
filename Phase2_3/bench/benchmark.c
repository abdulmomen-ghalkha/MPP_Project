// Times each stage of the stereo pipeline, without the reference checks in main.c.
// usage: benchmark cpu <openmp 0|1> <simd 0|1> <runs>
//        benchmark ocl <runs>
//        benchmark check          compares the C and OpenCL outputs
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "matrix_host.h"
#include "matrix_opencl.h"
#include "opencl_utils.h"
#include "profiling.h"
#include "utils.h"
#include "zncc.h"

#define DISP (260 / 4)
#define THRESH 5

static unsigned w, h;

static unsigned char* load(const char* path) {
    unsigned char* rgba = NULL;
    unsigned W, H;
    ReadImage(path, &rgba, &W, &H);
    w = W / 4;
    h = H / 4;
    unsigned char* small = ResizeImage(rgba, W, H, w, h);
    unsigned char* gray = GrayScaleImage(small, w, h);
    free(rgba);
    free(small);
    return gray;
}

static void cpu(unsigned char* l, unsigned char* r, unsigned char* dl, unsigned char* dr,
                unsigned char* out, bool omp, bool simd, double t[3]) {
    double a = get_time_ms();
    ComputeDisparity(l, r, w, h, DISP, dl, 0, omp, simd);
    ComputeDisparity(l, r, w, h, DISP, dr, 1, omp, simd);
    double b = get_time_ms();
    CrossCheck(dl, dr, w, h, THRESH, out, omp, simd);
    double c = get_time_ms();
    OcclusionFillMedian(out, w, h, omp);
    double d = get_time_ms();
    t[0] = b - a; t[1] = c - b; t[2] = d - c;
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) return 1;
    unsigned char* l = load("../data/im0.png");
    unsigned char* r = load("../data/im1.png");
    int n = w * h;
    unsigned char *dl = malloc(n), *dr = malloc(n), *out = malloc(n);
    double t[3];

    if (!strcmp(argv[1], "cpu") && argc == 5) {
        int o = atoi(argv[2]), s = atoi(argv[3]), runs = atoi(argv[4]);
        for (int i = 0; i < runs; i++) {
            cpu(l, r, dl, dr, out, o, s, t);
            printf("cpu openmp=%d simd=%d threads=%d match=%.1f cross=%.3f fill=%.3f ms\n",
                   o, s, o ? omp_get_max_threads() : 1, t[0], t[1], t[2]);
        }
    } else if (!strcmp(argv[1], "ocl") && argc == 3) {
        char name[256] = "";
        cl_device_id dev = select_device(select_platform());
        clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
        printf("device: %s\n", name);
        for (int i = 0; i < atoi(argv[2]); i++) {
            double a = get_time_ms();
            compute_disparity_opencl(l, r, dl, w, h, HALF_WIN, DISP, 0);
            compute_disparity_opencl(l, r, dr, w, h, HALF_WIN, DISP, 1);
            cross_check_opencl(dl, dr, out, w, h, THRESH);
            unsigned char* filled = malloc(n);
            occlusion_fill_median_opencl(out, filled, w, h);
            printf("ocl total with setup: %.1f ms\n", get_time_ms() - a);
            free(filled);
        }
    } else if (!strcmp(argv[1], "check")) {
        unsigned char *ref = malloc(n), *gl = malloc(n), *gr = malloc(n), *a = malloc(n), *b = malloc(n);
        cpu(l, r, dl, dr, ref, true, true, t);
        int unstable = 0;
        for (int i = 0; i < 5; i++) {
            cpu(l, r, dl, dr, out, true, true, t);
            unstable += memcmp(ref, out, n) != 0;
        }
        CrossCheck(dl, dr, w, h, THRESH, a, false, false);
        OcclusionFillMedian(a, w, h, false);
        printf("C: repeats that differ: %d of 5, threaded fill equals serial: %s\n",
               unstable, memcmp(ref, a, n) ? "no" : "yes");
        // Same input to both versions of each post-processing stage
        CrossCheck(dl, dr, w, h, THRESH, a, true, true);
        cross_check_opencl(dl, dr, b, w, h, THRESH);
        printf("cross-check C equals OpenCL: %s\n", memcmp(a, b, n) ? "no" : "yes");
        occlusion_fill_median_opencl(a, b, w, h);
        OcclusionFillMedian(a, w, h, true);
        printf("fill C equals OpenCL: %s\n", memcmp(a, b, n) ? "no" : "yes");
        compute_disparity_opencl(l, r, gl, w, h, HALF_WIN, DISP, 0);
        compute_disparity_opencl(l, r, gr, w, h, HALF_WIN, DISP, 1);
        int in = 0, inn = 0, edge = 0, edgen = 0, big = 0, m = DISP + HALF_WIN;
        for (int i = 0; i < n; i++) {
            int x = i % w, bad = (dl[i] != gl[i]) + (dr[i] != gr[i]);
            if (x >= m && x < (int)w - m) { inn += 2; in += bad; big += (abs(dl[i]-gl[i]) > 1) + (abs(dr[i]-gr[i]) > 1); }
            else { edgen += 2; edge += bad; }
        }
        printf("match: interior differs %d of %d (by more than 1: %d), side borders differ %d of %d\n",
               in, inn, big, edge, edgen);
    }
    return 0;
}
