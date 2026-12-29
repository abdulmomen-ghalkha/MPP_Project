# Stereo depth estimation with C, OpenMP and OpenCL

Computes a depth map from a pair of rectified stereo images using zero-mean normalized
cross-correlation (ZNCC). The same algorithm is implemented in C, with optional OpenMP threading
and SIMD, and as OpenCL kernels for the GPU.

Course project for Multiprocessor Programming (521288S), University of Oulu.

| Left input (greyscale) | Depth map, C | Depth map, OpenCL |
|---|---|---|
| ![left image](Phase2_3/data/gray_l.png) | ![depth map from C](Phase2_3/data/depthmap.png) | ![depth map from OpenCL](Phase2_3/data/depthmap_ocl.png) |

Brighter pixels are closer to the camera.

## How it works

1. **Prepare**: read both images, downscale them by 4 (2940x2016 to 735x504) and convert them to greyscale.
2. **Match**: for every pixel, compare a window in one image with windows shifted by 0 to 64 pixels in
   the other, and keep the shift (disparity) with the highest ZNCC. This is done left to right and right to left.
3. **Cross-check**: set a pixel to zero where the two disparity maps differ by more than 5.
4. **Fill occlusions**: replace zero pixels with the median of their valid 3x3 neighbours. Larger holes stay black.
5. **Normalize** the result to 0-255 and save it.

Steps 2 to 4 exist both in C and as OpenCL kernels.

## Results

Time to compute both disparity maps with a 9x9 window and 65 disparity levels, on a laptop with an
AMD Ryzen 5 6600H (12 threads) and an NVIDIA GeForce RTX 3050:

| Version | Matching time | Speed-up |
|---|---|---|
| C, 1 thread, no optimization | 64.5 s | 1x |
| C, 1 thread, `-O3` | 16.5 s | 4x |
| C, 12 threads, `-O3` | 2.8 s | 23x |
| C, 12 threads, `-O3`, `omp simd` | 2.6 s | 25x |
| OpenCL kernels on the GPU | 0.085 s | 760x |

- The GPU kernels are about 30 times faster than the fastest CPU version.
- Creating the OpenCL context, building the kernels and copying data take far longer than the kernels
  themselves. With all of that and post-processing included, the OpenCL version takes 0.46 s.
- `omp simd` adds little, probably because of the border checks inside the window loops.
- The single-thread rows are one run each; the others are medians of 3 to 10 runs.

The C and OpenCL disparity maps agree on all but 2 of 601,776 values away from the side borders, and
those two differ by 1. Near the borders they differ more, because the C version skips shifts that push
the window outside the image, while the kernel uses the part of the window that remains.

All measurements are in [`bench/results.txt`](Phase2_3/bench/results.txt). The timings from an
earlier version are in [`results.txt`](results.txt).

## Build and run

The timing code uses the Windows API, so this builds on Windows. You need GCC with OpenMP, and an OpenCL SDK and driver. Set `OPENCL_INC` and `OPENCL_LIB64` to the
folders with the OpenCL headers and library, then run from a Bash shell (such as Git Bash or MSYS2):

```bash
cd Phase2_3
mkdir -p build
gcc -O3 -fopenmp src/*.c -Iinclude -I"$OPENCL_INC" -L"$OPENCL_LIB64" -lOpenCL -o build/stereo
cd build
./stereo
```

Run it from `build`, because the program finds the images and kernels by relative path. The output
images are written to `Phase2_3/data`. A VS Code build task is included in `.vscode/tasks.json`.

The window size for both versions is `WIN_SIZE` in `include/zncc.h`.

To repeat the measurements, build `bench/benchmark.c` instead of `src/main.c`, again from `Phase2_3`:

```bash
gcc -O3 -fopenmp bench/benchmark.c $(ls src/*.c | grep -v main.c) -Iinclude -I"$OPENCL_INC" -L"$OPENCL_LIB64" -lOpenCL -o build/benchmark
cd build
./benchmark cpu 1 1 5    # OpenMP on, SIMD on, 5 runs
./benchmark ocl 10       # OpenCL, 10 runs
./benchmark check        # compare the C and OpenCL outputs
```

## Files

| Path in `Phase2_3` | Content |
|---|---|
| `src/main.c` | runs the C pipeline, then the OpenCL one |
| `src/zncc.c` | matching, cross-check and occlusion filling in C |
| `src/matrix_opencl.c` | host code that runs and times the OpenCL kernels |
| `src/opencl_utils.c` | platform, device and program setup |
| `kernels/` | OpenCL kernels |
| `bench/` | benchmark program and its results |
| `data/` | input images, calibration and results |

PNG files are read and written with [LodePNG](https://github.com/lvandeve/lodepng).
