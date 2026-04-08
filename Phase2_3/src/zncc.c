#include "zncc.h"
#include <math.h>
#include <stdlib.h>

float CalcZNCC(
    unsigned char* left,
    unsigned char* right,
    int width,
    int height,
    int x,
    int y,
    int d,
    int direction,
    bool simd) {
        float meanL = 0;
        float meanR = 0;
        int count = 0;

        for(int j=-HALF_WIN;j<=HALF_WIN;j++)
        {
            #pragma omp simd reduction(+:meanL, meanR, count) if(simd)
            for(int i=-HALF_WIN;i<=HALF_WIN;i++)
            {
                
                int xl, yl, xr, yr;

                if(direction == 0) // LEFT disparity
                {
                    xl = x + i;
                    yl = y + j;
                    xr = x + i - d;
                    yr = y + j;
                }
                else // RIGHT disparity
                {
                    xl = x + i + d;
                    yl = y + j;
                    xr = x + i;
                    yr = y + j;
                }

                if(xl<0||xl>=width||yl<0||yl>=height) continue;
                if(xr<0||xr>=width||yr<0||yr>=height) continue;

                meanL += left[yl*width + xl];
                meanR += right[yr*width + xr];
                count++;
            }
        }

        if(count == 0) return -1;

        meanL /= count;
        meanR /= count;
        float num = 0;
        float denomL = 0;
        float denomR = 0;

        for(int j=-HALF_WIN;j<=HALF_WIN;j++)
        {
            #pragma omp simd reduction(+:num, denomL, denomR) if(simd)
            for(int i=-HALF_WIN;i<=HALF_WIN;i++)
            {

                int xl, yl, xr, yr;

                if(direction == 0) // LEFT disparity
                {
                    xl = x + i;
                    yl = y + j;
                    xr = x + i - d;
                    yr = y + j;
                }
                else // RIGHT disparity
                {
                    xl = x + i + d;
                    yl = y + j;
                    xr = x + i;
                    yr = y + j;
                }
                if(xl<0||xl>=width||yl<0||yl>=height) continue;
                if(xr<0||xr>=width||yr<0||yr>=height) continue;

                float L = left[yl*width + xl] - meanL;
                float R = right[yr*width + xr] - meanR;

                num += L * R;
                denomL += L * L;
                denomR += R * R;
            }
        }

        float denom = sqrt(denomL * denomR);

        if(denom < 1e-5) return -1;
        return num / denom;
}

void ComputeDisparity(
    unsigned char* left,
    unsigned char* right,
    int width,
    int height,
    int max_disp,
    unsigned char* disparity,
    int direction,
    bool openmp,
    bool simd){

    #pragma omp parallel for collapse(2) if(openmp)
    for(int y=0;y<height;y++)
    {
        for(int x=0;x<width;x++)
        {
            float bestZNCC = -9999;
            int bestDisp = 0;

            for(int d = 0; d < max_disp; d++) {

                if(direction == 0) // LEFT
                {
                    if(x - d - HALF_WIN < 0) break;
                }
                else // RIGHT
                {
                    if(x + d + HALF_WIN >= width) break;
                }

                float zncc = CalcZNCC(left,right,width,height,x,y,d, direction, simd);

                if(zncc > bestZNCC)
                {
                    bestZNCC = zncc;
                    bestDisp = d;
                }
            }

            disparity[y*width + x] = bestDisp;
        }
    }
}

void CrossCheck(
    unsigned char* dispL,
    unsigned char* dispR,
    int width,
    int height,
    int threshold,
    unsigned char* output,
    bool openmp,
    bool simd)
{   
    #pragma omp parallel for collapse(2) if(openmp)
    for(int y=0;y<height;y++)
    {
        //#pragma omp simd if(simd)
        for(int x=0;x<width;x++)
        {
            int d = dispL[y*width+x];
            int xr = x - d;

            if(xr < 0)
            {
                output[y*width+x] = 0;
                continue;
            }

            int dr = dispR[y*width + xr];

            if(abs(d - dr) > threshold)
                output[y*width+x] = 0;
            else
                output[y*width+x] = d;
        }
    }
}

void OcclusionFill(
    unsigned char* disparity,
    int width,
    int height,
    bool openmp) {

        #pragma omp parallel for collapse(2) if(openmp)
        for(int y=0;y<height;y++)
        {
            for(int x=0;x<width;x++)
            {
                if(disparity[y*width+x] == 0)
                {
                    int left = x-1;
                    int right = x+1;

                    while(left >=0)
                    {
                        if(disparity[y*width+left] != 0)
                        {
                            disparity[y*width+x] =
                            disparity[y*width+left];
                            break;
                        }
                        left--;
                    }

                    while(right < width && disparity[y*width+x]==0)
                    {
                        if(disparity[y*width+right] != 0)
                        {
                            disparity[y*width+x] =
                            disparity[y*width+right];
                            break;
                        }
                        right++;
                    }
                }
            }
        }
}


int compare(const void* a, const void* b)
{
    return (*(int*)a - *(int*)b);
}

void OcclusionFillMedian(
    unsigned char* disparity,
    int width,
    int height,
    bool openmp
)
{
    
    int window = 1; // 3x3 window
    int max_neighbors = 9;
    int values[9];

    for(int y = 0; y < height; y++)
    {
        for(int x = 0; x < width; x++)
        {
            if(disparity[y*width + x] == 0)
            {
                int count = 0;
                #pragma omp parallel for collapse(2) if(openmp)
                for(int dy = -window; dy <= window; dy++)
                {
                    for(int dx = -window; dx <= window; dx++)
                    {
                        int nx = x + dx;
                        int ny = y + dy;

                        if(nx >= 0 && nx < width &&
                           ny >= 0 && ny < height)
                        {
                            unsigned char d =
                                disparity[ny*width + nx];

                            if(d != 0)
                            {
                                values[count++] = d;
                            }
                        }
                    }
                }

                if(count > 0)
                {
                    qsort(values, count,
                          sizeof(int), compare);

                    disparity[y*width + x] =
                        values[count/2]; // median
                }
            }
        }
    }
}



void Normalize(
    unsigned char* disp,
    int size,
    int max_disp)
{
    for(int i=0;i<size;i++)
        disp[i] = (disp[i]*255)/max_disp;
}