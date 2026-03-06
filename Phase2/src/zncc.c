#include "zncc.h"
#include <math.h>
float CalcZNCC(
    unsigned char* left,
    unsigned char* right,
    int width,
    int height,
    int x,
    int y,
    int d,
    int direction) {
        float meanL = 0;
        float meanR = 0;
        int count = 0;

        for(int j=-HALF_WIN;j<=HALF_WIN;j++)
        {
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
    int direction){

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

                float zncc = CalcZNCC(left,right,width,height,x,y,d, direction);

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
    unsigned char* output)
{
    for(int y=0;y<height;y++)
    {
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
    int height)
{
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

void Normalize(
    unsigned char* disp,
    int size,
    int max_disp)
{
    for(int i=0;i<size;i++)
        disp[i] = (disp[i]*255)/max_disp;
}