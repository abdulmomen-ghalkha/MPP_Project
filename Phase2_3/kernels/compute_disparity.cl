__kernel void compute_disparity(
    __global uchar* left,
    __global uchar* right,
    __global uchar* disparity,
    int width,
    int height,
    int HALF_WIN,
    int max_disp,
    int direction)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    if(x >= width || y >= height) return;
    
    float bestZNCC = -9999.0f;
    int bestDisp = 0;

    for(int d = 0; d < max_disp; d++)
    {
        if(direction == 0)
        {
            if(x - d - HALF_WIN < 0) break;
        }
        else
        {
            if(x + d + HALF_WIN >= width) break;
        }

        float meanL = 0.0f, meanR = 0.0f;
        int count = 0;

        for(int j=-HALF_WIN;j<=HALF_WIN;j++)
        {
            for(int i=-HALF_WIN;i<=HALF_WIN;i++)
            {
                int xl = (direction==0) ? x+i : x+i+d;
                int yl = y + j;
                int xr = (direction==0) ? x+i-d : x+i;
                int yr = y + j;

                if(xl<0||xl>=width||yl<0||yl>=height) continue;
                if(xr<0||xr>=width||yr<0||yr>=height) continue;

                meanL += (float)left[yl*width + xl];
                meanR += (float)right[yr*width + xr];
                count++;
            }
        }

        if(count == 0) continue;

        meanL /= count;
        meanR /= count;

        float num = 0, denomL = 0, denomR = 0;

        for(int j=-HALF_WIN;j<=HALF_WIN;j++)
        {
            for(int i=-HALF_WIN;i<=HALF_WIN;i++)
            {
                int xl = (direction==0) ? x+i : x+i+d;
                int yl = y + j;
                int xr = (direction==0) ? x+i-d : x+i;
                int yr = y + j;

                if(xl<0||xl>=width||yl<0||yl>=height) continue;
                if(xr<0||xr>=width||yr<0||yr>=height) continue;

                float L = (float)left[yl*width + xl] - meanL;
                float R = (float)right[yr*width + xr] - meanR;

                num += L * R;
                denomL += L * L;
                denomR += R * R;
            }
        }

        float denom = sqrt(denomL * denomR);

        if(denom > 1e-5f)
        {
            float zncc = num / denom;

            if(zncc > bestZNCC)
            {
                bestZNCC = zncc;
                bestDisp = d;
            }
        }
    }

    disparity[y*width + x] = bestDisp;
}