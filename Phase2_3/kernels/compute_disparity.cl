__kernel void compute_disparity(
    __global const uchar* left,
    __global const uchar* right,
    __global uchar* disparity,
    int width,
    int height,
    int HALF_WIN,
    int max_disp,
    int direction) // Passed as a parameter rather than a macro for flexibility
{
    // Map the 2D execution grid to x and y coordinates
    int x = get_global_id(0);
    int y = get_global_id(1);

    // Boundary check to ensure we don't write outside the image dimensions
    if (x >= width || y >= height) {
        return;
    }

    float bestZNCC = -9999.0f;
    int bestDisp = 0;

    for (int d = 0; d < max_disp; d++) {

        // Disparity boundary check
        if (direction == 0) { // LEFT
            if (x - d - HALF_WIN < 0) break;
        } else { // RIGHT
            if (x + d + HALF_WIN >= width) break;
        }

        float meanL = 0.0f;
        float meanR = 0.0f;
        int count = 0;

        // ---- Phase 1: Compute Mean ----
        for (int j = -HALF_WIN; j <= HALF_WIN; j++) {
            for (int i = -HALF_WIN; i <= HALF_WIN; i++) {
                
                int xl, yl, xr, yr;

                if (direction == 0) {
                    xl = x + i;
                    yl = y + j;
                    xr = x + i - d;
                    yr = y + j;
                } else {
                    xl = x + i + d;
                    yl = y + j;
                    xr = x + i;
                    yr = y + j;
                }

                if (xl < 0 || xl >= width || yl < 0 || yl >= height) continue;
                if (xr < 0 || xr >= width || yr < 0 || yr >= height) continue;

                meanL += (float)left[yl * width + xl];
                meanR += (float)right[yr * width + xr];
                count++;
            }
        }

        if (count == 0) continue;

        meanL /= (float)count;
        meanR /= (float)count;
        
        float num = 0.0f;
        float denomL = 0.0f;
        float denomR = 0.0f;

        // ---- Phase 2: Compute ZNCC Numerator and Denominator ----
        for (int j = -HALF_WIN; j <= HALF_WIN; j++) {
            for (int i = -HALF_WIN; i <= HALF_WIN; i++) {

                int xl, yl, xr, yr;

                if (direction == 0) {
                    xl = x + i;
                    yl = y + j;
                    xr = x + i - d;
                    yr = y + j;
                } else {
                    xl = x + i + d;
                    yl = y + j;
                    xr = x + i;
                    yr = y + j;
                }
                
                if (xl < 0 || xl >= width || yl < 0 || yl >= height) continue;
                if (xr < 0 || xr >= width || yr < 0 || yr >= height) continue;

                float L = (float)left[yl * width + xl] - meanL;
                float R = (float)right[yr * width + xr] - meanR;

                num += L * R;
                denomL += L * L;
                denomR += R * R;
            }
        }

        float denom = sqrt(denomL * denomR);
        float zncc = -1.0f;
        
        if (denom >= 1e-5f) {
            zncc = num / denom;
        }

        // ---- Track Best Match ----
        if (zncc > bestZNCC) {
            bestZNCC = zncc;
            bestDisp = d;
        }
    }

    // Write the resulting best disparity to global memory
    disparity[y * width + x] = (uchar)bestDisp;
}