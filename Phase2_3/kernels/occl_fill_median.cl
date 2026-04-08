__kernel void occlusion_fill_median(
    __global uchar* disparity,
    __global uchar* output,
    const int width,
    const int height)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;

    // If already valid, just copy
    if (disparity[idx] != 0)
    {
        output[idx] = disparity[idx];
        return;
    }

    uchar values[9];
    int count = 0;

    // 3x3 window
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 0 && nx < width &&
                ny >= 0 && ny < height)
            {
                uchar d = disparity[ny * width + nx];

                if (d != 0)
                {
                    values[count++] = d;
                }
            }
        }
    }

    if (count == 0)
    {
        output[idx] = 0;
        return;
    }

    // ---- Simple insertion sort (small N = 9) ----
    for (int i = 1; i < count; i++)
    {
        uchar key = values[i];
        int j = i - 1;

        while (j >= 0 && values[j] > key)
        {
            values[j + 1] = values[j];
            j--;
        }
        values[j + 1] = key;
    }

    // Median
    output[idx] = values[count / 2];
}