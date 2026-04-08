__kernel void cross_check(
    __global const uchar* dispL,
    __global const uchar* dispR,
    __global uchar* output,
    const int width,
    const int height,
    const int threshold)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    // Bounds check
    if (x >= width || y >= height)
        return;

    int idx = y * width + x;

    int d = dispL[idx];
    int xr = x - d;

    if (xr < 0)
    {
        output[idx] = 0;
        return;
    }

    int dr = dispR[y * width + xr];

    if (abs(d - dr) > threshold)
        output[idx] = 0;
    else
        output[idx] = (uchar)d;
}