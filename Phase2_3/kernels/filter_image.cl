__kernel void filter_image(
    __global const uchar* gray_image,
    __global uchar* out,
    int w, int h) {

    int x = get_global_id(0);
    int y = get_global_id(1);


    int radius = 2;
    int sum = 0;
    int count = 0;

    for (int dy = -radius; dy <= radius; dy++)
    {
        int yy = y + dy;
        if (yy < 0 || yy >= h) continue;

        for (int dx = -radius; dx <= radius; dx++)
        {
            int xx = x + dx;
            if (xx < 0 || xx >= w) continue;

            sum += gray_image[yy * w + xx];
            count++;
        }
    }

    out[y * w + x] = (uchar)(sum / count);
}