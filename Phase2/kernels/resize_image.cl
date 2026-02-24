__kernel void resize_image(
    __global const uchar* rgba,
    __global uchar* out,
    int w, int h,
    int new_w, int new_h, int scale) {
        int x = get_global_id(0);
        int y = get_global_id(1);

        int src_x = x * 4; // To move every RGBA units
        int src_y = y * 4;

        int src_idx = scale * (w * src_y + src_x);
        int dst_idx = 4 * (new_w * y + x);

        out[dst_idx + 0] = rgba[src_idx + 0];
        out[dst_idx + 1] = rgba[src_idx + 1];
        out[dst_idx + 2] = rgba[src_idx + 2];
        out[dst_idx + 3] = rgba[src_idx + 3];

    }