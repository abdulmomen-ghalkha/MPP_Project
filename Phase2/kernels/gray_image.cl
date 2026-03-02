__kernel void gray_image(
    __global const uchar* rgba,
    __global uchar* out,
    int w, int h) {
        int x = get_global_id(0);
        int y = get_global_id(1);

        int src_idx = (y * w + x) * 4; 
        int dst_idx = y * w + x;

        
        unsigned char gray_pixel = 0.2126f * rgba[src_idx + 0] + 0.7152f * rgba[src_idx + 1] + 0.0722f * rgba[src_idx + 2];
        if (gray_pixel > 255.0f)
            gray_pixel = 255.0f;
        out[dst_idx] = (unsigned char)(gray_pixel + 0.5f);

    }
