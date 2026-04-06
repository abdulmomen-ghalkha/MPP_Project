__kernel void add_matrix(__global float* A,
                         __global float* B,
                         __global float* C,
                         int size)
{
    int id = get_global_id(0);
    C[id] = A[id] + B[id];
}
