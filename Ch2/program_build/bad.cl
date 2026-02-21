kernel void bad(global float *a,
                   global float *b,
                   global float *c) {
   
   *c = *a + *b;
}