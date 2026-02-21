kernel void good(global floats *a,
                   global floats *b,
                   global floats *c) {
   
   *c = *a + *b;
}