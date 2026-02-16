#include <windows.h>
#include <stdio.h>

double get_time_ms();

int main() {

    double start = get_time_ms();

    Sleep(1000);

    double end = get_time_ms();

    printf("Elapsed: %.3f ms\n", end - start);
}

double get_time_ms() 
{ 
    LARGE_INTEGER freq, start; 
    QueryPerformanceFrequency(&freq); 
    // ticks per second 
    QueryPerformanceCounter(&start); // start timestamp 
    // ---- code you want to measure ---- 
    double time = (double)(start.QuadPart) * 1000.0 / freq.QuadPart; 
    return time; 
}