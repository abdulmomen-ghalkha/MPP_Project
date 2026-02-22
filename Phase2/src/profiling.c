#include "profiling.h"
#include <windows.h>


double get_time_ms(void) {
    static LARGE_INTEGER freq;
    static int initialized = 0;

    if (!initialized) {
        QueryPerformanceFrequency(&freq);
        initialized = 1;
    }

    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);

    return (double)counter.QuadPart * 1000.0 / (double)freq.QuadPart;
}



double get_event_time_ms(cl_event event) {
    cl_ulong start = 0, end = 0;

    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START,
                            sizeof(start), &start, NULL);

    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END,
                            sizeof(end), &end, NULL);

    return (double)(end - start) / 1e6;
}
