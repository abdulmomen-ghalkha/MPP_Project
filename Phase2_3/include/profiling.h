#ifndef PROFILING_H 
#define PROFILING_H


#include <CL/cl.h>

double get_time_ms(void);

double get_event_time_ms(cl_event event);

#endif