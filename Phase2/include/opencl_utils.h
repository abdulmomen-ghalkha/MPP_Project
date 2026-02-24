#ifndef OPENCL_UTILS_H
#define OPENCL_UTILS_H


#include <CL/cl.h>

// Basic OpenCL setup bundle
typedef struct {
    cl_platform_id   platform;
    cl_device_id     device;
    cl_context       context;
    cl_command_queue queue;
} ocl_env_t;

// Error checking helper
void check_cl_error(cl_int err, const char* msg);

// Platform + device selection
cl_platform_id select_platform(void);
cl_device_id  select_device(cl_platform_id platform);

// Context + queue creation (queue with profiling enabled)
cl_context       create_context(cl_platform_id platform, cl_device_id device);
cl_command_queue create_command_queue(cl_context context, cl_device_id device);

// Program creation from .cl file
cl_program build_program_from_file(cl_context context,
                                   cl_device_id device,
                                   const char* filename);

// Convenience: create full environment in one call
ocl_env_t ocl_create_env_from_file(const char* program_path);
ocl_env_t ocl_create_env();


void print_platform_info(ocl_env_t env);

void print_device_info(ocl_env_t env);

void print_program_build_log(cl_program program, cl_device_id device);

#endif // OPENCL_UTILS_H
