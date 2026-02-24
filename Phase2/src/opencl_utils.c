#include "opencl_utils.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char* read_file(const char* filename, size_t* length_out) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open file: %s\n", filename);
        exit(EXIT_FAILURE);
    }

    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    rewind(f);

    if (len < 0) {
        fprintf(stderr, "ftell failed for: %s\n", filename);
        fclose(f);
        exit(EXIT_FAILURE);
    }

    char* buffer = (char*)malloc((size_t)len + 1);
    if (!buffer) {
        fprintf(stderr, "Out of host memory reading: %s\n", filename);
        fclose(f);
        exit(EXIT_FAILURE);
    }

    size_t read = fread(buffer, 1, (size_t)len, f);
    fclose(f);

    if (read != (size_t)len) {
        fprintf(stderr, "Short read on: %s\n", filename);
        free(buffer);
        exit(EXIT_FAILURE);
    }

    buffer[len] = '\0';
    if (length_out) *length_out = (size_t)len;
    return buffer;
}

void check_cl_error(cl_int err, const char* msg) {
    if (err != CL_SUCCESS) {
        fprintf(stderr, "OpenCL error %d: %s\n", err, msg);
        exit(EXIT_FAILURE);
    }
}

cl_platform_id select_platform(void) {
    cl_uint num_platforms = 0;
    cl_int err = clGetPlatformIDs(0, NULL, &num_platforms);
    check_cl_error(err, "clGetPlatformIDs (count)");

    if (num_platforms == 0) {
        fprintf(stderr, "No OpenCL platforms found.\n");
        exit(EXIT_FAILURE);
    }

    cl_platform_id* platforms = (cl_platform_id*)malloc(num_platforms * sizeof(cl_platform_id));
    err = clGetPlatformIDs(num_platforms, platforms, NULL);
    check_cl_error(err, "clGetPlatformIDs (list)");

    // For now: just pick the first platform
    cl_platform_id chosen = platforms[0];

    // Optional: print platform name
    char name[256];
    err = clGetPlatformInfo(chosen, CL_PLATFORM_NAME, sizeof(name), name, NULL);
    //if (err == CL_SUCCESS) {
    //    printf("Using platform: %s\n", name);
    //}

    free(platforms);
    return chosen;
}

cl_device_id select_device(cl_platform_id platform) {
    cl_uint num_devices = 0;
    cl_int err;

    // Prefer GPU
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
    if (err != CL_SUCCESS || num_devices == 0) {
        // Fallback to CPU
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 0, NULL, &num_devices);
        check_cl_error(err, "clGetDeviceIDs (CPU fallback)");
    }

    cl_device_id* devices = (cl_device_id*)malloc(num_devices * sizeof(cl_device_id));
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, num_devices, devices, NULL);
    check_cl_error(err, "clGetDeviceIDs (list)");

    cl_device_id chosen = devices[0];

    // Optional: print device name
    char name[256];
    err = clGetDeviceInfo(chosen, CL_DEVICE_NAME, sizeof(name), name, NULL);
    //if (err == CL_SUCCESS) {
    //    printf("Using device:   %s\n", name);
    //}

    free(devices);
    return chosen;
}

cl_context create_context(cl_platform_id platform, cl_device_id device) {
    cl_int err;

    cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM, (cl_context_properties)platform,
        0
    };

    cl_context ctx = clCreateContext(props, 1, &device, NULL, NULL, &err);
    check_cl_error(err, "clCreateContext");
    return ctx;
}

cl_command_queue create_command_queue(cl_context context, cl_device_id device) {
    cl_int err;

    // OpenCL 1.2 style with profiling enabled
    cl_command_queue queue =
        clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    check_cl_error(err, "clCreateCommandQueue (profiling)");
    return queue;
}

cl_program build_program_from_file(cl_context context,
                                   cl_device_id device,
                                   const char* filename) {
    size_t src_len = 0;
    char* src = read_file(filename, &src_len);

    cl_int err;
    const char* src_ptr = src;
    cl_program program = clCreateProgramWithSource(context, 1, &src_ptr, &src_len, &err);
    free(src);
    check_cl_error(err, "clCreateProgramWithSource");

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        // Print build log
        size_t log_size = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);

        char* log = (char*)malloc(log_size + 1);
        if (log) {
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
            log[log_size] = '\0';
            fprintf(stderr, "Build log for %s:\n%s\n", filename, log);
            free(log);
        }
        check_cl_error(err, "clBuildProgram");
    }

    return program;
}

ocl_env_t ocl_create_env_from_file(const char* program_path) {
    ocl_env_t env;
    env.platform = select_platform();
    env.device   = select_device(env.platform);
    env.context  = create_context(env.platform, env.device);
    env.queue    = create_command_queue(env.context, env.device);


    cl_program program = build_program_from_file(env.context, env.device, program_path);
    clReleaseProgram(program);

    return env;
}

ocl_env_t ocl_create_env(void) {
    ocl_env_t env;
    env.platform = select_platform();
    env.device   = select_device(env.platform);
    env.context  = create_context(env.platform, env.device);
    env.queue    = create_command_queue(env.context, env.device);

    return env;
}


void print_platform_info(ocl_env_t env) {
    cl_uint num_platforms = 0;
    clGetPlatformIDs(0, NULL, &num_platforms);

    printf("\n=== Platform Information ===\n");
    printf("%-35s %u\n", "Number of platforms detected:", num_platforms);

    cl_platform_id platform = env.platform;
    char buffer[1024];

    clGetPlatformInfo(platform, CL_PLATFORM_VENDOR, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Platform vendor:", buffer);

    clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Platform name:", buffer);

    clGetPlatformInfo(platform, CL_PLATFORM_PROFILE, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Platform profile:", buffer);

    clGetPlatformInfo(platform, CL_PLATFORM_VERSION, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Platform version:", buffer);
}

void print_device_info(ocl_env_t env) {
    cl_platform_id platform = env.platform;

    cl_uint num_devices = 0;
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, NULL, &num_devices);

    printf("\n=== Device Information ===\n");
    printf("%-35s %u\n", "Number of devices detected:", num_devices);

    cl_device_id device = env.device;
    char buffer[1024];
    cl_uint compute_units;

    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Device name:", buffer);

    clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Device hardware version:", buffer);

    clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Device driver version:", buffer);

    clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, sizeof(buffer), buffer, NULL);
    printf("%-35s %s\n", "Device OpenCL C version:", buffer);

    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, NULL);
    printf("%-35s %u\n", "Device parallel compute units:", compute_units);
}

#include <stdio.h>
#include <stdlib.h>
#include "opencl_utils.h"

void print_program_build_log(cl_program program, cl_device_id device)
{
    cl_int err;
    size_t log_size = 0;

    // Query log size
    err = clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                0, NULL, &log_size);
    if (err != CL_SUCCESS) {
        printf("Failed to get build log size (err=%d)\n", err);
        return;
    }

    // Allocate buffer
    char* log = (char*)malloc(log_size);
    if (!log) {
        printf("Failed to allocate memory for build log\n");
        return;
    }

    // Get the actual log
    err = clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                log_size, log, NULL);
    if (err != CL_SUCCESS) {
        printf("Failed to get build log (err=%d)\n", err);
        free(log);
        return;
    }

    // Print it
    printf("=== OpenCL Program Build Log ===\n%s\n", log);

    free(log);
}
