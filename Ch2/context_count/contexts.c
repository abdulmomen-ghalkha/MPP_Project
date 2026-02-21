#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <CL/cl.h>


int main() {

    cl_platform_id *platforms;
    cl_uint num_platforms;
    cl_device_id *devices;
    cl_uint num_devices, addr_data;
    cl_int i, j, err;
    cl_context context;
    cl_uint ref_count;
    

    // Checking Platforms
    err = clGetPlatformIDs(2, NULL, &num_platforms);
    
    if (err < 0) {
        perror("Coundt find any platform");
        exit(1);
    }
    printf("Number of platforms: %d\n", num_platforms);

    platforms = (cl_platform_id *) malloc(sizeof(cl_platform_id) * num_platforms);
    clGetPlatformIDs(num_platforms, platforms, NULL);
    for (i=0; i < num_platforms; i++) {
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL,
            1, NULL, &num_devices);

        if (err < 0) {
            perror("Couldn't get devices for platform.");
            exit(1);
        }

        printf("Number of devices: %u\n", num_devices);
        devices = (cl_device_id *) malloc(sizeof(cl_device_id) * num_devices);
        


        clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, num_devices,
            devices, NULL);
        
        context = clCreateContext(NULL, num_devices, devices, NULL, NULL, &err);
        
        if (err < 0) {
            perror("Couldn't create a context from devices");
            exit(1);
        }
        err = clGetContextInfo(context, CL_CONTEXT_REFERENCE_COUNT, 
                                sizeof(ref_count), &ref_count, NULL);

        if (err < 0) {
            perror("Couldn't read the reference");
            exit(1);
        }
        printf("Initial value of the reference count: %u\n", ref_count);
        clRetainContext(context);                             
        clGetContextInfo(context, CL_CONTEXT_REFERENCE_COUNT,       
                        sizeof(ref_count), &ref_count, NULL); 

        printf("Reference count: %u\n", ref_count);           
        clReleaseContext(context);                            
        clGetContextInfo(context, CL_CONTEXT_REFERENCE_COUNT, 
            sizeof(ref_count), &ref_count, NULL);           
        printf("Reference count: %u\n", ref_count);           
        clReleaseContext(context);


    }

    free(platforms);
    free(devices);

    return 0;
}