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
    char name_data[128], ext_data[4096];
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
        devices = (cl_device_id *) malloc(sizeof(cl_device_id) * num_devices);
        
        clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, num_devices,
            devices, NULL);
        
        for (j=0; j < num_devices; j++) {
            err = clGetDeviceInfo(devices[j], CL_DEVICE_NAME, 
                sizeof(name_data), name_data, NULL);

            if (err < 0) {
                perror("Couldn't read the name of the device.");
                exit(1);
            }
            
            clGetDeviceInfo(devices[j], CL_DEVICE_ADDRESS_BITS, 
                sizeof(ext_data), &addr_data, NULL);

            clGetDeviceInfo(devices[j], CL_DEVICE_EXTENSIONS, 
                sizeof(ext_data), ext_data, NULL);
            printf("Name: %s \nADRESS_WIDTH: %u\nEXTENSIONS: %s\n",
                name_data, addr_data, ext_data);
        }
    }

    free(platforms);
    free(devices);

    return 0;
}