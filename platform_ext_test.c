#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <CL/cl.h>

int main() {
    cl_platform_id *platforms;
    cl_uint num_platforms;

    cl_int i, err, platform_idx = -1;

    char *ext_data;
    size_t ext_data_size;
    const char icd_ext[] = "cl_khr_icd";

    err = clGetPlatformIDs(1, NULL, &num_platforms);

    if (err < 0) {
        perror("No platforms are fround.");
        exit(1);
    }
    platforms = (cl_platform_id*) malloc(sizeof(cl_platform_id) * num_platforms);
    clGetPlatformIDs(num_platforms, platforms, NULL);
    
    printf("Number of platforms: %d. \n\n\n", num_platforms);

    for (i=0; i < num_platforms; i++) {

        err = clGetPlatformInfo(platforms[i], CL_PLATFORM_EXTENSIONS, 0, NULL, &ext_data_size);
        if (err < 0) {
            perror("Couldn't read extensions data.");
            exit(1);
        }

        ext_data = (char*) malloc(ext_data_size);
        clGetPlatformInfo(platforms[i], CL_PLATFORM_EXTENSIONS, ext_data_size, ext_data, NULL);
        printf("Platform %d supports extensions: %s\n", i, ext_data);
        if(strstr(ext_data, icd_ext) != NULL) {
            free(ext_data);
            platform_idx = i;
            break;
        }
        free(ext_data);
    }

    if (platform_idx > -1) 
        printf("Platform %d support the %s extension.", platform_idx, icd_ext);
    else
        printf("No platform supports the extension %s.\n", icd_ext);

    free(platforms);
    return 0;

}
