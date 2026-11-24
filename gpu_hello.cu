#include <cstdio>
__global__ void k(){ if(threadIdx.x==0) printf("gpu ok block %d\n", blockIdx.x); }
int main(){ k<<<2,32>>>(); cudaDeviceSynchronize(); printf("done err=%s\n", cudaGetErrorString(cudaGetLastError())); return 0; }
