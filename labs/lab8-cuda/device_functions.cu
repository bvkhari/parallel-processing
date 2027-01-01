/*
 * File: device_functions.cu
 * Name: Ahmad Nur Bukhari
 * Due Date: 1 Jan 2027, 09:00
 * How to compile & execute:
 *     nvcc -Wno-deprecated-gpu-targets device_functions.cu -o device_functions
 *     ./device_functions              Task 1: host -> global -> device
 *     ./device_functions sync         Task 2: main code before and after
 *                               cudaDeviceSynchronize()
 *     ./device_functions nosync       Task 2: same, but WITHOUT the synchronize call
 *     ./device_functions 1x10         Task 3: <<<1,10>>> (1 block, 10 threads)
 *     ./device_functions 2x5          Task 3: <<<2,5>>>  (2 blocks, 5 threads each)
 *     ./device_functions time         Task 3: times both launches, 10 runs each
 *                               (use: ./device_functions time | grep -v "hello world")
 * Description: This program is a basic CUDA program. The host (main)
 *     calls a __global__ function (kernel), and the kernel calls two
 *     __device__ functions, Device1 and Device2, which print a message
 *     each. Extra modes show what cudaDeviceSynchronize() does and how
 *     <<<1,10>>> differs from <<<2,5>>>.
 *     A line marked "TASK 1" is a line that was added to the given code.
 *
 */
#include <stdio.h>
#include <string.h>
#include <time.h>

__device__ void Device1()
{
  // TASK 1: print a statement saying this is "Device1"
  printf("This is Device1\n");
}

__device__ void Device2()
{
  // TASK 1: print a statement saying this is "Device2"
  printf("This is Device2\n");
}

__global__ void kernel() //calling the Devices
{
  Device1();   // TASK 1: global calls device
  Device2();   // TASK 1: global calls device
}

void sub_Function_in_Host()
{
  kernel<<<1, 1>>>();
  cudaDeviceSynchronize();
  //cudaFree();
}

/* ---- Task 2: lines of code in main before and after the synchronize ---- */
void task2(int use_sync)
{
  printf("main: line A - before the kernel launch\n");
  kernel<<<1, 1>>>();   // the launch returns at once (asynchronous)
  printf("main: line B - after the launch, before cudaDeviceSynchronize\n");
  if (use_sync)
    cudaDeviceSynchronize();   // the host waits here for the GPU to finish
  printf("main: line C - after cudaDeviceSynchronize\n");
}

/* ---- Task 3: many threads print "hello world" ---- */
__global__ void hello()
{
  printf("hello world from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

/* launches <<<blocks, threads>>> and measures the time in milliseconds two ways:
   gpu_ms   = CUDA events (recorded on the GPU, around the kernel only)
   total_ms = host clock, from the launch until cudaDeviceSynchronize()
              returns (this includes getting the printed text back) */
void timed_launch(int blocks, int threads, int quiet, float *gpu_ms, float *total_ms)
{
  cudaEvent_t t0, t1;
  struct timespec h0, h1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  clock_gettime(CLOCK_MONOTONIC, &h0);
  cudaEventRecord(t0);
  hello<<<blocks, threads>>>();
  cudaEventRecord(t1);
  cudaDeviceSynchronize();    // wait for the GPU and flush the printf output
  clock_gettime(CLOCK_MONOTONIC, &h1);
  cudaEventElapsedTime(gpu_ms, t0, t1);
  *total_ms = (h1.tv_sec - h0.tv_sec) * 1000.0f + (h1.tv_nsec - h0.tv_nsec) / 1.0e6f;
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  if (!quiet)
    printf("<<<%d,%d>>> GPU time %.4f ms, total time %.4f ms\n",
           blocks, threads, *gpu_ms, *total_ms);
}

int main(int argc, char *argv[])
{
  const char *mode = (argc > 1) ? argv[1] : "task1";

  if (strcmp(mode, "task1") == 0) {
    sub_Function_in_Host();
  } else if (strcmp(mode, "sync") == 0) {
    task2(1);
  } else if (strcmp(mode, "nosync") == 0) {
    task2(0);
  } else if (strcmp(mode, "1x10") == 0) {
    float g, t;
    timed_launch(1, 10, 0, &g, &t);
  } else if (strcmp(mode, "2x5") == 0) {
    float g, t;
    timed_launch(2, 5, 0, &g, &t);
  } else if (strcmp(mode, "time") == 0) {
    float ga = 0, ta = 0, gb = 0, tb = 0, g1, t1, g2, t2;
    int r;
    timed_launch(1, 10, 1, &g1, &t1);   // warm-up (first launch is slow), not counted
    for (r = 1; r <= 10; r++) {
      timed_launch(1, 10, 1, &g1, &t1);
      timed_launch(2, 5, 1, &g2, &t2);
      ga += g1; ta += t1; gb += g2; tb += t2;
      printf("run %2d: <<<1,10>>> GPU %.4f total %.4f ms | <<<2,5>>> GPU %.4f total %.4f ms\n",
             r, g1, t1, g2, t2);
    }
    printf("average: <<<1,10>>> GPU %.4f total %.4f ms | <<<2,5>>> GPU %.4f total %.4f ms\n",
           ga / 10, ta / 10, gb / 10, tb / 10);
  } else {
    printf("Usage: %s [sync|nosync|1x10|2x5|time]\n", argv[0]);
    return 1;
  }
  return 0;
}
