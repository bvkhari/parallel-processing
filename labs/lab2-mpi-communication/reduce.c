/*
 ========================================================
 Name       : Ahmad Nur Bukhari
 Lab        : 2
 ========================================================
 */
// Author: Wes Kendall
// Copyright 2013 www.mpitutorial.com
// This code is provided freely with the tutorials on mpitutorial.com. Feel
// free to modify it for your own use. Any distribution of the code must
// either provide a link to www.mpitutorial.com or keep this header intact.
//
// Program that computes the average of an array of elements in parallel using
// MPI_Reduce.
//

//To run: mpirun -np 5 reduce avg#perprocessor

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>      /* MPI header file */
#include <assert.h>
#include <time.h>

// Creates an array of random numbers. Each number has a value from 0 - 1
float *create_rand_nums(int num_elements) {
  float *rand_nums = (float *)malloc(sizeof(float) * num_elements);  //dynamically allocated float
  assert(rand_nums != NULL);
  int i;
  for (i = 0; i < num_elements; i++) {
    rand_nums[i] = (rand() / (float)RAND_MAX);
  }
  return rand_nums;  //return a pointer to a float,
}

int main(int argc, char** argv) {
  /* exactly one command-line argument is required */
  if (argc != 2) {
    fprintf(stderr, "Usage: avg num_elements_per_proc\n");
    exit(1);
  }

  int num_elements_per_proc = atoi(argv[1]);  //store the user input values

  MPI_Init(NULL, NULL);   // Start up MPI

  int world_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);   // Find out process rank
  int world_size;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);   // Find out number of processes

  // Create a random array of elements on all processes.
  srand(time(NULL)*world_rank);   // Seed the random number generator to get different results each time for each processor
  float *rand_nums = NULL;          //null pointer
  rand_nums = create_rand_nums(num_elements_per_proc);  //create a list of float random numbers

  // Sum the numbers locally
  float local_sum = 0;
  int i;
  for (i = 0; i < num_elements_per_proc; i++) {
    local_sum += rand_nums[i];      //each process has a copy of its own local_sum variable
  }

  // Print the random numbers on each process
  printf("Local sum for process %d - %f, avg = %f\n",
         world_rank, local_sum, local_sum / num_elements_per_proc);

  // Reduce all of the local sums into the global sum
  float global_sum;
  MPI_Reduce(&local_sum, &global_sum, 1, MPI_FLOAT, MPI_SUM, 0,
             MPI_COMM_WORLD); //send local_sum, receive global_sum with size of 1, with mpi operation sum.

  // Print the result
  if (world_rank == 0) {
    printf("Total sum = %f, avg = %f\n", global_sum,
           global_sum / (world_size * num_elements_per_proc));
  }

  // Clean up
  free(rand_nums);

  MPI_Barrier(MPI_COMM_WORLD);  //wait for all processes
  MPI_Finalize();               // Shut down MPI
}
