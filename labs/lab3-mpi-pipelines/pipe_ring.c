/*
 * File: pipe_ring.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 30 October 2026, 0900 hrs
 * How to compile & execute:
 *     mpicc -Wall -Wextra pipe_ring.c -o pipe_ring
 *     mpirun -np 4 ./pipe_ring     (then type a number, e.g. 5)
 *     echo 5 | mpirun -np 4 ./pipe_ring
 * Description: This program implements a manager/worker
 *     pipeline in which the processes form a ring
 *     0 -> 1 -> ... -> p-1 -> 0. The manager (rank 0) reads a
 *     number and passes it to rank 1. Each worker doubles the
 *     number and passes it on, so the number that comes back
 *     to rank 0 is n * 2^(p-1).
 *     Adapted from L-25 MCS 572 (23 Oct 2024).
 *
 */

#include <stdio.h>
#include "mpi.h"

#define tag 100  /* tag for sending a number */

void manager ( int p );
/*
 * The manager prompts the user for a number
 * and passes this number to node 1 for doubling.
 * The manager receives from node p-1 the result. */

void worker ( int p, int i );
/*
 * Worker with identification label i of p
 * receives a number,
 * doubles it and sends it to node i+1 mod p. */

int main ( int argc, char *argv[] )
{
   int i,p;

   MPI_Init(&argc,&argv);
   MPI_Comm_size(MPI_COMM_WORLD,&p);  /* p = no. of processes */
   MPI_Comm_rank(MPI_COMM_WORLD,&i);  /* i = my rank */

   if(p < 2)              /* a ring needs at least one worker */
   {
      if(i==0) printf("Please run with at least 2 processes.\n");
      MPI_Finalize();
      return 1;
   }

   if(i==0)
      manager(p);         /* rank 0 starts and ends the ring */
   else
      worker(p,i);        /* ranks 1..p-1 are pipeline stages */

   MPI_Finalize();
   return 0;
}

void manager ( int p )
{
   int n;
   MPI_Status status;

   printf("One pipeline cycle for repeated doubling.\n");
   printf("Reading a number...\n");
   scanf("%d",&n);            /* only rank 0 reads stdin */
   printf("Node 0 sends %d to the pipe...\n",n);
   fflush(stdout);
   /* into the first stage of the pipe */
   MPI_Send(&n,1,MPI_INT,1,tag,MPI_COMM_WORLD);
   /* the result comes back from the last stage */
   MPI_Recv(&n,1,MPI_INT,p-1,tag,MPI_COMM_WORLD,&status);
   printf("Node 0 received %d.\n",n);
}

void worker ( int p, int i )
{
   int n;
   MPI_Status status;

   /* blocking receive: wait for the left neighbour */
   MPI_Recv(&n,1,MPI_INT,i-1,tag,MPI_COMM_WORLD,&status);
   printf("Processor %d receives %d from node %d.\n",i,n,i-1);
   fflush(stdout);
   n *= 2;                      /* double the number */
   if(i < p-1)                  /* pass it to the right */
      MPI_Send(&n,1,MPI_INT,i+1,tag,MPI_COMM_WORLD);
   else                         /* last stage closes the ring */
      MPI_Send(&n,1,MPI_INT,0,tag,MPI_COMM_WORLD);
}
