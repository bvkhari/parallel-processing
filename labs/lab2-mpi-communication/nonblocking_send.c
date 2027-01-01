/*
 ========================================================
 Name       : Ahmad Nur Bukhari
 Lab        : 2
 ========================================================
 */
#include "mpi.h"      /* MPI header file */
#include <stdio.h>

int main(argc,argv) int argc; char *argv[];  {
int numtasks, rank, next, prev, buf[2], tag1=1, tag2=2;  /* buf[0]=from prev, buf[1]=from next */
MPI_Request reqs[4];   /* handles for the 4 pending operations */
MPI_Status stats[4];   /* status of each operation after it completes */

MPI_Init(&argc,&argv);                     // Start up MPI
MPI_Comm_size(MPI_COMM_WORLD, &numtasks);  // Find out number of processes
MPI_Comm_rank(MPI_COMM_WORLD, &rank);      // Find out process rank

/* find left (prev) and right (next) neighbours, wrapping around the ring */
prev = rank-1;
next = rank+1;
if (rank == 0)  prev = numtasks - 1;
if (rank == (numtasks - 1))  next = 0;

/* post the receives first; these calls return immediately */
MPI_Irecv(&buf[0], 1, MPI_INT, prev, tag1, MPI_COMM_WORLD, &reqs[0]);
MPI_Irecv(&buf[1], 1, MPI_INT, next, tag2, MPI_COMM_WORLD, &reqs[1]);

/* send my rank to both neighbours; also return immediately */
MPI_Isend(&rank, 1, MPI_INT, prev, tag2, MPI_COMM_WORLD, &reqs[2]);
MPI_Isend(&rank, 1, MPI_INT, next, tag1, MPI_COMM_WORLD, &reqs[3]);

      {  /* do something here */
         /* useful work can overlap with the communication */
         printf("hi from %d ", rank);
      }

/* block until all 4 sends/receives are complete */
MPI_Waitall(4, reqs, stats);

MPI_Finalize();   // Shut down MPI
}
