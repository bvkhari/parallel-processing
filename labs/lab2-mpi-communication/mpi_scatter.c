/*
 ========================================================
 Name       : Ahmad Nur Bukhari
 Lab        : 2
 ========================================================
 */
/******************************************************************************
* FILE: mpi_scatter.c
* DESCRIPTION:
*   MPI tutorial example code: Collective Communications
* AUTHOR: Blaise Barney
* LAST REVISED: 04/02/05
******************************************************************************/
 #include "mpi.h"     /* MPI header file */
 #include <stdio.h>
 #include <stdlib.h>
 #define SIZE 4       /* matrix is SIZE x SIZE; also the required process count */

 int main(argc,argv)
 int argc;
 char *argv[];  {
 int numtasks, rank, sendcount, recvcount, source;
 /* data to distribute (only the root's copy is actually sent) */
 float sendbuf[SIZE][SIZE] = {
   {1.0, 2.0, 3.0, 4.0},
   {5.0, 6.0, 7.0, 8.0},
   {9.0, 10.0, 11.0, 12.0},
   {13.0, 14.0, 15.0, 16.0}  };
 float recvbuf[SIZE];   /* each rank receives one row here */

 MPI_Init(&argc,&argv);                     // Start up MPI
 MPI_Comm_rank(MPI_COMM_WORLD, &rank);      // Find out process rank
 MPI_Comm_size(MPI_COMM_WORLD, &numtasks);  // Find out number of processes

 if (numtasks == SIZE) {
   source = 1;          /* rank 1 is the root that scatters the data */
   sendcount = SIZE;    /* send SIZE floats (one row) to each rank */
   recvcount = SIZE;    /* each rank receives SIZE floats */
   MPI_Scatter(sendbuf,sendcount,MPI_FLOAT,recvbuf,recvcount,
              MPI_FLOAT,source,MPI_COMM_WORLD);

   printf("rank= %d  Results: %f %f %f %f\n",rank,recvbuf[0],
          recvbuf[1],recvbuf[2],recvbuf[3]);
   }
 else
   printf("Must specify %d processors. Terminating.\n",SIZE);

 MPI_Finalize();   // Shut down MPI
 }
