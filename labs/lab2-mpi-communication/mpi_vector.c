/*
 ========================================================
 Name       : Ahmad Nur Bukhari
 Lab        : 2
 ========================================================
 */
/******************************************************************************
* FILE: mpi_vector.c
* DESCRIPTION:
*   MPI tutorial example code: Vector Derived Datatype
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
 int numtasks, rank, source=0, dest, tag=1, i;
 float a[SIZE][SIZE] =        /* matrix stored row by row in memory */
   {1.0, 2.0, 3.0, 4.0,
    5.0, 6.0, 7.0, 8.0,
    9.0, 10.0, 11.0, 12.0,
   13.0, 14.0, 15.0, 16.0};
 float b[SIZE];               /* receive buffer for one column */

 MPI_Status stat;
 MPI_Datatype columntype;     /* new derived datatype */

 MPI_Init(&argc,&argv);                     // Start up MPI
 MPI_Comm_rank(MPI_COMM_WORLD, &rank);      // Find out process rank
 MPI_Comm_size(MPI_COMM_WORLD, &numtasks);  // Find out number of processes

 /* SIZE blocks of 1 float, stride SIZE floats apart = one matrix column */
 MPI_Type_vector(SIZE, 1, SIZE, MPI_FLOAT, &columntype);
 MPI_Type_commit(&columntype);   /* must commit before using the type */

 if (numtasks == SIZE) {
   if (rank == 0) {
      /* rank 0 sends column i (starting at a[0][i]) to rank i */
      for (i=0; i<numtasks; i++)
        MPI_Send(&a[0][i], 1, columntype, i, tag, MPI_COMM_WORLD);
         }

   /* every rank (including 0) receives its column as 4 plain floats */
   MPI_Recv(b, SIZE, MPI_FLOAT, source, tag, MPI_COMM_WORLD, &stat);
   printf("rank= %d  b= %3.1f %3.1f %3.1f %3.1f\n",
         rank,b[0],b[1],b[2],b[3]);
   }
 else
   printf("Must specify %d processors. Terminating.\n",SIZE);

 MPI_Type_free(&columntype);   /* release the derived datatype */
 MPI_Finalize();               // Shut down MPI
 }
