/*
 ========================================================
 Name        : MPIHello.c
 Course      : TMS4013 Parallel Processing - Lab 1 Basic OpenMPI
 Description : Minimal MPI "Hello World". Every process reports its rank
               and the machine it runs on; rank 0 also reports the total
               number of processes. No messages are exchanged.
 Compile     : mpicc -o MPIHello MPIHello.c
 Run         : mpirun -np 4 ./MPIHello
 ========================================================
 */
#include <stdio.h>
#include <mpi.h>   /* MPI header file */

int main (int argc, char **argv) {
   int nProcId, nProcNo;   /* rank of this process, total number of processes */

   int nNameLen;                                /* length of the machine name */
   char szMachineName[MPI_MAX_PROCESSOR_NAME];  /* buffer for the machine name */

   MPI_Init (&argc, &argv); // Start up MPI

   MPI_Comm_size (MPI_COMM_WORLD,&nProcNo); // Find out number of processes
   MPI_Comm_rank (MPI_COMM_WORLD, &nProcId); // Find out process rank
   MPI_Get_processor_name (szMachineName, &nNameLen); // Get machine name

   /* every process prints its own greeting */
   printf ("Hello World from process %d on %s\r\n", nProcId, szMachineName);

   /* only the root process (rank 0) prints the process count */
   if (nProcId == 0)
      printf ("Number of Processes: %d\r\n", nProcNo);

   MPI_Finalize (); // Shut down MPI

   return 0;
}
