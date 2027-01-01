/*
 ========================================================
 Name       : Ahmad Nur Bukhari
 Lab        : 2
 ========================================================
 */
#include "mpi.h"      /* MPI header file */
#include <stdio.h>

int main(argc,argv)
int argc;
char *argv[];  {

int numtasks, rank, dest, source, rc, count, tag=1;  /* tag labels the message */
char inmsg, outmsg='x';    /* receive buffer and the character to send */
MPI_Status Stat;           /* filled in by MPI_Recv: source, tag, size */

MPI_Init(&argc,&argv);                     // Start up MPI
MPI_Comm_size(MPI_COMM_WORLD, &numtasks);  // Find out number of processes
MPI_Comm_rank(MPI_COMM_WORLD, &rank);      // Find out process rank

if (rank == 0) {
  /* rank 0: send first, then wait for the reply from rank 1 */
  dest = 1;
  source = 1;
  rc = MPI_Send(&outmsg, 1, MPI_CHAR, dest, tag, MPI_COMM_WORLD);
  rc = MPI_Recv(&inmsg, 1, MPI_CHAR, source, tag, MPI_COMM_WORLD, &Stat);
  }

else if (rank == 1) {
  /* rank 1: receive first, then reply (opposite order avoids deadlock) */
  dest = 0;
  source = 0;
  rc = MPI_Recv(&inmsg, 1, MPI_CHAR, source, tag, MPI_COMM_WORLD, &Stat);
  rc = MPI_Send(&outmsg, 1, MPI_CHAR, dest, tag, MPI_COMM_WORLD);
  }

/* read how many chars arrived and who sent them from the status object */
rc = MPI_Get_count(&Stat, MPI_CHAR, &count);
printf("Task %d: Received %d char(s) from task %d with tag %d \n",
       rank, count, Stat.MPI_SOURCE, Stat.MPI_TAG);


MPI_Finalize();   // Shut down MPI
}
