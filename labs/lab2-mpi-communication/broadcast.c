/*
 ========================================================
 Name       : Ahmad Nur Bukhari
 Lab        : 2
 ========================================================
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <mpi.h>      /* MPI header file */

int main (int iArgC, char *apArgV [])
{
  int iRank;          /* rank of this process */
  int iLength;        /* length of the message in bytes */
  char *pMessage;     /* slave buffer for the received message */
  char acMessage [] = "Hello World !";      //initialize acMessage

  /* runs in every process before MPI starts */
  printf("before the MPI init %s \n", acMessage);

  MPI_Init (&iArgC, &apArgV);               // Start up MPI

  MPI_Comm_rank (MPI_COMM_WORLD, &iRank);   // Find out process rank

  printf("this is after the comm rank  %s\n", acMessage);

  //MPI_Bcast (acMessage, iLength, MPI_CHAR, 0, MPI_COMM_WORLD);

  if (iRank == 0)
  {
    /* master: work out the size, then broadcast the size and the text */
    iLength = sizeof (acMessage);
    printf("the ilength in master process is %d \n", iLength);
    MPI_Bcast (&iLength, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast (acMessage, iLength, MPI_CHAR, 0, MPI_COMM_WORLD);
    printf ("Process 0: Message sent\n");
  }
  else
  {
    /* slaves: the same MPI_Bcast call receives the size from rank 0 */
    MPI_Bcast (&iLength, 1, MPI_INT, 0, MPI_COMM_WORLD);
    printf("slave process receive the length of message %d\n", iLength);
    pMessage = (char *) malloc (iLength);   /* buffer just big enough */
    MPI_Bcast (pMessage, iLength, MPI_CHAR, 0, MPI_COMM_WORLD);
    printf ("Process %d: %s\n", iRank, pMessage);

  }

  MPI_Finalize ();   // Shut down MPI

  return (0);
}
