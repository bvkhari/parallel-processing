/*
 * File: alltogather.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 30 October 2026, 0900 hrs
 * How to compile & execute:
 *     mpicc -Wall -Wextra alltogather.c -o alltogather
 *     mpirun -np 4 ./alltogather
 * Description: This program implements a demonstration of
 *     MPI_Allgather. Every node i starts with an array of p
 *     zeros and puts i+1 in its own slot. After MPI_Allgather
 *     every node holds the full array 1 2 ... p, as if each
 *     node had gathered the slot of every other node and then
 *     broadcast it.
 *     Change from the original: the original passed &data[i]
 *     as the send buffer while data was also the receive
 *     buffer. The MPI standard does not allow the two buffers
 *     to overlap, so this version uses MPI_IN_PLACE, which
 *     tells MPI that each node's own value is already in the
 *     right slot of data.
 *     Adapted from L-29 MCS 572 (1 Nov 2024).
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main ( int argc, char *argv[] )
{
   int i,j,p;
   MPI_Init(&argc,&argv);
   MPI_Comm_rank(MPI_COMM_WORLD,&i);
   MPI_Comm_size(MPI_COMM_WORLD,&p);
   {
      int data[p];                     /* one slot per node */
      for(j=0; j<p; j++) data[j] = 0;
      data[i] = i + 1;                 /* fill only my slot */
      printf("data at node %d :",i);
      for(j=0; j<p; j++) printf(" %d",data[j]);
      printf("\n");
      /* every node gives data[i], gets slot k from node k */
      MPI_Allgather(MPI_IN_PLACE,0,MPI_DATATYPE_NULL,
                    data,1,MPI_INT,MPI_COMM_WORLD);
      printf("data at node %d :",i);
      for(j=0; j<p; j++) printf(" %d",data[j]);
      printf("\n");
   }
   MPI_Finalize();
   return 0;
}
