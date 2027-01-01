/*
 * File: use_sendrecv.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 30 October 2026, 0900 hrs
 * How to compile & execute:
 *     mpicc -Wall -Wextra use_sendrecv.c -o use_sendrecv
 *     mpirun -np 2 ./use_sendrecv
 * Description: This program implements a swap of one
 *     character between two processes with MPI_Sendrecv.
 *     MPI_Sendrecv does a blocking send and a blocking
 *     receive in one call, so both nodes can send and then
 *     receive without the deadlock that two plain blocking
 *     MPI_Send calls could cause. Node 0 sends 'a' and node 1
 *     sends 'b'. The program needs exactly 2 processes.
 *
 */

#include <stdio.h>
#include <mpi.h>

#define sendtag 100

int main ( int argc, char *argv[] )
{
   int i,j,p;
   MPI_Status status;

   MPI_Init(&argc,&argv);
   MPI_Comm_rank(MPI_COMM_WORLD,&i);  /* get my id rank */
   MPI_Comm_size(MPI_COMM_WORLD,&p);

   if(p != 2)                /* the swap needs exactly 2 nodes */
   {
      if(i == 0) printf("Please run with exactly 2 processes.\n");
      MPI_Finalize();
      return 1;
   }

   j = (i+1) % 2;  /* the other node: 0 -> 1, 1 -> 0 */

   { /* P0 and P1 swap characters */
      char c = 'a' + (char)i;  /* send buffer: 'a' or 'b' */
      char d;                  /* receive buffer */

      printf("Node %d will send %c to %d\n",i,c,j);
      /* send c to node j, receive d from any node, any tag */
      MPI_Sendrecv(&c,1,MPI_CHAR,j,sendtag,
                   &d,1,MPI_CHAR,MPI_ANY_SOURCE,
                   MPI_ANY_TAG,MPI_COMM_WORLD,&status);
      printf("Node %d received %c from %d\n",
             i,d,status.MPI_SOURCE);
   }

   MPI_Finalize();
   return 0;
}
