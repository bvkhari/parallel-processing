/*
 * File: prefix_sum.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 30 October 2026, 0900 hrs
 * How to compile & execute:
 *     mpicc -Wall -Wextra prefix_sum.c -o prefix_sum
 *     mpirun -np 4 ./prefix_sum
 *     mpirun -np 8 ./prefix_sum
 *     mpirun --oversubscribe -np 16 ./prefix_sum
 * Description: This program implements a data-parallel prefix
 *     sum of the first p positive numbers on p processes.
 *     Node i starts with the number i+1. In each step every
 *     node sends its number s places to the right and adds
 *     the number it gets from s places to the left, and s
 *     doubles after every step (1, 2, 4, ...). After log2(p)
 *     steps node i holds 1+2+...+(i+1), and the last node
 *     holds the total sum p(p+1)/2. MPI_Barrier keeps all
 *     nodes in the same step before they print.
 *     Lab task: the original program was fixed to 8 numbers
 *     (p = 8 and 3 steps). This version reads p from
 *     MPI_Comm_size and works out the number of steps, so it
 *     runs for 4, 8 or 16 numbers (or any other count).
 *     Adapted from L-28 MCS 572 (30 Oct 2024).
 *
 */

#include <stdio.h>
#include "mpi.h"
#define tag 100         /* tag for send/recv */

int main ( int argc, char *argv[] )
{
   int i,j,nb,b = 0,s,p,steps;
   MPI_Status status;

   MPI_Init(&argc,&argv);
   MPI_Comm_rank(MPI_COMM_WORLD,&i);  /* get the rank id */
   MPI_Comm_size(MPI_COMM_WORLD,&p);  /* p numbers, p nodes */

   steps = 0;               /* steps = log2(p), rounded up */
   for(s=1; s<p; s*=2) steps++;

   nb = i+1;            /* node i holds number i+1 */
   s = 1;               /* shift s will double in every step */

   for(j=0; j<steps; j++)   /* 2 steps for 4, 3 for 8, 4 for 16 */
   {
      if(i < p - s)     /* every one sends, except last s ones */
         MPI_Send(&nb,1,MPI_INT,i+s,tag,MPI_COMM_WORLD);

      if(i >= s)        /* every one receives, except first s */
      {
         MPI_Recv(&b,1,MPI_INT,i-s,tag,MPI_COMM_WORLD,&status);
         nb += b;       /* add received value to current number */
      }
      MPI_Barrier(MPI_COMM_WORLD);  /* synchronize computations */
      if(i < s)
         printf("At step %d, node %d has number %d.\n",j+1,i,nb);
      else
         printf("At step %d, Node %d has number %d = %d + %d.\n",
                j+1,i,nb,nb-b,b);

      fflush(stdout);   /* also interesting without flushing */
      s *= 2;           /* double the shift */
   }
   if(i == p-1) printf("The total sum is %d.\n",nb);

   MPI_Finalize();
   return 0;
}
