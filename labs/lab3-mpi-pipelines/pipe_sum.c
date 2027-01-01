/*
 * File: pipe_sum.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 30 October 2026, 0900 hrs
 * How to compile & execute:
 *     mpicc -Wall -Wextra pipe_sum.c -o pipe_sum
 *     mpirun -np 3 ./pipe_sum
 * Description: This program implements a pipelined sum of
 *     p*(p+1) numbers on p processes. The manager (rank 0)
 *     makes p sequences of p+1 numbers (1..p*(p+1)). For each
 *     sequence it adds the first two numbers and sends the
 *     rest to rank 1. Every worker again adds the first two
 *     numbers it receives and sends what is left to the
 *     right, so the sequence gets one number shorter at each
 *     stage. The last worker returns the sum of the sequence
 *     to the manager, which finally adds the p sequence sums.
 *     Adapted from L-25 MCS 572 (23 Oct 2024).
 *
 */

#include <stdio.h>
#include <mpi.h>
#define tag 100  /* tag for sending a number */
#define v 1      /* verbose flag, output if 1, no output if 0 */

void pipeline_sum ( int i, int p );
/* performs a pipeline sum of p*(p+1) numbers */

int main ( int argc, char *argv[] )
{
   int i,p;

   MPI_Init(&argc,&argv);
   MPI_Comm_rank(MPI_COMM_WORLD,&i);
   MPI_Comm_size(MPI_COMM_WORLD,&p);

   if(p < 2)            /* rank 0 sends to rank 1, so p >= 2 */
   {
      if(i==0) printf("Please run with at least 2 processes.\n");
      MPI_Finalize();
      return 1;
   }

   pipeline_sum(i,p);

   MPI_Finalize();

   return 0;
}

void pipeline_sum ( int i, int p )
{
   /* rank i only ever holds p-i+1 numbers of each sequence */
   int n[p][p-i+1];
   int j,k;
   MPI_Status status;

   if(i==0)  /* manager generates numbers */
   {
      /* sequence j holds (p+1)j+1 .. (p+1)j+(p+1) */
      for(j=0; j<p; j++)
         for(k=0; k<p+1; k++) n[j][k] = (p+1)*j+k+1;
      if(v>0)
      {
         printf("The data to sum : ");
         for(j=0; j<p; j++)
            for(k=0; k<p+1; k++) printf(" %d",n[j][k]);
         printf("\n");
      }
   }

   for(j=0; j<p; j++)
      if(i==0)  /* manager starts pipeline of j-th sequence */
      {
         n[j][1] += n[j][0];  /* add 1st number to the 2nd */
         printf("Manager starts pipeline for sequence %d...\n",j);
         /* send the p numbers that are left, from n[j][1] */
         MPI_Send(&n[j][1],p,MPI_INT,1,tag,MPI_COMM_WORLD);
         /* wait for this sequence's sum from the last worker */
         MPI_Recv(&n[j][0],1,MPI_INT,p-1,tag,
                  MPI_COMM_WORLD,&status);
         printf("Manager received sum %d.\n",n[j][0]);
      }
      else      /* worker i receives p-i+1 numbers */
      {
         MPI_Recv(&n[j][0],p-i+1,MPI_INT,i-1,tag,
                  MPI_COMM_WORLD,&status);
         printf("Processor %d receives sequence %d : ",i,j);
         for(k=0; k<p-i+1; k++) printf(" %d", n[j][k]);
         printf("\n");
         n[j][1] += n[j][0];  /* add running sum to next one */
         if(i < p-1)          /* pass the p-i numbers left */
            MPI_Send(&n[j][1],p-i,MPI_INT,i+1,tag,
                     MPI_COMM_WORLD);
         else                 /* last stage: only the sum */
            MPI_Send(&n[j][1],1,MPI_INT,0,tag,MPI_COMM_WORLD);
      }

   if(i==0)  /* manager computes the total sum */
   {
      for(j=1; j<p; j++) n[0][0] += n[j][0];
      printf("The total sum : %d\n",n[0][0]);
   }
}
