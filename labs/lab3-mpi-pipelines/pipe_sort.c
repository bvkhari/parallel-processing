/*
 * File: pipe_sort.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 30 October 2026, 0900 hrs
 * How to compile & execute:
 *     mpicc -Wall -Wextra pipe_sort.c -o pipe_sort
 *     mpirun -np 4 ./pipe_sort
 * Description: This program implements a pipelined insertion
 *     sort of p random numbers on p processes. The manager
 *     (rank 0) feeds the numbers one by one into the pipeline
 *     0 -> 1 -> ... -> p-1. Each process keeps the SMALLEST
 *     number it has seen and passes the larger one to the
 *     right, so at the end rank k holds the k-th smallest
 *     number. The manager then collects one number from every
 *     rank, which gives the sorted sequence.
 *     Adapted from L-26 MCS 572 (25 Oct 2024).
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "mpi.h"

#define verbose 1 /* verbose flag */
#define tag 100   /* tag for sending a number */

void Compare_and_Send
 ( int myid, int step, int *smaller, int *gotten );
/* Processor "myid" initializes smaller with gotten
 * at step zero, or compares smaller to gotten and
 * sends the larger number through. */

void Collect_Sorted_Sequence
 ( int myid, int p, int smaller, int *sorted );
/* Processor "myid" sends its smaller number to the
 * manager who collects the sorted numbers in the
 * sorted array, which is then printed. */

int main ( int argc, char *argv[] )
{
   int i,p,*n = NULL,j,g,s;
   MPI_Status status;

   MPI_Init(&argc,&argv);
   MPI_Comm_size(MPI_COMM_WORLD,&p);
   MPI_Comm_rank(MPI_COMM_WORLD,&i);

   if(p < 2)              /* a pipeline needs at least 2 stages */
   {
      if(i==0) printf("Please run with at least 2 processes.\n");
      MPI_Finalize();
      return 1;
   }

   if(i==0) /* manager generates p random numbers */
   {
      n = (int*)calloc(p,sizeof(int));
      srand(time(NULL));
      for(j=0; j<p; j++) n[j] = rand() % 100;  /* 0..99 */
      if(verbose>0)
      {
         printf("The %d numbers to sort : ",p);
         for(j=0; j<p; j++) printf(" %d", n[j]);
         printf("\n"); fflush(stdout);
      }
   }

   /* Rank i sees p-i numbers: it keeps one, passes p-i-1 on */
   for(j=0; j<p-i; j++)  /* processor i performs p-i steps */
      if(i==0)
      {
         g = n[j];             /* manager takes the next number */
         if(verbose>0)
         { printf("Manager gets %d.\n",n[j]); fflush(stdout); }
         Compare_and_Send(i,j,&s,&g);
      }
      else
      {
         /* worker waits for a number from its left neighbour */
         MPI_Recv(&g,1,MPI_INT,i-1,tag,MPI_COMM_WORLD,&status);
         if(verbose>0)
         { printf("Node %d receives %d.\n",i,g); fflush(stdout); }
         Compare_and_Send(i,j,&s,&g);
      }

   MPI_Barrier(MPI_COMM_WORLD); /* to synchronize for printing */
   Collect_Sorted_Sequence(i,p,s,n);

   free(n);                  /* free(NULL) on workers is safe */
   MPI_Finalize();
   return 0;
}

void Compare_and_Send
 ( int myid, int step, int *smaller, int *gotten )
{
   if(step==0)
      *smaller = *gotten;     /* first number: just keep it */
   else
      if(*gotten > *smaller)  /* new number is larger: pass it */
      {
         MPI_Send(gotten,1,MPI_INT,myid+1,tag,MPI_COMM_WORLD);
         if(verbose>0)
         {
            printf("Node %d sends %d to %d.\n",
                   myid,*gotten,myid+1);
            fflush(stdout);
         }
      }
      else  /* new number is smaller: pass old one, keep new */
      {
         MPI_Send(smaller,1,MPI_INT,myid+1,tag,MPI_COMM_WORLD);
         if(verbose>0)
         {
            printf("Node %d sends %d to %d.\n",
                   myid,*smaller,myid+1);
            fflush(stdout);
         }
         *smaller = *gotten;
      }
}

void Collect_Sorted_Sequence
 ( int myid, int p, int smaller, int *sorted )
{
   MPI_Status status;
   int k;

   if(myid==0)
   {
      sorted[0] = smaller;    /* rank 0 holds the smallest */
      for(k=1; k<p; k++)      /* rank order = sorted order */
         MPI_Recv(&sorted[k],1,MPI_INT,k,tag,
                  MPI_COMM_WORLD,&status);
      printf("The sorted sequence : ");
      for(k=0; k<p; k++) printf(" %d",sorted[k]);
      printf("\n");
   }
   else
      MPI_Send(&smaller,1,MPI_INT,0,tag,MPI_COMM_WORLD);
}
