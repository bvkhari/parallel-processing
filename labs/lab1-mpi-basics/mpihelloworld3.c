/*
 ========================================================
 Name        : mpihelloworld3.c
 Course      : TMS4013 Parallel Processing - Lab 1 Basic OpenMPI
 Description : Master/worker "Hello World" using point-to-point messaging.
               Each worker process (rank > 0) sends a greeting containing
               its rank and host name to the master (rank 0), which receives
               the greetings in rank order and prints them.
 Compile     : mpicc -o mpihelloworld3 mpihelloworld3.c
 Run         : mpirun -np 4 ./mpihelloworld3
 ========================================================
 */
#include <stdio.h>
#include <unistd.h>
#include "mpi.h"
//this file is imported

int main(int argc, char **argv ) {
    char message[256];          /* buffer for the message sent/received */
    int i,rank, size, tag=99;   /* loop index, my rank, process count, message tag */
    char machine_name[256];     /* host name of this process */
    MPI_Status status;          /* status information returned by MPI_Recv */

    MPI_Init(&argc, &argv);                  /* start up MPI */
    MPI_Comm_size(MPI_COMM_WORLD, &size);    /* find out number of processes */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);    /* find out process rank */

    gethostname(machine_name, 255);          /* host name from the OS (not an MPI call) */

    if(rank == 0) {
        /* master: greet, then receive one message from each worker in rank order */
        printf ("Hello world from master process %d running on %s\n",rank,machine_name);
        for (i = 1; i < size; i++) {
            MPI_Recv(message, 256, MPI_CHAR, i, tag, MPI_COMM_WORLD, &status);
            printf("Message from process = %d : %s\n", i, message);
        }
    } else {
        /* worker: build a greeting and send all 256 bytes to the master */
        sprintf(message, "Hello world from process %d running on %s",rank,machine_name);
        MPI_Send(message, 256, MPI_CHAR, 0, tag, MPI_COMM_WORLD);
    }

    MPI_Finalize();                          /* shut down MPI */
    return(0);
}
