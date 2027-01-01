/*
 * File: find_zero.c
 * Name: Ahmad Nur Bukhari
 * Date: 1 November 2026
 * How to compile:
 *     mpicc -Wall -Wextra find_zero.c -o find_zero
 * How to run:
 *     mpirun --oversubscribe -np 16 ./find_zero [zero_index ...]
 *     (--oversubscribe is only needed on a machine with fewer than 16 cores)
 *     Example: mpirun --oversubscribe -np 16 ./find_zero 201 150 37
 * Description: This program implements a divide-and-conquer search with MPI
 *     for the first zero in a list of 256 integers, using exactly 16 processes
 *     (Lecture 8, slides 17-27).
 *     Divide : the list is halved down a binary tree (0->8, 0->4, 8->12, ...)
 *              until each process holds 16 numbers.
 *     Conquer: each process scans its own 16 numbers and stops at its first
 *              zero.
 *     Combine: answers go back up the tree, keeping the smaller index, so
 *              rank 0 ends with the first zero in the whole list.
 * Input: optional command-line arguments giving the indexes (0 to 255) to set
 *     to zero. Out-of-range indexes are ignored. With no arguments, indexes
 *     100 and 200 are set to zero.
 * Output: rank 0 prints "First zero at index N" or "No zero found". A wrong
 *     process count prints an error message and exits with status 1.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define LIST_SIZE  256
#define NUM_PROCS  16
#define BLOCK_SIZE (LIST_SIZE / NUM_PROCS)  /* 16 numbers per process      */
#define NOT_FOUND  LIST_SIZE                /* bigger than any real index  */

/* DIVIDE: halve the list down a binary tree. At each level a holder keeps
 * the lower half and sends the upper half `step` ranks to its right:
 * step 8: 0->8, step 4: 0->4 8->12, ..., step 1: every even -> next odd.
 * Afterwards rank r holds indexes r*16 .. r*16+15. */
static void divide(int numbers[], int myrank)
{
    int step, count = LIST_SIZE;

    for (step = NUM_PROCS / 2; step >= 1; step /= 2) {
        count /= 2;
        if (myrank % (2 * step) == 0)            /* holder: send top half */
            MPI_Send(numbers + count, count, MPI_INT, myrank + step, 0,
                     MPI_COMM_WORLD);
        else if (myrank % (2 * step) == step)    /* receiver: get a half  */
            MPI_Recv(numbers, count, MPI_INT, myrank - step, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}

/* CONQUER: scan my block; its first zero is my only candidate. */
static int conquer(const int numbers[], int myrank)
{
    int i;

    for (i = 0; i < BLOCK_SIZE; i++)
        if (numbers[i] == 0)
            return myrank * BLOCK_SIZE + i;     /* local -> global index */
    return NOT_FOUND;
}

/* COMBINE: answers climb the same tree in reverse (1->0, 2->0, 4->0, 8->0
 * and their mirrors). Receivers keep the smaller index; senders stop.
 * Rank 0 ends with the first zero of the whole list. */
static int combine(int answer, int myrank)
{
    int step, partner_answer;

    for (step = 1; step < NUM_PROCS; step *= 2) {
        if (myrank % (2 * step) != 0) {          /* sender: pass it left  */
            MPI_Send(&answer, 1, MPI_INT, myrank - step, 0, MPI_COMM_WORLD);
            break;
        }
        MPI_Recv(&partner_answer, 1, MPI_INT, myrank + step, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (partner_answer < answer)             /* keep the earlier zero */
            answer = partner_answer;
    }
    return answer;
}

int main(int argc, char *argv[])
{
    int numbers[LIST_SIZE], myrank, nprocs, i, first_zero;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (nprocs != NUM_PROCS) {                   /* tree needs exactly 16 */
        if (myrank == 0)
            printf("Please run with exactly %d processes.\n", NUM_PROCS);
        MPI_Finalize();
        return 1;
    }

    if (myrank == 0) {                           /* build the list: 1..9  */
        for (i = 0; i < LIST_SIZE; i++)          /* plus the chosen zeros */
            numbers[i] = i % 9 + 1;
        if (argc == 1)
            numbers[100] = numbers[200] = 0;
        for (i = 1; i < argc; i++)
            if (atoi(argv[i]) >= 0 && atoi(argv[i]) < LIST_SIZE)
                numbers[atoi(argv[i])] = 0;
    }

    divide(numbers, myrank);
    first_zero = combine(conquer(numbers, myrank), myrank);

    if (myrank == 0) {
        if (first_zero == NOT_FOUND)
            printf("No zero found\n");
        else
            printf("First zero at index %d\n", first_zero);
    }

    MPI_Finalize();
    return 0;
}
