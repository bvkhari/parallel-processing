/*
 * File: find_zero.c
 * Name: Ahmad Nur Bukhari
 * Date: 24 October 2026
 * How to compile & execute:
 *     mpicc -Wall -Wextra find_zero.c -o find_zero
 *     mpirun --oversubscribe -np 16 ./find_zero [test_case]
 *     (test_case 1..6 picks the array to search; with no argument all
 *      six cases are run one after another. --oversubscribe is only
 *      needed when the machine has fewer than 16 cores.)
 * Description: This program implements a divide-and-conquer parallel
 *     search, with MPI, for the FIRST zero in an array of 256 integers
 *     using 16 processes.
 *     It follows the divide-and-conquer scheme of Lecture 8 (slides
 *     17-27): the list is split down a binary tree, the leaves work on
 *     their part, and the results travel back up the same tree.
 *       Divide : rank 0 holds all 256 numbers. It keeps the lower half
 *                and sends the upper half to rank 8. Then every holder
 *                splits again (0->4, 8->12), then (0->2, 4->6, 8->10,
 *                12->14), then to the odd ranks. After log2(16) = 4
 *                levels every process holds 16 numbers: rank r has
 *                indexes 16r .. 16r+15.
 *       Conquer: each process scans its own 16 numbers from left to
 *                right and remembers the global index of the first zero
 *                it sees (or NOT_FOUND if its part has no zero).
 *       Combine: the answers go back up the tree in the opposite order.
 *                Every odd rank sends to the even rank on its left, and
 *                so on, as in slide 24. At each level a process keeps
 *                the SMALLER index, so the answer that reaches rank 0 is
 *                the first zero in the whole array.
 *     Rank 0 checks the parallel answer against a plain sequential
 *     search and prints MATCH or MISMATCH.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N          256          /* how many numbers in the array       */
#define NUM_PROCS  16           /* how many processes the task asks for */
#define BLOCK      (N / NUM_PROCS) /* numbers per process = 16         */
#define NOT_FOUND  N            /* "no zero" marker: bigger than any
                                   real index, so MIN ignores it        */
#define NUM_CASES  6

/* Fill the array for one test case. Every slot that is not meant to be
 * zero gets a non-zero value (1..9), so the only zeros are the ones we
 * put there on purpose. */
static const char *make_test_case(int test_case, int data[N])
{
    for (int i = 0; i < N; i++)
        data[i] = (i % 9) + 1;

    switch (test_case) {
    case 1:
        data[100] = 0;
        return "one zero in the middle (index 100)";
    case 2:
        data[37] = 0;
        data[150] = 0;
        data[201] = 0;
        return "multiple zeros (indexes 37, 150, 201)";
    case 3:
        data[0] = 0;
        data[128] = 0;
        return "zero at index 0 (and another at 128)";
    case 4:
        data[255] = 0;
        return "zero at the last index (255)";
    case 5:
        return "no zeros at all";
    default:
        /* Two zeros inside the SAME block (block 5 = indexes 80..95),
         * to check that a process reports its first zero, not its last. */
        data[87] = 0;
        data[82] = 0;
        return "two zeros in one block (indexes 82, 87)";
    }
}

/* Ordinary one-process search, used only to check the parallel answer. */
static int sequential_first_zero(const int data[N])
{
    for (int i = 0; i < N; i++)
        if (data[i] == 0)
            return i;
    return NOT_FOUND;
}

/* Run one test case on all 16 processes. */
static void run_case(int test_case, int myrank, int nprocs)
{
    int data[N];                  /* full array, only used on rank 0  */
    int list[N];                  /* the part of the list I hold now  */
    const char *label = NULL;

    if (myrank == 0)
        label = make_test_case(test_case, data);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    /* ---- DIVIDE (down the binary tree) ----
     * At the start only rank 0 holds anything: the whole list.
     * step = 8: 0 keeps 0..127 and sends 128..255 to 8
     * step = 4: 0 -> 4, 8 -> 12        (64 numbers each)
     * step = 2: 0 -> 2, 4 -> 6, ...    (32 numbers each)
     * step = 1: 0 -> 1, 2 -> 3, ...    (16 numbers each)
     * A process that holds a list at this level has rank % (2*step) == 0;
     * it keeps the lower half and sends the upper half to rank + step.
     * A process with rank % (2*step) == step receives at this level. */
    int count = 0;                /* how many numbers I hold          */
    if (myrank == 0) {
        for (int i = 0; i < N; i++)
            list[i] = data[i];
        count = N;
    }
    for (int step = nprocs / 2; step >= 1; step /= 2) {
        if (myrank % (2 * step) == 0) {
            int half = count / 2;
            MPI_Send(&list[half], half, MPI_INT, myrank + step, 0,
                     MPI_COMM_WORLD);
            count = half;
        } else if (myrank % (2 * step) == step) {
            count = N * step / nprocs;
            MPI_Recv(list, count, MPI_INT, myrank - step, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    /* Now count == BLOCK and list[] holds data[myrank*16 .. myrank*16+15]. */

    /* ---- CONQUER ----
     * Scan my part. Stop at the first zero: anything after it in this
     * part cannot be the overall first zero. Convert the local position
     * into the position in the full array. */
    int my_answer = NOT_FOUND;
    for (int i = 0; i < count; i++) {
        if (list[i] == 0) {
            my_answer = myrank * BLOCK + i;
            break;
        }
    }

    /* ---- COMBINE (back up the same tree) ----
     * step = 1: odd ranks send to the even rank on their left
     *           (1->0, 3->2, 5->4, ...)
     * step = 2: ranks 2,6,10,14 send to 0,4,8,12
     * step = 4: ranks 4,12 send to 0,8
     * step = 8: rank 8 sends to 0
     * After 4 steps rank 0 holds the minimum of all 16 answers.
     * A process that has sent its answer is finished and leaves the loop. */
    for (int step = 1; step < nprocs; step *= 2) {
        if (myrank % (2 * step) == 0) {
            /* I am a receiver at this level (if my partner exists). */
            int partner = myrank + step;
            if (partner < nprocs) {
                int partner_answer;
                MPI_Recv(&partner_answer, 1, MPI_INT, partner, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (partner_answer < my_answer)
                    my_answer = partner_answer;
            }
        } else {
            /* I am a sender: pass my answer left and stop. */
            int partner = myrank - step;
            MPI_Send(&my_answer, 1, MPI_INT, partner, 0, MPI_COMM_WORLD);
            break;
        }
    }

    double elapsed = MPI_Wtime() - start;

    if (myrank == 0) {
        int expected = sequential_first_zero(data);

        printf("Test case %d: %s\n", test_case, label);
        if (my_answer == NOT_FOUND)
            printf("  Parallel result  : no zero found\n");
        else
            printf("  Parallel result  : first zero at index %d "
                   "(found by process %d)\n",
                   my_answer, my_answer / BLOCK);
        if (expected == NOT_FOUND)
            printf("  Sequential check : no zero found\n");
        else
            printf("  Sequential check : first zero at index %d\n", expected);
        printf("  Verdict          : %s\n",
               my_answer == expected ? "MATCH" : "MISMATCH");
        printf("  Parallel time    : %.9f s\n\n", elapsed);
    }
}

int main(int argc, char *argv[])
{
    int myrank, nprocs;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    /* The block size (256 / 16) is fixed, so insist on 16 processes. */
    if (nprocs != NUM_PROCS) {
        if (myrank == 0)
            fprintf(stderr, "Error: this program must be run with exactly "
                    "%d processes (got %d).\n"
                    "Usage: mpirun --oversubscribe -np %d ./find_zero [1-%d]\n",
                    NUM_PROCS, nprocs, NUM_PROCS, NUM_CASES);
        MPI_Finalize();
        return 0;
    }

    /* Optional argument: which test case to run (default: all). The
     * value is checked the same way on every rank, so every rank agrees. */
    int first = 1, last = NUM_CASES;
    if (argc > 1) {
        char *end;
        long choice = strtol(argv[1], &end, 10);
        if (*end != '\0' || choice < 1 || choice > NUM_CASES) {
            if (myrank == 0)
                fprintf(stderr, "Error: test case must be a number "
                        "from 1 to %d.\n", NUM_CASES);
            MPI_Finalize();
            return 0;
        }
        first = last = (int)choice;
    }

    if (myrank == 0)
        printf("First-zero search: %d numbers, %d processes, "
               "%d numbers per process\n\n", N, nprocs, BLOCK);

    for (int tc = first; tc <= last; tc++)
        run_case(tc, myrank, nprocs);

    MPI_Finalize();
    return 0;
}
