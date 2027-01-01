/*
 * File: pi_midpoint.c
 * Name: Ahmad Nur Bukhari
 * Date: 24 October 2026
 * How to compile & execute:
 *     mpicc -Wall -Wextra pi_midpoint.c -o pi_midpoint -lm
 *     mpirun -np 4 ./pi_midpoint            (then type n when asked)
 *     mpirun -np 4 ./pi_midpoint 1000000    (or give n on the command line)
 *     Any process count works; add --oversubscribe for more processes
 *     than the machine has cores.
 * Description: This program implements a static-assignment parallel
 *     computation of pi with the RECTANGULAR (midpoint) rule, using
 *         integral from 0 to 1 of sqrt(1 - x^2) dx = pi / 4.
 *     It follows the static-assignment SPMD scheme of Lecture 8,
 *     slide 52 (with the slide 49-50 correction):
 *       delta = (b - a) / n  is the width of ONE sub-interval, where n
 *                            is the number of intervals the user enters.
 *       region = (b - a) / p is the part of [a, b] given to each process
 *                            (one "p to q" block in the figure); every
 *                            region holds n / p sub-intervals.
 *     Each rectangle is delta wide and as tall as f at the MIDDLE of its
 *     sub-interval, so the top midpoint of every rectangle touches the
 *     curve.
 *       1. Rank 0 reads n from the user, checks it, and shares it with
 *          every process using MPI_Bcast.
 *       2. Static assignment: process i works out its own region
 *          [start, end) from its rank, before any work starts. If n is
 *          not a multiple of p, the first n % p processes get one extra
 *          sub-interval, so a region always ends on a sub-interval edge.
 *       3. Each process adds up the areas of the rectangles in its
 *          region.
 *       4. MPI_Reduce with MPI_SUM adds the partial areas on rank 0,
 *          which multiplies by 4 and prints pi, the error and the time.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <math.h>
#include <mpi.h>

#define MAX_INTERVALS 10000000000LL   /* 1e10: keeps run time sensible */
#define A 0.0                         /* lower limit of the integral   */
#define B 1.0                         /* upper limit of the integral   */

/* The curve we integrate: a quarter of the unit circle. */
static double f(double x)
{
    return sqrt(1.0 - x * x);
}

/* Read n on rank 0, from argv[1] if given, otherwise from the keyboard.
 * Returns the number, or -1 if the input is not a valid positive whole
 * number in range. */
static long long read_intervals(int argc, char *argv[])
{
    char line[128];
    const char *text;

    if (argc > 1) {
        text = argv[1];
    } else {
        printf("Enter the number of intervals n (1 to %lld): ",
               MAX_INTERVALS);
        fflush(stdout);
        if (fgets(line, sizeof line, stdin) == NULL)
            return -1;
        text = line;
    }

    char *end;
    errno = 0;
    long long n = strtoll(text, &end, 10);
    while (*end == ' ' || *end == '\n' || *end == '\r' || *end == '\t')
        end++;
    if (end == text || *end != '\0' || errno == ERANGE ||
        n < 1 || n > MAX_INTERVALS)
        return -1;
    return n;
}

int main(int argc, char *argv[])
{
    int myrank, nprocs;
    long long n = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    /* Only rank 0 talks to the user; everybody else waits for n. */
    if (myrank == 0) {
        n = read_intervals(argc, argv);
        if (n < 0)
            fprintf(stderr, "Invalid input: n must be a whole number "
                    "from 1 to %lld.\n", MAX_INTERVALS);
    }

    /* Share n with all processes. A bad input is sent as -1 so that
     * every process can stop cleanly together. */
    MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    if (n < 0) {
        MPI_Finalize();
        return 0;   /* message already printed: stop quietly */
    }

    /* Start timing once everyone has n. */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    double delta = (B - A) / (double)n;      /* width of one sub-interval */

    /* Static assignment of regions. With n a multiple of p this is
     * exactly slide 52: region = (b - a) / p, start = a + region * i. */
    long long base = n / nprocs;             /* sub-intervals per region */
    long long extra = n % nprocs;            /* left over when n % p != 0 */
    long long count = base + (myrank < extra ? 1 : 0);
    long long first = myrank * base + (myrank < extra ? myrank : extra);
    double start = A + (double)first * delta;    /* my region's left edge  */
                       /* right edge: end = start + count * delta        */

    /* Rectangle k of my region covers [start + k*delta, start + (k+1)*delta]
     * and its height is f at the middle, start + (k + 0.5)*delta.
     * x is worked out from k each time (instead of x = x + delta as in
     * the slide) so that rounding errors do not build up and the loop
     * runs exactly count times. */
    double area = 0.0;
    for (long long k = 0; k < count; k++) {
        double mid = start + ((double)k + 0.5) * delta;
        area += f(mid);
    }
    area = area * delta;

    /* Add every process's area together on rank 0. */
    double total_area = 0.0;
    MPI_Reduce(&area, &total_area, 1, MPI_DOUBLE, MPI_SUM, 0,
               MPI_COMM_WORLD);

    double elapsed = MPI_Wtime() - t_start;

    if (myrank == 0) {
        double pi = 4.0 * total_area;
        printf("Method: rectangular (midpoint) decomposition\n");
        printf("Processes        : %d\n", nprocs);
        printf("Intervals (n)    : %lld\n", n);
        printf("Computed pi      : %.15f\n", pi);
        printf("Actual pi        : %.15f\n", M_PI);
        printf("Absolute error   : %.3e\n", fabs(pi - M_PI));
        printf("Time taken (s)   : %.6f\n", elapsed);
    }

    MPI_Finalize();
    return 0;
}
