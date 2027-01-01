/*
 * File: pi_trapezoid.c
 * Name: Ahmad Nur Bukhari
 * Date: 4 November 2026
 * How to compile:
 *     mpicc -Wall -Wextra pi_trapezoid.c -o pi_trapezoid -lm
 * How to run:
 *     mpirun -np 4 ./pi_trapezoid            (then type n when asked)
 *     mpirun -np 4 ./pi_trapezoid 1000000    (or give n on the command line)
 *     Any process count works; add --oversubscribe when it exceeds the
 *     number of cores.
 * Description: This program implements a static-assignment parallel
 *     computation of pi with trapezoidal decomposition, using
 *         integral from 0 to 1 of sqrt(1 - x^2) dx = pi / 4
 *     (Lecture 8, slides 49-52).
 *     delta = 1 / n is the width of one sub-interval. The vertical lines at
 *     both ends of a sub-interval meet the curve at f(p) and f(q), and the
 *     straight line between those points closes a trapezoid of area
 *         delta * (f(p) + f(q)) / 2.
 *     Static assignment: before any work starts, each process works out
 *     its own block of n / p consecutive sub-intervals from its rank. If n
 *     is not a multiple of p, the first n % p processes take one extra.
 *     Each process adds up the areas of its trapezoids, and MPI_Reduce
 *     sums the partial areas on rank 0, which multiplies by 4 to get pi.
 * Input: n, the number of intervals (a whole number from 1 to 10^10),
 *     given as the only command-line argument or typed in when asked.
 *     Rank 0 reads and checks it, then MPI_Bcast shares it with all ranks.
 * Output: rank 0 prints the computed pi, the actual pi, the absolute
 *     error and the time taken. Invalid input (not a whole number, out of
 *     range, empty, or extra arguments) prints an error and usage message,
 *     and every process stops cleanly.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <math.h>
#include <mpi.h>

#define MAX_INTERVALS 10000000000LL        /* 10^10 keeps run time sensible */

/* The curve: a quarter of the unit circle, whose area is pi / 4. */
static double f(double x)
{
    return sqrt(1.0 - x * x);
}

/* Rank 0 only: read n from argv[1] or the keyboard.
 * Returns -1 if the input is missing, not a whole number, out of range,
 * or followed by extra arguments. */
static long long read_intervals(int argc, char *argv[])
{
    char line[128], *text = line, *end;
    long long n;

    if (argc > 2)                              /* only n is expected     */
        return -1;
    if (argc == 2) {
        text = argv[1];
    } else {
        printf("Enter the number of intervals n: ");
        fflush(stdout);
        if (fgets(line, sizeof line, stdin) == NULL) {
            printf("\n");                    /* end the prompt line   */
            return -1;
        }
    }

    errno = 0;
    n = strtoll(text, &end, 10);
    while (*end == ' ' || *end == '\n' || *end == '\r' || *end == '\t')
        end++;                                 /* allow trailing spaces */
    if (end == text || *end != '\0' || errno == ERANGE ||
        n < 1 || n > MAX_INTERVALS)
        return -1;
    return n;
}

int main(int argc, char *argv[])
{
    int myrank, nprocs;
    long long n = 0, k, my_count, my_first;
    double delta, f_left, f_right, my_area = 0.0, total_area = 0.0;
    double start_time, pi;

    MPI_Init(&argc, &argv);                    /* start MPI              */
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);    /* my id: 0 .. p-1        */
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);    /* p, number of processes */

    /* Rank 0 reads n; every process gets it (-1 means bad input). */
    if (myrank == 0) {
        n = read_intervals(argc, argv);
        if (n < 0)
            printf("Invalid input: n must be a whole number from 1 to %lld.\n"
                   "Usage: mpirun -np <processes> ./pi_trapezoid [n]\n",
                   MAX_INTERVALS);
    }
    MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD); /* rank 0 -> all */
    if (n < 0) {                               /* everyone stops together */
        MPI_Finalize();                        /* clean exit, no MPI abort */
        return 0;
    }

    MPI_Barrier(MPI_COMM_WORLD);               /* wait for all, then time */
    start_time = MPI_Wtime();

    /* Static assignment: my block of sub-intervals comes from my rank. */
    delta = 1.0 / (double)n;                   /* width of one interval  */
    my_count = n / nprocs + (myrank < n % nprocs ? 1 : 0);
    my_first = myrank * (n / nprocs)
               + (myrank < n % nprocs ? myrank : n % nprocs);

    /* Trapezoid k spans x = k/n to (k+1)/n. Its area is
     * delta * (f(p) + f(q)) / 2; the delta is applied once at the end.
     * Each right edge is the next trapezoid's left edge, so f is computed
     * once per point. x = k / n (not x += delta) is exact at x = 1, where
     * a rounding error could make 1 - x^2 negative. */
    f_left = f((double)my_first / (double)n);
    for (k = my_first; k < my_first + my_count; k++) {
        f_right = f((double)(k + 1) / (double)n);
        my_area += (f_left + f_right) / 2.0;
        f_left = f_right;
    }
    my_area *= delta;

    /* Combine: MPI_Reduce with MPI_SUM adds every process's my_area into
     * total_area on rank 0. Only rank 0 receives the result. */
    MPI_Reduce(&my_area, &total_area, 1, MPI_DOUBLE, MPI_SUM, 0,
               MPI_COMM_WORLD);

    if (myrank == 0) {
        pi = 4.0 * total_area;
        printf("Processes      : %d\n", nprocs);
        printf("Intervals (n)  : %lld\n", n);
        printf("Computed pi    : %.15f\n", pi);
        printf("Actual pi      : %.15f\n", M_PI);
        printf("Absolute error : %.3e\n", fabs(pi - M_PI));
        printf("Time taken (s) : %.6f\n", MPI_Wtime() - start_time);
    }

    MPI_Finalize();                            /* shut down MPI          */
    return 0;
}
