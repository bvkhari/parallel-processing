/*
 * File: heat_omp.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 11 Dec 2026, 09:00
 * How to compile & execute:
 *     clang -O2 -Wall -Wextra -Xpreprocessor -fopenmp \
 *           -I"$(brew --prefix libomp)/include" -L"$(brew --prefix libomp)/lib" \
 *           -lomp heat_omp.c -o heat_omp
 *     ./heat_omp                          (N = 1000, T = 5000, all cores)
 *     ./heat_omp 1000 5000 8 heat_par.txt (8 threads, save the mesh)
 * Input (all optional, on the command line):
 *     N        number of intervals in each direction (2 to 10000), so the
 *              mesh has (N + 1) x (N + 1) points. Default 1000.
 *     T        number of Jacobi iterations (1 to 10000000). Default 5000.
 *     threads  number of OpenMP threads (1 to 256). Default: the number of
 *              cores (omp_get_num_procs()).
 *     outfile  if given, the final temperatures are written to this file in
 *              the same format as heat_seq, for plot_contour.py.
 * Output: N, T, the thread count, the elapsed time of the T iterations
 *     (omp_get_wtime), the temperature at a few points, a checksum and the
 *     largest change one more iteration would make. For the same N and T
 *     these values are identical to the output of heat_seq.
 * Description: This program implements the static heat distribution of a
 *     10 ft x 10 ft room with a fireplace (same problem, boundary and
 *     Jacobi stencil as heat_seq.c) in parallel with OpenMP.
 *
 *     Parallelization strategy (data parallelism, domain decomposition):
 *       - Within one iteration every interior point can be computed
 *         independently, because g is written and only h is read. So the
 *         rows i = 1 .. N-1 are divided among the threads with
 *         "#pragma omp for schedule(static)": each thread gets one block of
 *         consecutive rows. Every point costs the same, so a static split
 *         is already load balanced and has no scheduling overhead.
 *       - The copy h = g is divided the same way (same rows to the same
 *         thread, which keeps those rows in that core's cache).
 *       - Iterations depend on each other, so they stay sequential. The
 *         implicit barrier at the end of each "omp for" is the
 *         synchronization the stencil needs: no thread starts copying until
 *         all of g is computed, and no thread starts the next iteration
 *         until all of h is updated (a thread's edge rows read its
 *         neighbours' rows).
 *       - ONE parallel region encloses the whole iteration loop, so the
 *         thread team is created once instead of 2T times.
 *     Variable scoping: h, g, n and limit are shared (read-only pointers and
 *     sizes); iteration, i and j are declared inside the region, so each
 *     thread has its own private copies. Each element of g and h is written
 *     by exactly one thread, so there are no race conditions and no locks
 *     or reductions are needed. Every value is computed with the same
 *     expression in the same order as the sequential code, so the result is
 *     bit-for-bit the same for any number of threads.
 *
 * Reference: problem and sequential code from the Assignment 5 handout; OpenMP
 *     directives from the OpenMP 5.x API specification (parallel, for,
 *     schedule(static), omp_get_wtime).
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>
#include <math.h>

#define DEFAULT_N 1000
#define DEFAULT_T 5000
#define MAX_N 10000
#define MAX_T 10000000L
#define MAX_THREADS 256
#define WALL_TEMP 20.0       /* walls, degrees C */
#define FIRE_TEMP 100.0      /* fireplace, degrees C */

/* point (i, j) of an (n + 1) x (n + 1) mesh stored row by row */
#define IDX(i, j) ((size_t)(i) * (size_t)(n + 1) + (size_t)(j))

/*
 * read_long: convert the command-line argument `text` to a whole number in
 * [lo, hi]. Returns 1 and stores it in *out, or prints an error and
 * returns 0.
 */
static int read_long(const char *what, const char *text, long lo, long hi,
                     long *out)
{
    char *end;
    long value;

    errno = 0;
    value = strtol(text, &end, 10);
    while (isspace((unsigned char)*end))
        end++;
    if (end == text || *end != '\0' || errno == ERANGE) {
        printf("Error: %s must be a whole number, got \"%s\".\n", what, text);
        return 0;
    }
    if (value < lo || value > hi) {
        printf("Error: %s must be from %ld to %ld, got %ld.\n",
               what, lo, hi, value);
        return 0;
    }
    *out = value;
    return 1;
}

/*
 * init_mesh: set the fixed boundary temperatures (fireplace and walls) and
 * start every interior point at the wall temperature (same as
 * heat_seq.c).
 */
static void init_mesh(double *h, double *g, int n)
{
    int i, j;
    int f_lo = (int)ceil(0.3 * n);    /* first fireplace point */
    int f_hi = (int)floor(0.7 * n);   /* last fireplace point */

    for (i = 0; i <= n; i++)
        for (j = 0; j <= n; j++)
            h[IDX(i, j)] = WALL_TEMP;
    for (j = f_lo; j <= f_hi; j++)    /* fireplace on wall i = 0 */
        h[IDX(0, j)] = FIRE_TEMP;
    memcpy(g, h, sizeof(double) * (size_t)(n + 1) * (size_t)(n + 1));
}

/* write_mesh: save the temperatures for the contour plot */
static int write_mesh(const char *name, const double *h, int n)
{
    int i, j;
    FILE *fp = fopen(name, "w");

    if (fp == NULL) {
        printf("Error: cannot open %s for writing.\n", name);
        return 0;
    }
    fprintf(fp, "%d\n", n);
    for (i = 0; i <= n; i++) {
        for (j = 0; j <= n; j++)
            fprintf(fp, j < n ? "%.6f " : "%.6f\n", h[IDX(i, j)]);
    }
    fclose(fp);
    return 1;
}

int main(int argc, char **argv)
{
    long n_in = DEFAULT_N, t_in = DEFAULT_T, p_in = omp_get_num_procs();
    int n, limit, nthreads, used = 0, i, j;
    double *h, *g;
    double start, elapsed, sum, change, d;

    if (argc > 5 ||
        (argc > 1 && !read_long("N", argv[1], 2, MAX_N, &n_in)) ||
        (argc > 2 && !read_long("T", argv[2], 1, MAX_T, &t_in)) ||
        (argc > 3 && !read_long("threads", argv[3], 1, MAX_THREADS, &p_in))) {
        printf("Usage: %s [N] [T] [threads] [outfile]\n", argv[0]);
        return 1;
    }
    n = (int)n_in;
    limit = (int)t_in;
    nthreads = (int)p_in;

    h = malloc(sizeof(double) * (size_t)(n + 1) * (size_t)(n + 1));
    g = malloc(sizeof(double) * (size_t)(n + 1) * (size_t)(n + 1));
    if (h == NULL || g == NULL) {
        printf("Error: not enough memory for N = %d.\n", n);
        return 1;
    }
    init_mesh(h, g, n);                 /* set-up: not timed */
    omp_set_num_threads(nthreads);      /* team size for the region below */

    printf("heat_omp: heat distribution, OpenMP Jacobi\n");

    start = omp_get_wtime();            /* start timing */
    /* Thread creation: the team is forked ONCE for all T iterations. */
#pragma omp parallel default(none) shared(h, g, n, limit, used)
    {
        int iteration, ii, jj;          /* private to each thread */

#pragma omp single nowait
        used = omp_get_num_threads();   /* record the real team size */

        for (iteration = 0; iteration < limit; iteration++) {
            /* Work division: the interior rows are split into equal
               blocks, one per thread. Implicit barrier at the end: all of
               g is ready before any thread copies. */
#pragma omp for schedule(static)
            for (ii = 1; ii < n; ii++)
                for (jj = 1; jj < n; jj++)
                    g[IDX(ii, jj)] = 0.25 * (h[IDX(ii - 1, jj)] +
                                             h[IDX(ii + 1, jj)] +
                                             h[IDX(ii, jj - 1)] +
                                             h[IDX(ii, jj + 1)]);
            /* update points h = g, same rows to the same thread. Implicit
               barrier at the end: all of h is new before the next
               iteration reads it. */
#pragma omp for schedule(static)
            for (ii = 1; ii < n; ii++)
                for (jj = 1; jj < n; jj++)
                    h[IDX(ii, jj)] = g[IDX(ii, jj)];
        }
    }   /* threads join here */
    elapsed = omp_get_wtime() - start;  /* stop timing */

    printf("N = %d (%d x %d points), T = %d iterations, threads = %d\n",
           n, n + 1, n + 1, limit, used);

    /* results (not timed, computed sequentially in the same order as
       heat_seq so the checksum can be compared exactly) */
    sum = 0.0;
    change = 0.0;
    for (i = 0; i <= n; i++)
        for (j = 0; j <= n; j++)
            sum += h[IDX(i, j)];
    for (i = 1; i < n; i++)
        for (j = 1; j < n; j++) {
            d = fabs(0.25 * (h[IDX(i - 1, j)] + h[IDX(i + 1, j)] +
                             h[IDX(i, j - 1)] + h[IDX(i, j + 1)]) -
                     h[IDX(i, j)]);
            if (d > change)
                change = d;
        }

    printf("Elapsed time : %.6f s\n", elapsed);
    printf("Temperature  : near fireplace (y=0.5ft, x=5ft) = %.4f C, "
           "centre (5ft, 5ft) = %.4f C\n",
           h[IDX(n / 20, n / 2)], h[IDX(n / 2, n / 2)]);
    printf("Checksum     : %.10f\n", sum);
    printf("Max change   : %.3e C (one more iteration)\n", change);

    if (argc == 5) {
        if (!write_mesh(argv[4], h, n))
            return 1;
        printf("Mesh written : %s\n", argv[4]);
    }

    free(h);
    free(g);
    return 0;
}
