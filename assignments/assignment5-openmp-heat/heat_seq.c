/*
 * File: heat_seq.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 11 Dec 2026, 09:00
 * How to compile & execute:
 *     clang -O2 -Wall -Wextra heat_seq.c -o heat_seq
 *     ./heat_seq                       (N = 1000, T = 5000, no file)
 *     ./heat_seq 1000 5000 heat_seq.txt
 * Input (all optional, on the command line):
 *     N        number of intervals in each direction (2 to 10000), so the
 *              mesh has (N + 1) x (N + 1) points. Default 1000.
 *     T        number of Jacobi iterations (1 to 10000000). Default 5000.
 *     outfile  if given, the final temperatures are written to this file
 *              (first line "N", then N + 1 lines of N + 1 values) for the
 *              colour contour plot made by plot_contour.py.
 * Output: N, T, the elapsed time of the T iterations, the temperature at a
 *     few points, a checksum (sum of all points) and the largest change one
 *     more iteration would make (how close the mesh is to steady state).
 * Description: This program implements the static heat distribution of a
 *     10 ft x 10 ft room with a fireplace, solved by Jacobi iteration of the
 *     finite-difference (Laplace) stencil:
 *
 *         g[i][j] = 0.25 * (h[i-1][j] + h[i+1][j] + h[i][j-1] + h[i][j+1])
 *
 *     for every interior point 0 < i < N, 0 < j < N, then h = g, repeated
 *     T times. Each new value uses only OLD values (held in h), which is
 *     what makes it Jacobi iteration. This is the sequential baseline (ts)
 *     for the OpenMP version heat_omp.c.
 *
 *     Boundary (fixed temperatures, Figure 1 of the handout):
 *         row i = 0 is the fireplace wall. The fireplace is 4 ft wide and
 *         centred, so it covers 30% to 70% of the wall (j from 0.3N to
 *         0.7N) at 100 C. The rest of that wall and the other three walls
 *         are 20 C. Point (i, j) is at x = 10 j / N ft, y = 10 i / N ft.
 *
 *     Only the iteration loop is timed (set-up and file output are not).
 *     The two (N + 1) x (N + 1) arrays take 16 MB at N = 1000, which is too
 *     big for the 8 MB stack, so they are allocated with malloc.
 *
 * Reference: the sequential code and the problem are from the Assignment 5
 *     handout (Heat Distribution); stencil pattern as in the lecture notes
 *     on iterative / synchronous computations.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

#define DEFAULT_N 1000
#define DEFAULT_T 5000
#define MAX_N 10000
#define MAX_T 10000000L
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

/* wall-clock time in seconds */
static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/*
 * init_mesh: set the fixed boundary temperatures (fireplace and walls) and
 * start every interior point at the wall temperature. The boundary is
 * copied into g as well, although only interior points of g are used.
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
    long n_in = DEFAULT_N, t_in = DEFAULT_T;
    int n, limit, iteration, i, j;
    double *h, *g;
    double start, elapsed, sum, change, d;

    if (argc > 4) {
        printf("Usage: %s [N] [T] [outfile]\n", argv[0]);
        return 1;
    }
    if ((argc > 1 && !read_long("N", argv[1], 2, MAX_N, &n_in)) ||
        (argc > 2 && !read_long("T", argv[2], 1, MAX_T, &t_in))) {
        printf("Usage: %s [N] [T] [outfile]\n", argv[0]);
        return 1;
    }
    n = (int)n_in;
    limit = (int)t_in;

    h = malloc(sizeof(double) * (size_t)(n + 1) * (size_t)(n + 1));
    g = malloc(sizeof(double) * (size_t)(n + 1) * (size_t)(n + 1));
    if (h == NULL || g == NULL) {
        printf("Error: not enough memory for N = %d.\n", n);
        return 1;
    }
    init_mesh(h, g, n);

    printf("heat_seq: heat distribution, sequential Jacobi\n");
    printf("N = %d (%d x %d points), T = %d iterations\n",
           n, n + 1, n + 1, limit);

    start = now();                           /* start timing */
    for (iteration = 0; iteration < limit; iteration++) {
        /* new value of each interior point = average of its 4 neighbours
           from the previous iteration */
        for (i = 1; i < n; i++)
            for (j = 1; j < n; j++)
                g[IDX(i, j)] = 0.25 * (h[IDX(i - 1, j)] + h[IDX(i + 1, j)] +
                                       h[IDX(i, j - 1)] + h[IDX(i, j + 1)]);
        /* update points: h = g */
        for (i = 1; i < n; i++)
            for (j = 1; j < n; j++)
                h[IDX(i, j)] = g[IDX(i, j)];
    }
    elapsed = now() - start;                 /* stop timing */

    /* results (not timed): checksum, and the largest change one more
       iteration would make, which shows how near steady state we are */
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

    if (argc == 4) {
        if (!write_mesh(argv[3], h, n))
            return 1;
        printf("Mesh written : %s\n", argv[3]);
    }

    free(h);
    free(g);
    return 0;
}
