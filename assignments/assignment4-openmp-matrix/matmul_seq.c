/*
 * File: matmul_seq.c
 * Name: Ahmad Nur Bukhari
 * Date: 21 Nov 2026
 * How to compile & execute:
 *     clang -Wall -Wextra -Xpreprocessor -fopenmp \
 *           -I"$(brew --prefix libomp)/include" -L"$(brew --prefix libomp)/lib" \
 *           -lomp matmul_seq.c -o matmul_seq
 *     ./matmul_seq            (asks for N)
 *     ./matmul_seq 590        (N given on the command line)
 * Input: matrix size N (1 to MAX_N).
 * Output: the time of each of the RUNS timed repetitions (after an
 *     untimed warm-up), their average, and a
 *     check of every element of C against the exact answer.
 * Description: This program implements the given SEQUENTIAL N x N matrix
 *     multiplication C = A * B with no parallel loop. It gives the
 *     sequential time t_s used for the speedup of matmul_outer.c and matmul_middle.c.
 *     omp.h is used only for the omp_get_wtime() timer.
 *
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>
#include <unistd.h>     /* isatty() */

#ifndef MAX_N
#define MAX_N 590       /* largest N without a segmentation fault */
#endif
#define RUNS 10         /* timed repetitions that are averaged */
#define WARMUP_S 0.2    /* seconds of untimed warm-up before timing */

/*
 * read_int: get one whole number from the command-line argument `arg` or,
 * if arg is NULL, from the user (prompt + one line of standard input).
 * The value must be a whole number in [lo, hi] with nothing else on the
 * line. Returns 1 and stores the value in *out, or prints an error and
 * returns 0.
 */
static int read_int(const char *what, const char *arg, long lo, long hi,
                    int *out)
{
    char line[128];
    const char *text;
    char *end;
    long value;

    if (arg != NULL) {
        text = arg;
    } else {
        printf("Enter %s (%ld-%ld): ", what, lo, hi);
        fflush(stdout);
        if (fgets(line, sizeof line, stdin) == NULL) {
            printf("\nError: no input for %s.\n", what);
            return 0;
        }
        if (!isatty(fileno(stdin)))  /* piped input: show what was read */
            printf("%s", line);
        line[strcspn(line, "\n")] = '\0';
        text = line;
    }

    errno = 0;
    value = strtol(text, &end, 10);
    while (isspace((unsigned char)*end))   /* allow trailing spaces */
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
    *out = (int)value;
    return 1;
}

int main(int argc, char **argv)
{
    int n;
    int i, j, k, run;
    double sum;
    double start, end, wstart, t[RUNS], total = 0.0; /* timing */
    double s1, s2, expect;
    long bad = -1;

    if (argc > 2) {
        printf("Usage: %s [N]\n", argv[0]);
        return 1;
    }
    printf("matmul_seq: sequential matrix multiplication\n");
    if (!read_int("matrix size N", argc == 2 ? argv[1] : NULL, 1, MAX_N, &n))
        return 1;

    {
        /* the matrices, sized from the user's N (on the stack) */
        double A[n][n], B[n][n], C[n][n];

        /* fill the matrices (not timed) */
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                A[i][j] = j * 1;
                B[i][j] = i * j + 2;
                C[i][j] = j - i * 2;
            }
        }

        printf("N = %d, threads = 1 (sequential), runs = %d (after warm-up)\n", n, RUNS);
        /* run = -1 is an untimed warm-up, repeated until WARMUP_S seconds
           have passed. It lets macOS move the program to the fast cores
           and raise the clock, and (in the parallel versions) lets OpenMP
           create its threads, before any time is recorded. Runs 0 to
           RUNS-1 are the timed runs. */
        wstart = omp_get_wtime();
        for (run = -1; run < RUNS; run++) {
            start = omp_get_wtime();   /* start time measurement */
            for (i = 0; i < n; i++) {
                for (j = 0; j < n; j++) {
                    sum = 0;
                    for (k = 0; k < n; k++) {
                        sum += A[i][k] * B[k][j];
                    }
                    C[i][j] = sum;
                }
            }
            end = omp_get_wtime();     /* end time measurement */
            if (run < 0) {             /* warm-up: not recorded */
                if (end - wstart < WARMUP_S)
                    run = -2;          /* repeat the warm-up */
            } else {
                t[run] = end - start;
                total += t[run];
            }
        }
        /* print every run time (5 per line) and the average */
        printf("Run times (s):");
        for (run = 0; run < RUNS; run++)
            printf("%s %.6f", (run == 5) ? "\n              " : "", t[run]);
        printf("\nAverage time : %.6f s\n", total / RUNS);

        /* Result check: with A[i][k] = k and B[k][j] = k*j + 2,
           C[i][j] = j * sum(k^2) + 2 * sum(k) for k = 0..n-1, which is
           j*(n-1)n(2n-1)/6 + n(n-1). These are whole numbers below 2^53,
           so the computed C must match exactly. */
        s1 = (double)n * (n - 1);
        s2 = (double)(n - 1) * n * (2.0 * n - 1) / 6.0;
        for (i = 0; i < n && bad < 0; i++)
            for (j = 0; j < n && bad < 0; j++) {
                expect = j * s2 + s1;
                if (C[i][j] != expect)
                    bad = (long)i * n + j;
            }
        if (bad < 0)
            printf("Result check : PASSED (all %ld elements of C correct)\n",
                   (long)n * n);
        else
            printf("Result check : FAILED at C[%ld][%ld]\n", bad / n, bad % n);
        return bad < 0 ? 0 : 1;
    }
}
