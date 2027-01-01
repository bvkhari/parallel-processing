/*
 * File: matmul_middle.c
 * Name: Ahmad Nur Bukhari
 * Date: 21 Nov 2026
 * How to compile & execute:
 *     clang -Wall -Wextra -Xpreprocessor -fopenmp \
 *           -I"$(brew --prefix libomp)/include" -L"$(brew --prefix libomp)/lib" \
 *           -lomp matmul_middle.c -o matmul_middle
 *     ./matmul_middle              (asks for N and the number of threads)
 *     ./matmul_middle 590 8        (N and threads given on the command line)
 * Input: matrix size N (1 to MAX_N) and number of threads (1 to MAX_THREADS).
 * Output: the time of each of the RUNS timed repetitions (after an
 *     untimed warm-up), their average, and a
 *     check of every element of C against the exact answer.
 * Description: This program implements N x N matrix multiplication C = A * B
 *     in parallel with OpenMP by parallelizing the MIDDLE (j) loop; the
 *     outer (i) loop is not parallelized. For each row i, the columns of
 *     that row are divided among the threads, so a parallel region is
 *     created and ended once per row (N times per multiplication). Because
 *     single timings vary from run to run, the multiplication is repeated
 *     RUNS times and the average time is reported.
 *
 *     A, B and C are local (variable-length) arrays, so they are stored on
 *     the main thread's stack: 3 * 8 * N * N bytes. With the 8 MB stack on
 *     this Mac, N = 590 is the largest size that runs; N = 591 gives a
 *     segmentation fault (found with find_max_n.sh). MAX_N is set to 590.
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
#define MAX_THREADS 256 /* upper limit accepted for the thread count */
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
    int n, nthreads;
    int i, j, k, run;
    double sum;
    double start, end, wstart, t[RUNS], total = 0.0; /* timing */
    double s1, s2, expect;
    long bad = -1;

    if (argc != 1 && argc != 3) {
        printf("Usage: %s [N threads]\n", argv[0]);
        return 1;
    }
    printf("matmul_middle: matrix multiplication, MIDDLE loop parallelized\n");
    if (!read_int("matrix size N", argc == 3 ? argv[1] : NULL, 1, MAX_N, &n) ||
        !read_int("number of threads", argc == 3 ? argv[2] : NULL,
                  1, MAX_THREADS, &nthreads))
        return 1;

    {
        /* the matrices, sized from the user's N (on the stack) */
        double A[n][n], B[n][n], C[n][n];

        /* Thread creation: every later parallel region forks a team of
           nthreads threads (the master thread plus nthreads - 1 others). */
        omp_set_num_threads(nthreads);

        /* fill the matrices (sequential, not timed) */
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                A[i][j] = j * 1;
                B[i][j] = i * j + 2;
                C[i][j] = j - i * 2;
            }
        }

        printf("N = %d, threads = %d, runs = %d (after warm-up)\n",
               n, omp_get_max_threads(), RUNS);
        /* run = -1 is an untimed warm-up, repeated until WARMUP_S seconds
           have passed. It lets macOS move the program to the fast cores
           and raise the clock, and (in the parallel versions) lets OpenMP
           create its threads, before any time is recorded. Runs 0 to
           RUNS-1 are the timed runs. */
        wstart = omp_get_wtime();
        for (run = -1; run < RUNS; run++) {
            start = omp_get_wtime();   /* start time measurement */

            /* The OUTER i loop has no pragma: only the master thread runs
               it, one row at a time. */
            for (i = 0; i < n; i++) {
                /* Thread creation: a team is forked here for EVERY row i,
                   so n fork/join pairs happen per multiplication.
                   Work division: "parallel for" splits the n iterations of
                   the MIDDLE j loop among the threads. With the default
                   static schedule, thread t gets a block of about
                   n/nthreads consecutive columns of row i.
                   Data scope: j (the loop index) is private automatically;
                   k and sum are declared private so each thread has its own
                   copy (sharing them would be a race condition). i is
                   shared and only read inside the region. A, B and C are
                   shared: each thread writes different elements of row i
                   of C, so no locking is needed. */
                #pragma omp parallel for private(k, sum)
                for (j = 0; j < n; j++) {
                    sum = 0;
                    for (k = 0; k < n; k++) {
                        sum += A[i][k] * B[k][j];
                    }
                    C[i][j] = sum;
                }
                /* Synchronization and joining: the j loop ends with an
                   implicit barrier, so all threads finish row i before the
                   team joins. The master thread then moves on to row i + 1
                   and forks a new team. */
            }
            /* after the last row, C is complete when the timer is read */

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
