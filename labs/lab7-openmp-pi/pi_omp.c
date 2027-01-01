#include <omp.h>
#include <stdio.h>
#include <math.h>

#define MAX_THREADS 64 /* largest team this program accepts */

static long num_steps = 100000;
double step;

int main(int argc, char *argv[])
{
    int i, nthreads = 1;       /* nthreads is set by one thread in the team */
    double pi, sum[MAX_THREADS]; /* one partial sum for each thread */
    double start, stop;
    (void)argc; (void)argv;

    step = 1.0 / (double)num_steps;

    start = omp_get_wtime(); /* wall-clock time before the parallel part */

    /* Fork a team of threads. i, id, x and my_sum are declared inside the
       region, so every thread has its own private copy; step, num_steps,
       sum and nthreads are declared outside, so they are shared. */
#pragma omp parallel
    {
        int j, id, nthrds; /* private: declared inside the region */
        double x, my_sum;  /* private */

        id = omp_get_thread_num();      /* my thread number */
        nthrds = omp_get_num_threads(); /* size of the team */
        if (id == 0)
            nthreads = nthrds;  /* only one thread writes the shared variable */

        if (nthrds <= MAX_THREADS) {
            my_sum = 0.0;
            /* cyclic split of the rectangles between the threads */
            for (j = id; j < num_steps; j += nthrds) {
                x = (j + 0.5) * step;
                my_sum = my_sum + 4.0 / (1.0 + x * x);
            }
            sum[id] = my_sum; /* each thread writes only its own element */
        }
    } /* all threads join here (implicit barrier) */

    if (nthreads > MAX_THREADS) {
        printf("Error: %d threads is more than MAX_THREADS (%d)\n",
               nthreads, MAX_THREADS);
        return (1);
    }

    /* the master adds up the partial sums */
    pi = 0.0;
    for (i = 0; i < nthreads; i++)
        pi = pi + sum[i];
    pi = pi * step;

    stop = omp_get_wtime();

    printf("Number of threads = %d\n", nthreads);
    printf("num_steps         = %ld\n", num_steps);
    printf("pi                = %.15f\n", pi);
    printf("error             = %.3e\n", fabs(pi - M_PI));
    printf("time              = %.6f seconds\n", stop - start);
    return (0);
}
