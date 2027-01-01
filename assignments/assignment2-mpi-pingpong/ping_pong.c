/*
 * File: ping_pong.c
 * Name: Ahmad Nur Bukhari
 * Due Date: 19 October 2026, before 10:00
 * How to compile & execute:
 *     mpicc ping_pong.c -o ping_pong
 *     mpirun -np 2 ./ping_pong
 * Description: This program implements an MPI ping-pong benchmark that
 *     measures the average one-way transfer time and bandwidth for the
 *     data types char, short, int, long and long double, for message
 *     sizes from 0 to 131,072 bytes, and estimates latency and bandwidth
 *     with a least-squares fit.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define MESSAGE_COUNT 100
#define NUM_RUNS      5
#define MAX_BYTES     131072
#define TAG           0
#define GB            1073741824.0

/* A data type to test: name, MPI datatype and byte size */
typedef struct {
    const char  *name;
    MPI_Datatype mpi_type;
    int          size;
} DataType;

/* Message sizes: 0, 4, 8, ..., 512, then every multiple of 1024 up to MAX_BYTES */
int build_sizes(int *sizes)
{
    int n = 0;
    int bytes;

    sizes[n++] = 0;
    for (bytes = 4; bytes < 1024; bytes *= 2)
        sizes[n++] = bytes;
    for (bytes = 1024; bytes <= MAX_BYTES; bytes += 1024)
        sizes[n++] = bytes;
    return n;
}

/* Ping-pong MESSAGE_COUNT times; rank 0 returns the average one-way time */
double ping_pong(int my_rank, void *buffer, int count, MPI_Datatype type)
{
    double start, elapsed;
    int i, received;
    MPI_Status status;

    /* Start both processes together */
    MPI_Barrier(MPI_COMM_WORLD);

    if (my_rank == 0) {
        /* master: time the send/receive loop */
        start = MPI_Wtime();
        for (i = 0; i < MESSAGE_COUNT; i++) {
            MPI_Send(buffer, count, type, 1, TAG, MPI_COMM_WORLD);
            MPI_Recv(buffer, count, type, 1, TAG, MPI_COMM_WORLD, &status);
        }
        elapsed = MPI_Wtime() - start;

        /* Check the returned message has the same size as the one sent */
        MPI_Get_count(&status, type, &received);
        if (received != count)
            fprintf(stderr, "Error: sent %d elements but received %d\n", count, received);

        /* 2 messages per round trip */
        return elapsed / (2.0 * MESSAGE_COUNT);
    } else {
        /* slave: send every message back */
        for (i = 0; i < MESSAGE_COUNT; i++) {
            MPI_Recv(buffer, count, type, 0, TAG, MPI_COMM_WORLD, &status);
            MPI_Send(buffer, count, type, 0, TAG, MPI_COMM_WORLD);
        }
        return 0.0;
    }
}

int main(int argc, char *argv[])
{
    int my_rank, num_procs;
    int sizes[200], num_sizes;
    double times[200];
    int used[200];
    char *buffer;
    int t, s, run;

    /* Data types to test, with byte sizes from sizeof() */
    DataType types[] = {
        { "char",        MPI_CHAR,        sizeof(char)        },
        { "short",       MPI_SHORT,       sizeof(short)       },
        { "int",         MPI_INT,         sizeof(int)         },
        { "long",        MPI_LONG,        sizeof(long)        },
        { "long double", MPI_LONG_DOUBLE, sizeof(long double) }
    };
    int num_types = sizeof(types) / sizeof(types[0]);

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    /* Stop unless there are exactly 2 processes */
    if (num_procs != 2) {
        if (my_rank == 0)
            fprintf(stderr, "Error: this program needs exactly 2 processes, "
                            "but %d were started.\n"
                            "Run it with: mpirun -np 2 ./ping_pong\n", num_procs);
        MPI_Finalize();
        return 1;
    }

    /* Message sizes and buffer */
    num_sizes = build_sizes(sizes);
    buffer = calloc(MAX_BYTES, 1);
    if (buffer == NULL) {
        fprintf(stderr, "Rank %d: out of memory\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Print the byte sizes on this system */
    if (my_rank == 0) {
        printf("Byte sizes on this system:\n");
        for (t = 0; t < num_types; t++)
            printf("  sizeof(%-11s) = %2d bytes\n", types[t].name, types[t].size);
        printf("\nMESSAGE_COUNT = %d round trips, averaged over %d runs\n",
               MESSAGE_COUNT, NUM_RUNS);
    }

    for (t = 0; t < num_types; t++) {
        int elem = types[t].size;

        /* Untimed warm-up */
        ping_pong(my_rank, buffer, MAX_BYTES / elem, types[t].mpi_type);

        /* Time each size, averaged over NUM_RUNS; skip sizes that are not whole elements */
        for (s = 0; s < num_sizes; s++) {
            int bytes = sizes[s];
            double total = 0.0;

            used[s] = (bytes % elem == 0);
            if (!used[s])
                continue;

            for (run = 0; run < NUM_RUNS; run++)
                total += ping_pong(my_rank, buffer, bytes / elem, types[t].mpi_type);
            times[s] = total / NUM_RUNS;
        }

        if (my_rank == 0) {
            double sum_x = 0, sum_y = 0, sum_xx = 0, sum_xy = 0;
            double slope, intercept;
            int n = 0;

            /* Print time and bandwidth (size / time) for each size, and collect sums for the fit */
            printf("\n%s data type (%d bytes per element):\n", types[t].name, elem);
            for (s = 0; s < num_sizes; s++) {
                double bandwidth;

                if (!used[s])
                    continue;

                bandwidth = (times[s] > 0) ? sizes[s] / times[s] / GB : 0.0;
                printf("Transfer size (B): %10d, Transfer Time (s): %15.9f, "
                       "Bandwidth (GB/s): %15.9f\n", sizes[s], times[s], bandwidth);

                sum_x  += sizes[s];
                sum_y  += times[s];
                sum_xx += (double)sizes[s] * sizes[s];
                sum_xy += sizes[s] * times[s];
                n++;
            }

            /* Least-squares fit: latency = intercept, bandwidth = 1 / slope */
            slope     = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x * sum_x);
            intercept = (sum_y - slope * sum_x) / n;
            printf("Least squares: time = %.9f s + %.6e s/B * size\n", intercept, slope);
            printf("  Latency (intercept)          = %.3f microseconds\n", intercept * 1e6);
            printf("  Latency (1/2 ping-pong of 0 B) = %.3f microseconds\n", times[0] * 1e6);
            printf("  Bandwidth (1 / slope)        = %.3f GB/s\n", 1.0 / slope / GB);
        }
    }

    free(buffer);
    MPI_Finalize();
    return 0;
}
