/*
 * cluster_check.c - verifies that an MPI cluster is working.
 *
 * Runs four checks and prints PASS/FAIL for each:
 *   1. Nodes     - every expected machine joined the job
 *   2. Ring      - a token passes through every process in turn
 *   3. Messages  - data sent to each process returns uncorrupted;
 *                  also measures latency and throughput
 *   4. Compute   - calculates pi on one process, then on all of them,
 *                  and checks the answer and the speedup
 *
 * Build: mpicc -O2 -Wall -o cluster_check cluster_check.c -lm
 * Run:   mpirun -np 12 --hostfile hosts ./cluster_check 3
 *        (the final argument is the expected node count, default 3)
 *
 * The exit status is 0 if every check passed and 1 otherwise.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

#define DEFAULT_NODES 3
#define PI_STEPS 200000000L
#define SMALL_BYTES 8
#define SMALL_ROUNDS 1000
#define LARGE_BYTES (1024 * 1024)
#define LARGE_ROUNDS 20
#define MIN_EFFICIENCY 0.5 /* speedup must reach 50% of the process count */

static const double PI = 3.141592653589793238462643;

static int report(const char *name, int ok)
{
    printf("  Result: %s  [%s]\n\n", ok ? "PASS" : "FAIL", name);
    return ok;
}

/* Check 1: list each process and count the distinct machines. */
static int check_nodes(int rank, int size, int expected, char *names)
{
    char name[MPI_MAX_PROCESSOR_NAME] = {0};
    int len, cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int *all_cores = rank == 0 ? malloc(size * sizeof(int)) : NULL;
    int ok = 1;

    MPI_Get_processor_name(name, &len);
    MPI_Gather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
               names, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gather(&cores, 1, MPI_INT, all_cores, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int unique = 0;
        printf("[1] Nodes\n");
        for (int i = 0; i < size; i++) {
            const char *n = names + i * MPI_MAX_PROCESSOR_NAME;
            int seen = 0;
            for (int j = 0; j < i; j++)
                if (strcmp(n, names + j * MPI_MAX_PROCESSOR_NAME) == 0)
                    seen = 1;
            if (!seen)
                unique++;
            printf("  rank %2d on %-20s (%d cores)\n", i, n, all_cores[i]);
        }
        ok = unique == expected;
        printf("  Found %d node(s), expected %d\n", unique, expected);
        report("nodes", ok);
        free(all_cores);
    }
    return ok;
}

/* Check 2: a token visits ranks 1..n-1 and back to 0, each adding its rank. */
static int check_ring(int rank, int size)
{
    long token = 0;
    int ok = 1;

    if (rank == 0) {
        long expected = (long)size * (size - 1) / 2;
        MPI_Send(&token, 1, MPI_LONG, 1, 0, MPI_COMM_WORLD);
        MPI_Recv(&token, 1, MPI_LONG, size - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        ok = token == expected;
        printf("[2] Ring\n  Token returned %ld, expected %ld\n", token, expected);
        report("ring", ok);
    } else {
        MPI_Recv(&token, 1, MPI_LONG, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        token += rank;
        MPI_Send(&token, 1, MPI_LONG, (rank + 1) % size, 0, MPI_COMM_WORLD);
    }
    return ok;
}

/* Rank 0 side of a ping-pong. Returns send+receive seconds; *bad counts corrupted rounds. */
static double ping(int peer, unsigned char *tx, unsigned char *rx, int bytes, int rounds, int *bad)
{
    double total = 0.0;
    for (int i = 0; i < bytes; i++)
        tx[i] = (unsigned char)(i * 31 + peer);

    for (int r = 0; r < rounds; r++) {
        memset(rx, 0, bytes);
        double start = MPI_Wtime();
        MPI_Send(tx, bytes, MPI_BYTE, peer, 1, MPI_COMM_WORLD);
        MPI_Recv(rx, bytes, MPI_BYTE, peer, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        total += MPI_Wtime() - start;
        if (memcmp(tx, rx, bytes) != 0)
            (*bad)++;
    }
    return total;
}

static void pong(unsigned char *rx, int bytes, int rounds)
{
    for (int r = 0; r < rounds; r++) {
        MPI_Recv(rx, bytes, MPI_BYTE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(rx, bytes, MPI_BYTE, 0, 1, MPI_COMM_WORLD);
    }
}

/* Check 3: echo data off every other rank; verify it and measure the link. */
static int check_messages(int rank, int size, const char *names)
{
    unsigned char *tx = malloc(LARGE_BYTES), *rx = malloc(LARGE_BYTES);
    int ok = 1;

    if (rank == 0) {
        int bad = 0;
        printf("[3] Messages (from rank 0)\n");
        printf("  %-5s %-20s %14s %14s\n", "rank", "node", "latency (us)", "speed (MB/s)");
        for (int peer = 1; peer < size; peer++) {
            double small = ping(peer, tx, rx, SMALL_BYTES, SMALL_ROUNDS, &bad);
            double large = ping(peer, tx, rx, LARGE_BYTES, LARGE_ROUNDS, &bad);
            printf("  %-5d %-20s %14.1f %14.1f\n", peer,
                   names + peer * MPI_MAX_PROCESSOR_NAME,
                   small / SMALL_ROUNDS / 2.0 * 1e6,
                   2.0 * LARGE_BYTES * LARGE_ROUNDS / large / 1e6);
        }
        ok = bad == 0;
        printf("  Corrupted rounds: %d\n", bad);
        report("messages", ok);
    } else {
        pong(rx, SMALL_BYTES, SMALL_ROUNDS);
        pong(rx, LARGE_BYTES, LARGE_ROUNDS);
    }
    free(tx);
    free(rx);
    return ok;
}

/* Midpoint-rule integral of 4/(1+x^2) over this rank's share of the steps. */
static double pi_part(int rank, int size)
{
    const double h = 1.0 / PI_STEPS;
    double sum = 0.0;
    for (long i = rank; i < PI_STEPS; i += size) {
        double x = (i + 0.5) * h;
        sum += 4.0 / (1.0 + x * x);
    }
    return sum * h;
}

/* Check 4: compute pi alone, then together, and compare the results. */
static int check_compute(int rank, int size, const char *names)
{
    double serial = 0.0, local, result, start, elapsed, local_time;
    double *times = rank == 0 ? malloc(size * sizeof(double)) : NULL;
    int ok = 1;

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        start = MPI_Wtime();
        volatile double one = pi_part(0, 1);
        (void)one;
        serial = MPI_Wtime() - start;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    local = pi_part(rank, size);
    local_time = MPI_Wtime() - start;
    MPI_Reduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    elapsed = MPI_Wtime() - start;
    MPI_Gather(&local_time, 1, MPI_DOUBLE, times, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double error = fabs(result - PI);
        double speedup = serial / elapsed;
        int fast = 0, slow = 0;

        for (int i = 1; i < size; i++) {
            if (times[i] < times[fast]) fast = i;
            if (times[i] > times[slow]) slow = i;
        }
        ok = error < 1e-8 && speedup >= MIN_EFFICIENCY * size;

        printf("[4] Compute (pi, %ld steps)\n", PI_STEPS);
        printf("  Pi result      : %.12f (error %.1e)\n", result, error);
        printf("  1 process      : %.3f s\n", serial);
        printf("  %2d processes   : %.3f s\n", size, elapsed);
        printf("  Speedup        : %.2fx (need at least %.2fx)\n", speedup, MIN_EFFICIENCY * size);
        printf("  Fastest rank   : %d on %s (%.3f s)\n", fast,
               names + fast * MPI_MAX_PROCESSOR_NAME, times[fast]);
        printf("  Slowest rank   : %d on %s (%.3f s)\n", slow,
               names + slow * MPI_MAX_PROCESSOR_NAME, times[slow]);
        report("compute", ok);
        free(times);
    }
    return ok;
}

int main(int argc, char **argv)
{
    int rank, size, ok = 1;
    int expected = argc > 1 ? atoi(argv[1]) : DEFAULT_NODES;
    char *names;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0)
            fprintf(stderr, "Need at least 2 processes. Start this program with mpirun.\n");
        MPI_Finalize();
        return 1;
    }

    names = rank == 0 ? malloc(size * MPI_MAX_PROCESSOR_NAME) : NULL;
    if (rank == 0)
        printf("=== Cluster check: %d processes ===\n\n", size);

    ok &= check_nodes(rank, size, expected, names);
    ok &= check_ring(rank, size);
    ok &= check_messages(rank, size, names);
    ok &= check_compute(rank, size, names);

    if (rank == 0) {
        printf("=== %s ===\n", ok ? "CLUSTER OK: all checks passed" : "PROBLEM: at least one check failed");
        fflush(stdout);
        free(names);
    }

    MPI_Finalize();
    return ok ? 0 : 1;
}
