/*
 * File: sudoku_mpi.c
 * Name: Group project, Parallel Processing (TMS4013)
 * Due Date: 30 Dec 2026, 17:00
 * How to compile & execute:
 *     mpicc -O3 -std=gnu11 -o sudoku_mpi sudoku_mpi.c -lm
 *     mpirun -np 4 ./sudoku_mpi                    (the program asks for input)
 *     mpirun -np 16 --oversubscribe ./sudoku_mpi -y -i samples/sudoku_100.png -C
 *     mpirun -np 4 ./sudoku_mpi -y -n 25 -i samples/sudoku_25.png   (a 25x25 Sudoku; any N = 4, 9, 16 ... 100)
 *   Raspberry Pi cluster (copy the program to every node first):
 *     mpirun --host node1:4,node2:4,node3:4 --map-by node -np 12 ./sudoku_mpi
 * Input: an N x N puzzle, N = 4, 9, 16 ... 100, given as a picture (.png .jpg .bmp); the size is found from the grid. Pictures only.
 * Output: solutions, checksum, nodes, execution time, task distribution per process and the first solution (also saved in solution.txt)
 * Description: Distributed-memory version in SPMD style. Every process builds the
 *              same task list, so only task numbers are sent. With the dynamic
 *              schedule, rank 0 is the manager and hands out tasks on request.
 */
#include <mpi.h>
#include "sudoku100.h"
#include "progress.h"

#define TAG_REQUEST 1
#define TAG_WORK 2

static void manager(long ntasks, int chunk, int workers)
{
    long next = 0;
    int stopped = 0;
    while (stopped < workers) {
        int dummy;
        MPI_Status st;
        while (P.on) {                  /* wait for a request, keep the bar moving */
            int flag = 0;
            MPI_Iprobe(MPI_ANY_SOURCE, TAG_REQUEST, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
            if (flag)
                break;
            prog_mpi_pump();
            struct timespec ts = {0, 100 * 1000};
            nanosleep(&ts, NULL);
        }
        MPI_Recv(&dummy, 1, MPI_INT, MPI_ANY_SOURCE, TAG_REQUEST, MPI_COMM_WORLD, &st);
        long job[2] = {next, 0};
        if (next < ntasks) {
            job[1] = ntasks - next < chunk ? ntasks - next : chunk;
            next += job[1];
        } else {
            stopped++;
        }
        MPI_Send(job, 2, MPI_LONG, st.MPI_SOURCE, TAG_WORK, MPI_COMM_WORLD);
    }
}

int main(int argc, char **argv)
{
    int rank, p, status = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    init_tables();

    Options o;
    status = parse_options(argc, argv, &o);
    if (!status && rank == 0)
        status = get_puzzle(&o, 0);       /* only rank 0 talks to the user */
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (status) {
        MPI_Finalize();
        return 1;
    }
    int size = N;                         /* rank 0 may have learned the size from the user, a file or a picture */
    MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    set_size(size);
    MPI_Bcast(puzzle, CELLS, MPI_UINT8_T, 0, MPI_COMM_WORLD);

    Board *root = must_alloc(sizeof *root), *scratch = must_alloc(sizeof *scratch);
    if (board_init(puzzle, root)) {
        if (rank == 0)
            printf("The clues break the Sudoku rules: no solution.\n");
        MPI_Finalize();
        return 1;
    }
    if (rank == 0)
        print_header(!strcmp(o.sched, "dynamic") && p > 1 ? "MPI (rank 0 hands out tasks, the others solve)"
                                                          : "MPI (distributed memory)", p, &o);
    prog_mpi_open(rank);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    long n, done = 0;
    Tally base, t = {0};
    Task *tasks = build_tasks(root, o.tasks, &n, &base);
    double setup = MPI_Wtime() - start, busy = 0.0;
    const int dynamic = !strcmp(o.sched, "dynamic") && p > 1;
    if (rank == 0 && P.on)
        prog_begin(n, p, &base, 0);
    prog_slot(rank == 0 ? 0 : -1, &t.nodes, &t.solutions);

    if (dynamic && rank == 0) {
        manager(n, o.chunk, p - 1);
    } else if (dynamic) {
        for (;;) {
            int dummy = 0;
            long job[2];
            MPI_Send(&dummy, 1, MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD);
            MPI_Recv(job, 2, MPI_LONG, 0, TAG_WORK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (job[1] == 0)
                break;
            double begin = MPI_Wtime();
            for (long i = job[0]; i < job[0] + job[1]; i++, done++)
                run_task(root, &tasks[i], scratch, &t);
            busy += MPI_Wtime() - begin;
            prog_mpi_step(rank, done, &t, 0);
        }
    } else {
        long first, stride = 1, count;
        if (!strcmp(o.sched, "cyclic")) {
            first = rank;
            stride = p;
            count = n / p + (rank < n % p);
        } else {
            first = rank * (n / p) + (rank < n % p ? rank : n % p);
            count = n / p + (rank < n % p);
        }
        double begin = MPI_Wtime();
        for (; done < count; done++) {
            run_task(root, &tasks[first + done * stride], scratch, &t);
            prog_mpi_step(rank, done + 1, &t, 0);
        }
        busy = MPI_Wtime() - begin;
    }
    prog_mpi_step(rank, done, &t, 1);      /* last report */
    if (rank == 0) {
        prog_mpi_finish(p);
        prog_end();
    }

    uint64_t mine[3] = {t.solutions, t.checksum, t.nodes}, sum[3];
    MPI_Reduce(mine, sum, 3, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    double seconds = MPI_Wtime() - start;

    double mem = peak_mb(), mem_sum, mem_max;
    long *all_done = rank == 0 ? must_alloc(sizeof(long) * (size_t)p) : NULL;
    uint64_t *all_nodes = rank == 0 ? must_alloc(sizeof(uint64_t) * (size_t)p) : NULL;
    double *all_busy = rank == 0 ? must_alloc(sizeof(double) * (size_t)p) : NULL;
    MPI_Gather(&done, 1, MPI_LONG, all_done, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Gather(&t.nodes, 1, MPI_UINT64_T, all_nodes, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Gather(&busy, 1, MPI_DOUBLE, all_busy, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Reduce(&mem, &mem_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&mem, &mem_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* Each rank sends the best solution it found; rank 0 keeps the smallest hash. */
    int have_mine = t.have, *have_all = rank == 0 ? must_alloc(sizeof(int) * (size_t)p) : NULL;
    uint64_t best_mine = t.best, *best_all = rank == 0 ? must_alloc(sizeof(uint64_t) * (size_t)p) : NULL;
    uint8_t *grid_all = rank == 0 ? must_alloc((size_t)p * CELLS) : NULL;
    MPI_Gather(&have_mine, 1, MPI_INT, have_all, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(&best_mine, 1, MPI_UINT64_T, best_all, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Gather(t.grid, CELLS, MPI_UINT8_T, grid_all, CELLS, MPI_UINT8_T, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        Tally total = base;
        total.solutions = sum[0] + base.solutions;
        total.checksum = sum[1] + base.checksum;
        total.nodes = sum[2] + base.nodes;
        for (int i = 0; i < p; i++)
            merge_solution(&total, grid_all + (size_t)i * CELLS, best_all[i], have_all[i]);
        free(have_all);
        free(best_all);
        free(grid_all);
        int verified = -1;
        double ref_seconds = -1;
        if (o.check) {
            printf("\nRe-checking with a one-core search...\n");
            fflush(stdout);
            verified = ui_verify(&total, &ref_seconds);
            status = verified ? 0 : 1;
        }
        Report r = {.model = "MPI (distributed memory)", .kind = "Rank", .workers = dynamic ? p - 1 : p,
                    .count = p, .first = dynamic ? 1 : 0, .tasks = all_done, .nodes = all_nodes,
                    .busy = all_busy, .t = &total, .seconds = seconds, .setup = setup, .ntasks = n,
                    .task_mb = task_mb(tasks, n), .mem_each = mem_max, .mem_total = mem_sum,
                    .verified = verified, .ref_seconds = ref_seconds};
        ui_report(&r);
        print_solution(&total, &o);
        free(all_done);
        free(all_nodes);
        free(all_busy);
    }
    free_tasks(tasks, n);
    free(root);
    free(scratch);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
