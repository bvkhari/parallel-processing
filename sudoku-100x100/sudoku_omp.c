/*
 * File: sudoku_omp.c
 * Name: Group project, Parallel Processing (TMS4013)
 * Due Date: 30 Dec 2026, 17:00
 * How to compile & execute:
 *     gcc -O3 -std=gnu11 -fopenmp -o sudoku_omp sudoku_omp.c -lm            (Raspberry Pi)
 *     gcc-16 -O3 -std=gnu11 -fopenmp -o sudoku_omp sudoku_omp.c -lm         (Mac)
 *     ./sudoku_omp                       (the program asks for input)
 *     ./sudoku_omp -y -i samples/sudoku_100.png -t 8 -C            (8 threads, check the answer)
 * Input: an N x N puzzle, N = 4, 9, 16 ... 100, given as a picture (.png .jpg .bmp); the size is found from the grid. Pictures only.
 * Output: solutions, checksum, nodes, execution time, task distribution per thread and the first solution (also saved in solution.txt)
 * Description: Shared-memory version. The search tree is split into many tasks and
 *              the threads share the task list (block, cyclic or dynamic schedule).
 */
#include <omp.h>
#include "sudoku100.h"
#include "progress.h"

int main(int argc, char **argv)
{
    Options o;
    init_tables();
    if (parse_options(argc, argv, &o))
        return 2;
    if (get_puzzle(&o, 1))
        return 1;
    int threads = o.threads ? o.threads : omp_get_max_threads();
    omp_set_dynamic(0);
    print_header("OpenMP (shared memory)", threads, &o);

    Board *root = must_alloc(sizeof *root);
    if (board_init(puzzle, root)) {
        printf("The clues break the Sudoku rules: no solution.\n");
        return 1;
    }
    double start = now_s();
    long n;
    Tally base;
    Task *tasks = build_tasks(root, o.tasks, &n, &base);
    double setup = now_s() - start;

    if (!strcmp(o.sched, "block"))
        omp_set_schedule(omp_sched_static, 0);
    else if (!strcmp(o.sched, "cyclic"))
        omp_set_schedule(omp_sched_static, 1);
    else
        omp_set_schedule(omp_sched_dynamic, o.chunk);

    long *done = must_alloc(sizeof(long) * (size_t)threads);
    uint64_t *nodes = must_alloc(sizeof(uint64_t) * (size_t)threads);
    double *busy = must_alloc(sizeof(double) * (size_t)threads);
    memset(done, 0, sizeof(long) * (size_t)threads);
    memset(nodes, 0, sizeof(uint64_t) * (size_t)threads);
    memset(busy, 0, sizeof(double) * (size_t)threads);
    uint64_t solutions = 0, checksum = 0, total_nodes = 0;
    Tally shown = base;                 /* the solution to print */
    int used = 1;
    if (prog_open())
        prog_begin(n, threads, &base, 1);

#pragma omp parallel num_threads(threads) reduction(+ : solutions, checksum, total_nodes)
    {
        const int id = omp_get_thread_num();
        Board *scratch = must_alloc(sizeof *scratch);
        Tally t = {0};
        long mine = 0;
        prog_slot(id, &t.nodes, &t.solutions);
#pragma omp single
        used = omp_get_num_threads();
        double begin = now_s();
#pragma omp for schedule(runtime) nowait
        for (long i = 0; i < n; i++) {
            run_task(root, &tasks[i], scratch, &t);
            mine++;
            prog_task_done();
        }
        busy[id] = now_s() - begin;
#pragma omp barrier
#pragma omp single
        prog_end();                 /* t is still alive here: every thread waits at the end of single */
        done[id] = mine;
        nodes[id] = t.nodes;
        solutions += t.solutions;
        checksum += t.checksum;
        total_nodes += t.nodes;
#pragma omp critical
        merge_solution(&shown, t.grid, t.best, t.have);
        free(scratch);
    }
    Tally total = shown;
    total.solutions = solutions + base.solutions;
    total.checksum = checksum + base.checksum;
    total.nodes = total_nodes + base.nodes;
    double seconds = now_s() - start;

    int status = 0, verified = -1;
    double ref_seconds = -1;
    if (o.check) {
        printf("\nRe-checking with a one-core search...\n");
        fflush(stdout);
        verified = ui_verify(&total, &ref_seconds);
        status = verified ? 0 : 1;
    }
    double mem = peak_mb();
    Report r = {.model = "OpenMP (shared memory)", .kind = "Thread", .workers = used, .count = used, .first = 0,
                .tasks = done, .nodes = nodes, .busy = busy, .t = &total, .seconds = seconds, .setup = setup,
                .ntasks = n, .task_mb = task_mb(tasks, n), .mem_each = mem, .mem_total = mem,
                .verified = verified, .ref_seconds = ref_seconds};
    ui_report(&r);
    print_solution(&total, &o);
    if (used != threads)
        printf("\n  Note: you asked for %d threads but OpenMP gave %d.\n", threads, used);
    free_tasks(tasks, n);
    free(root);
    free(done);
    free(nodes);
    free(busy);
    return status;
}
