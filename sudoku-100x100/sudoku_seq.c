/*
 * File: sudoku_seq.c
 * Name: Group project, Parallel Processing (TMS4013)
 * Due Date: 30 Dec 2026, 17:00
 * How to compile & execute:
 *     cc -O3 -std=gnu11 -o sudoku_seq sudoku_seq.c -lm
 *     ./sudoku_seq                 (the program asks for input)
 *     ./sudoku_seq -y -i samples/sudoku_100.png   (no questions; without -n the size is guessed from the picture)
 *     ./sudoku_seq -y -n 16 -i samples/sudoku_16.png    (a 16x16 Sudoku: -n gives the size)
 * Input: an N x N puzzle, N = 4, 9, 16 ... 100, given as a picture (.png .jpg .bmp); the size is found from the grid. Pictures only.
 * Output: number of solutions, checksum, nodes searched, execution time, and one
 *         solved grid (block 1 on screen; the whole grid in solution.txt, or -p to print it) and the first solution (also saved in solution.txt)
 * Description: This program counts every solution of an N x N Sudoku (N = 4 to 100) on one core.
 *              It is the base time (ts) for speedup.
 */
#include "sudoku100.h"
#include "progress.h"

/* Reads a sample picture (samples/sudoku_N.png) and compares it with the answer key (samples/sudoku_N.txt). */
static int read_sample(int n, uint8_t *grid)
{
    char path[64];
    snprintf(path, sizeof path, "samples/sudoku_%d.png", n);
    if (segment_image(path, grid, n))
        return -1;
    snprintf(path, sizeof path, "samples/sudoku_%d.txt", n);
    FILE *f = fopen(path, "r");
    int ok = f != NULL;
    for (int c = 0; ok && c < CELLS; c++) {
        int v;
        ok = fscanf(f, "%d", &v) == 1 && v == grid[c];
    }
    if (f)
        fclose(f);
    return ok;
}

static int self_test(void)
{
    int fail = 0, ok = 1;
    Tally t;
    static uint8_t again[MAXCELLS];
    /* Every sample picture must be read exactly as its answer key, and the clues must be solvable. */
    for (int n = 4; n <= 100; n = (int)((__builtin_sqrt(n) + 1) * (__builtin_sqrt(n) + 1) + 0.5)) {
        set_size(n);
        int good = read_sample(n, puzzle);
        int solved = good == 1 && (n > 36 || (solve_one(puzzle, &t) && t.solutions >= 1 && solution_ok(t.grid))); /* the big ones: reading only (counting all solutions takes long) */
        printf("sample %3dx%-3d picture read as the answer key (solved up to 36x36): %s\n", n, n, solved ? "PASS" : "FAIL");
        fail += !solved;
    }
    set_size(100);
    if (read_sample(100, puzzle) != 1) {
        printf("cannot read samples/sudoku_100.png (run the self-test in the folder that holds samples/)\n");
        return 1;
    }

    /* A picture drawn by this program is read back the same (the segmented picture, option -o). */
    ok = !draw_puzzle("selftest.bmp", puzzle, 0) && !segment_image("selftest.bmp", again, 100) && !memcmp(again, puzzle, CELLS);
    printf("picture drawn by the program is read back: %s\n", ok ? "PASS" : "FAIL");
    fail += !ok;
    remove("selftest.bmp");

    /* A repeated number in a row must be rejected. */
    int c0 = 0;
    while (!puzzle[c0])
        c0++;
    puzzle[c0 % N == 0 ? c0 + 1 : c0 - 1] = puzzle[c0];
    ok = !solve_one(puzzle, &t);
    printf("repeated number is rejected: %s\n", ok ? "PASS" : "FAIL");
    fail += !ok;

    /* Splitting into tasks must not change the answer. */
    read_sample(100, puzzle);
    Board *root = must_alloc(sizeof *root), *scratch = must_alloc(sizeof *scratch);
    Tally direct, base;
    solve_one(puzzle, &direct);
    board_init(puzzle, root);
    ok = 1;
    for (long want = 1; want <= 4096; want *= 8) {
        long n;
        Task *tasks = build_tasks(root, want, &n, &base);
        Tally sum = base;
        for (long i = 0; i < n; i++)
            run_task(root, &tasks[i], scratch, &sum);
        ok &= sum.solutions == direct.solutions && sum.checksum == direct.checksum;
        free_tasks(tasks, n);
    }
    printf("task splitting keeps solutions and checksum: %s\n", ok ? "PASS" : "FAIL");
    fail += !ok;
    free(root);
    free(scratch);
    return fail != 0;
}

int main(int argc, char **argv)
{
    Options o;
    init_tables();
    if (parse_options(argc, argv, &o))
        return 2;
    if (o.selftest)
        return self_test();
    if (get_puzzle(&o, 0))
        return 1;

    print_header("Sequential (one core)", 0, &o);
    double start = now_s();
    Tally t;
    if (prog_open()) {
        /* Same search, run task by task so the bar can show how far it is. */
        Board *root = must_alloc(sizeof *root), *scratch = must_alloc(sizeof *scratch);
        if (board_init(puzzle, root)) {
            printf("The clues break the Sudoku rules: no solution.\n");
            return 1;
        }
        long n;
        Tally base;
        Task *tasks = build_tasks(root, o.tasks, &n, &base);
        t = (Tally){0};
        prog_begin(n, 1, &base, 1);
        prog_slot(0, &t.nodes, &t.solutions);
        for (long i = 0; i < n; i++) {
            run_task(root, &tasks[i], scratch, &t);
            prog_task_done();
        }
        prog_end();
        t.solutions += base.solutions;
        t.checksum += base.checksum;
        t.nodes += base.nodes;
        merge_solution(&t, base.grid, base.best, base.have);
        free_tasks(tasks, n);
        free(root);
        free(scratch);
    } else if (!solve_one(puzzle, &t)) {
        printf("The clues break the Sudoku rules: no solution.\n");
        return 1;
    }
    double seconds = now_s() - start;
    double mem = peak_mb();
    Report r = {.model = "Sequential", .kind = "Thread", .t = &t, .seconds = seconds, .mem_each = mem,
                .mem_total = mem, .verified = -1, .ref_seconds = -1, .is_sequential = 1};
    ui_report(&r);
    print_solution(&t, &o);
    return 0;
}
