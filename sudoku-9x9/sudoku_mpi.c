/*
 * sudoku_mpi.c - distributed-memory Sudoku solver using MPI.
 *
 * Solves 9x9 puzzles by backtracking and counts EVERY solution of each puzzle, so the
 * total work is the same for any process count.
 *
 * STRATEGY
 *   Each puzzle's search tree is expanded breadth-first into at least -T partial
 *   boards, and each board is one independent task. The task list depends only on the
 *   options, so every process builds the same list and only task numbers are sent.
 *     block:   one continuous range per process, decided in advance
 *     cyclic:  tasks dealt out in turn, decided in advance
 *     dynamic: rank 0 only manages and hands the next task to whichever worker is
 *              free, so p processes have p - 1 workers
 *
 * SETUP (on all three Pis)
 *   sudo apt install -y build-essential openmpi-bin libopenmpi-dev
 *
 * BUILD (on node1, in your home folder), then copy to the same folder on the other Pis
 *   mpicc -O3 -std=gnu11 -o sudoku_mpi sudoku_mpi.c -lm
 *   scp sudoku_mpi node2:~/
 *   scp sudoku_mpi node3:~/
 *
 * RUN (node names assume node1, node2, node3 with 4 cores each)
 *   mpirun -np 1 ./sudoku_mpi -S
 *   mpirun --host node1:4,node2:4,node3:4 --map-by node --bind-to none -np 12 \
 *       ./sudoku_mpi photo.jpg       read a puzzle from a picture and solve it
 *       The picture only needs to be on node1. Run mpirun from node1.
 *   mpirun --host node1:4,node2:4,node3:4 --map-by node --bind-to none -np 12 \
 *       ./sudoku_mpi -m 20 -k 20 -d dynamic -C
 *
 * PICTURE INPUT
 *   Give a JPG, PNG or BMP picture of a printed puzzle. The digits it read are shown so you
 *   can correct them, then the puzzle is solved and the answer is shown. Keep
 *   sudoku_image.h in the same folder when compiling.
 *
 * OUTPUT
 *   Everything is shown in the terminal as panels. On a terminal you also get colour
 *   and a live progress bar. SUDOKU_TUI=1 forces those on and SUDOKU_TUI=0 turns them
 *   off; NO_COLOR turns off colour only.
 *
 * OPTIONS
 *   -f file    read puzzles from a file, one 81-character puzzle per line (. or 0 = blank)
 *   -m N       generate N puzzles (default 20)
 *   -k N       clues kept in each generated puzzle (default 26; fewer is much harder)
 *   -s N       random seed (default 42)
 *   -T N       split each puzzle into at least N tasks (default 64)
 *   -d NAME    schedule: block, cyclic or dynamic (default dynamic)
 *   -g N       tasks handed out at a time by the dynamic schedule (default 1)
 *   -V         check every solution found against the Sudoku rules
 *   -C         verify: also solve sequentially and compare the three result values
 *   -S         run the built-in tests and exit
 *   -y         use the digits read from a picture without asking
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include "sudoku_image.h"
#include <mpi.h>

#define CELLS 81
#define ALL_DIGITS 0x1FF
#define BOX(r, c) (((r) / 3) * 3 + (c) / 3)

typedef struct {
    uint16_t row[9], col[9], box[9]; /* digits already used, as bit masks */
    uint8_t empties[CELLS];          /* indices of the blank cells */
    uint8_t cell[CELLS];             /* 0 for blank, otherwise 1-9 */
    int nempty;
    uint64_t hash;                   /* running fingerprint of the filled board */
} Board;

/* The result of a search. All three values must be the same for any task count. */
typedef struct {
    uint64_t solutions;
    uint64_t checksum; /* sum of solution fingerprints, so order does not matter */
    uint64_t nodes;    /* search-tree nodes visited: the measure of work */
} Tally;

typedef struct {
    const char *file;
    int puzzles, clues;
    unsigned long seed;
    int tasks_per_puzzle;
    const char *sched;
    int chunk;
    int validate, print, check, selftest, accept;
    const char *image; /* picture to read the puzzle from */
    const char *grid;  /* the 81 cells read from that picture */
} Options;

typedef struct {
    const char *program, *sched;
    int chunk, procs, threads;
    long tasks;
    double total_s, setup_s, comm_s;
    double work_imb, time_imb;
    double rss_max_mb, rss_sum_mb, task_mb;
    Tally tally;
} Result;

/* ------------------------------------ Terminal display ------------------------------------ */

#define TUI_W 72 /* text width inside a panel */
#define BOLD "\033[1m"
#define DIM "\033[2m"
#define RED "\033[31m"
#define GREEN "\033[32m"
#define YELLOW "\033[33m"
#define CYAN "\033[36m"
#define RESET "\033[0m"

static int tui_color = 0, tui_live = 0;
static const char *g_tl = "+", *g_tr = "+", *g_bl = "+", *g_br = "+", *g_h = "-", *g_v = "|";
static const char *g_full = "#", *g_empty = ".", *g_ok = "OK", *g_bad = "X";
static const char *tui_label = "Working";

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Colour and the live bar need a terminal. SUDOKU_TUI=1 forces them on, =0 off. */
static void tui_init(void)
{
    const char *force = getenv("SUDOKU_TUI");
    int on = force ? strcmp(force, "0") != 0 : isatty(STDOUT_FILENO);
    const char *loc = getenv("LC_ALL");
    if (!loc || !*loc)
        loc = getenv("LC_CTYPE");
    if (!loc || !*loc)
        loc = getenv("LANG");
    tui_live = on;
    tui_color = on && !getenv("NO_COLOR");
    if (loc && (strstr(loc, "UTF") || strstr(loc, "utf"))) {
        g_tl = "╭"; g_tr = "╮"; g_bl = "╰"; g_br = "╯"; g_h = "─"; g_v = "│";
        g_full = "█"; g_empty = "░"; g_ok = "✓"; g_bad = "✗";
    }
}

static const char *C(const char *code)
{
    return tui_color ? code : "";
}

/* Visible width: colour codes take no space, and a UTF-8 character counts once. */
static int tui_width(const char *s)
{
    int w = 0;
    for (; *s; s++) {
        if (*s == '\033') {
            while (*s && *s != 'm')
                s++;
            if (!*s)
                break;
        } else if (((unsigned char)*s & 0xC0) != 0x80) {
            w++;
        }
    }
    return w;
}

static void tui_repeat(const char *s, int n)
{
    for (int i = 0; i < n; i++)
        fputs(s, stdout);
}

static void tui_open(const char *title)
{
    printf("%s%s%s %s%s%s%s ", C(CYAN), g_tl, g_h, C(RESET), C(BOLD), title, C(RESET));
    fputs(C(CYAN), stdout);
    tui_repeat(g_h, TUI_W - tui_width(title) - 1);
    printf("%s%s\n", g_tr, C(RESET));
}

static void tui_close(void)
{
    printf("%s%s", C(CYAN), g_bl);
    tui_repeat(g_h, TUI_W + 2);
    printf("%s%s\n\n", g_br, C(RESET));
    fflush(stdout);
}

__attribute__((format(printf, 1, 2))) static void tui_row(const char *fmt, ...)
{
    char text[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof text, fmt, args);
    va_end(args);
    int pad = TUI_W - tui_width(text);
    printf("%s%s%s %s", C(CYAN), g_v, C(RESET), text);
    tui_repeat(" ", pad > 0 ? pad : 0);
    printf(" %s%s%s\n", C(CYAN), g_v, C(RESET));
}

/* Fills out with a bar of the given width. out needs room for 4 bytes per column. */
static char *tui_bar(char *out, double fraction, int width)
{
    int filled = (int)(fraction * width + 0.5);
    filled = filled < 0 ? 0 : (filled > width ? width : filled);
    out[0] = '\0';
    for (int i = 0; i < width; i++)
        strcat(out, i < filled ? g_full : g_empty);
    return out;
}

/* Groups digits, for example 6,658,038. Keeps a few results so a row can use several. */
static const char *tui_num(uint64_t value)
{
    static char ring[8][32];
    static int next = 0;
    char plain[32], *out = ring[next];
    int len = snprintf(plain, sizeof plain, "%llu", (unsigned long long)value), o = 0;
    next = (next + 1) % 8;
    for (int i = 0; i < len; i++) {
        if (i && (len - i) % 3 == 0)
            out[o++] = ',';
        out[o++] = plain[i];
    }
    out[o] = '\0';
    return out;
}

/* A live bar on one line, redrawn at most ten times a second so it costs almost nothing. */
static void tui_progress(long done, long total)
{
    static double begin = 0.0, last = 0.0;
    if (!tui_live || total <= 0)
        return;
    double t = now_s();
    if (begin == 0.0)
        begin = t;
    if (t - last < 0.1 && done < total)
        return;
    last = t;
    char bar[256];
    double fraction = (double)done / (double)total;
    printf("\r  %s%-14s%s %s%s%s %3.0f%%  %ld/%ld  %.1f s ", C(BOLD), tui_label, C(RESET), C(GREEN),
           tui_bar(bar, fraction, 26), C(RESET), 100.0 * fraction, done, total, t - begin);
    fflush(stdout);
}

static void tui_status(const char *text)
{
    if (tui_live) {
        printf("\r\033[K  %s%s%s", C(DIM), text, C(RESET));
        fflush(stdout);
    }
}

static void tui_status_end(void)
{
    if (tui_live) {
        printf("\r\033[K");
        fflush(stdout);
    }
}

static void tui_header(const char *title, const Options *opt, int procs, int threads, int parallel)
{
    tui_open(title);
    if (opt->image)
        tui_row("%-14s from picture %s", "Puzzles", opt->image);
    else if (opt->file)
        tui_row("%-14s from file %s", "Puzzles", opt->file);
    else
        tui_row("%-14s %d generated, %d clues each, seed %lu", "Puzzles", opt->puzzles, opt->clues, opt->seed);
    if (parallel) {
        tui_row("%-14s %d", procs > 1 || threads == 1 ? "Processes" : "Process", procs);
        tui_row("%-14s %d", "Threads", threads);
        tui_row("%-14s %s, chunk %d", "Schedule", opt->sched, opt->chunk);
        tui_row("%-14s at least %d per puzzle", "Tasks", opt->tasks_per_puzzle);
    } else {
        tui_row("%-14s 1 core, each puzzle searched in one piece", "Mode");
    }
    tui_close();
}

static const char *balance_color(double imbalance)
{
    return C(imbalance <= 1.1 ? GREEN : (imbalance <= 1.5 ? YELLOW : RED));
}

static void report(const Result *r)
{
    int parallel = r->procs * r->threads > 1 || strcmp(r->program, "seq") != 0;
    tui_open("Results");
    tui_row("%sAnswer%s", C(BOLD), C(RESET));
    tui_row("  %-20s %s", "Solutions", tui_num(r->tally.solutions));
    tui_row("  %-20s %016llx", "Checksum", (unsigned long long)r->tally.checksum);
    tui_row("  %-20s %s", "Nodes searched", tui_num(r->tally.nodes));
    tui_row("%s", "");
    tui_row("%sTime%s", C(BOLD), C(RESET));
    tui_row("  %-20s %.4f s", "Total", r->total_s);
    if (parallel) {
        tui_row("  %-20s %.4f s", "Task setup", r->setup_s);
        tui_row("  %-20s %.4f s (%.1f%% of total)", "Communication", r->comm_s,
                r->total_s > 0.0 ? 100.0 * r->comm_s / r->total_s : 0.0);
        tui_row("%s", "");
        tui_row("%sLoad balance%s %s(1.000 is perfect)%s", C(BOLD), C(RESET), C(DIM), C(RESET));
        tui_row("  %-20s %ld", "Tasks created", r->tasks);
        tui_row("  %-20s %s%.3f%s", "Work imbalance", balance_color(r->work_imb), r->work_imb, C(RESET));
        tui_row("  %-20s %s%.3f%s", "Time imbalance", balance_color(r->time_imb), r->time_imb, C(RESET));
    }
    tui_row("%s", "");
    tui_row("%sMemory%s", C(BOLD), C(RESET));
    if (parallel)
        tui_row("  %-20s %.2f MB", "Task list", r->task_mb);
    tui_row("  %-20s %.1f MB", "Peak per process", r->rss_max_mb);
    tui_row("  %-20s %.1f MB", "Peak all processes", r->rss_sum_mb);
    tui_close();
}

/* One row per worker. names is NULL when every worker is on the same machine;
 * first is 1 when rank 0 is a manager that does no searching. */
static void tui_workers(const char *kind, int count, int first, const char *names, size_t name_size,
                        const uint64_t *nodes, const double *busy)
{
    uint64_t most = 1, all = 0;
    char bar[256];
    for (int i = first; i < count; i++) {
        all += nodes[i];
        if (nodes[i] > most)
            most = nodes[i];
    }
    tui_open("Workers");
    if (names)
        tui_row("%s%-7s %-12s %14s %9s  %-20s %5s%s", C(DIM), kind, "Host", "Nodes", "Time (s)", "Work", "Share", C(RESET));
    else
        tui_row("%s%-7s %14s %9s  %-30s %5s%s", C(DIM), kind, "Nodes", "Time (s)", "Work", "Share", C(RESET));
    for (int i = 0; i < count; i++) {
        double share = all ? 100.0 * (double)nodes[i] / (double)all : 0.0;
        double relative = (double)nodes[i] / (double)most;
        if (i < first)
            tui_row("%-7d %-12.12s %s%-14s%s", i, names ? names + (size_t)i * name_size : "", C(DIM), "manager", C(RESET));
        else if (names)
            tui_row("%-7d %-12.12s %14s %9.3f  %s%s%s %4.1f%%", i, names + (size_t)i * name_size, tui_num(nodes[i]),
                    busy[i], C(GREEN), tui_bar(bar, relative, 20), C(RESET), share);
        else
            tui_row("%-7d %14s %9.3f  %s%s%s %4.1f%%", i, tui_num(nodes[i]), busy[i], C(GREEN),
                    tui_bar(bar, relative, 30), C(RESET), share);
    }
    tui_close();
}

/* ------------------------------ Puzzles and boards ------------------------------ */

static int validate_solutions = 0;
static char *first_solution = NULL; /* when set, search saves its first solution here */
static int first_saved = 0;

static uint64_t splitmix(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t cell_hash(int cell, int digit)
{
    uint64_t state = (uint64_t)cell * 100 + (uint64_t)digit;
    return splitmix(&state);
}

/* Precomputed so search can update the fingerprint in one step per placement. */
static uint64_t zobrist[CELLS][9];
static uint8_t row_of[CELLS], col_of[CELLS], box_of[CELLS];

static void init_tables(void)
{
    for (int c = 0; c < CELLS; c++) {
        row_of[c] = (uint8_t)(c / 9);
        col_of[c] = (uint8_t)(c % 9);
        box_of[c] = (uint8_t)BOX(c / 9, c % 9);
        for (int d = 0; d < 9; d++)
            zobrist[c][d] = cell_hash(c, d + 1);
    }
}

/* Returns 0, or -1 for conflicting clues. */
static int board_from_string(const char *text, Board *b)
{
    memset(b, 0, sizeof *b);
    for (int c = 0; c < CELLS; c++) {
        char ch = text[c];
        if (ch == '.' || ch == '0') {
            b->empties[b->nempty++] = (uint8_t)c;
        } else if (ch >= '1' && ch <= '9') {
            int d = ch - '1';
            uint16_t bit = (uint16_t)(1u << d);
            if ((b->row[row_of[c]] | b->col[col_of[c]] | b->box[box_of[c]]) & bit)
                return -1;
            b->row[row_of[c]] |= bit;
            b->col[col_of[c]] |= bit;
            b->box[box_of[c]] |= bit;
            b->cell[c] = (uint8_t)(d + 1);
            b->hash += zobrist[c][d];
        } else {
            return -1;
        }
    }
    return 0;
}

static void shuffle(int *values, int count, uint64_t *state)
{
    for (int i = count - 1; i > 0; i--) {
        int j = (int)(splitmix(state) % (uint64_t)(i + 1));
        int tmp = values[i];
        values[i] = values[j];
        values[j] = tmp;
    }
}

/* Builds a valid full grid from a standard pattern, reorders it in ways that keep
 * it valid, and then keeps only the requested number of clues. */
static void make_puzzle(unsigned long seed, int clues, char *out)
{
    uint64_t state = (uint64_t)seed * 0x100000001B3ULL + 12345;
    int digits[9], rows[9], cols[9], bands[3], stacks[3], order[CELLS];

    for (int i = 0; i < 9; i++)
        digits[i] = i + 1;
    shuffle(digits, 9, &state);
    for (int i = 0; i < 3; i++)
        bands[i] = stacks[i] = i;
    shuffle(bands, 3, &state);
    shuffle(stacks, 3, &state);
    for (int i = 0; i < 3; i++) {
        int in_band[3] = {0, 1, 2}, in_stack[3] = {0, 1, 2};
        shuffle(in_band, 3, &state);
        shuffle(in_stack, 3, &state);
        for (int j = 0; j < 3; j++) {
            rows[i * 3 + j] = bands[i] * 3 + in_band[j];
            cols[i * 3 + j] = stacks[i] * 3 + in_stack[j];
        }
    }
    for (int c = 0; c < CELLS; c++)
        order[c] = c;
    shuffle(order, CELLS, &state);
    memset(out, '.', CELLS);
    for (int i = 0; i < clues && i < CELLS; i++) {
        int c = order[i], r = rows[c / 9], k = cols[c % 9];
        out[c] = (char)('0' + digits[(r * 3 + r / 3 + k) % 9]);
    }
}

/* Returns count * 81 characters, from a file or generated from the seed. */
static char *load_puzzles(const Options *opt, int *count)
{
    char *all;
    if (opt->grid) {
        all = malloc(CELLS);
        if (!all)
            exit(1);
        memcpy(all, opt->grid, CELLS);
        *count = 1;
        return all;
    }
    if (!opt->file) {
        all = malloc((size_t)opt->puzzles * CELLS);
        if (!all)
            exit(1);
        for (int i = 0; i < opt->puzzles; i++)
            make_puzzle(opt->seed + (unsigned long)i, opt->clues, all + (size_t)i * CELLS);
        *count = opt->puzzles;
        return all;
    }

    FILE *f = fopen(opt->file, "r");
    if (!f) {
        perror(opt->file);
        exit(2);
    }
    char line[256];
    int used = 0, room = 16;
    all = malloc((size_t)room * CELLS);
    while (all && fgets(line, sizeof line, f)) {
        size_t len = strcspn(line, "\r\n");
        if (len == 0 || line[0] == '#')
            continue;
        if (len != CELLS) {
            fprintf(stderr, "%s: every puzzle must have 81 characters: %s\n", opt->file, line);
            exit(2);
        }
        if (used == room) {
            room *= 2;
            all = realloc(all, (size_t)room * CELLS);
            if (!all)
                exit(1);
        }
        memcpy(all + (size_t)used * CELLS, line, CELLS);
        used++;
    }
    fclose(f);
    *count = used;
    return all;
}

/* ------------------------------------ Search ------------------------------------ */

static void check_solution(const Board *b)
{
    for (int i = 0; i < 9; i++) {
        unsigned r = 0, k = 0, x = 0;
        for (int j = 0; j < 9; j++) {
            int cr = i * 9 + j, ck = j * 9 + i;
            int cx = (i / 3 * 3 + j / 3) * 9 + (i % 3) * 3 + j % 3;
            if (b->cell[cr] && b->cell[ck] && b->cell[cx]) {
                r |= 1u << (b->cell[cr] - 1);
                k |= 1u << (b->cell[ck] - 1);
                x |= 1u << (b->cell[cx] - 1);
            }
        }
        if (r != ALL_DIGITS || k != ALL_DIGITS || x != ALL_DIGITS) {
            fprintf(stderr, "Validation failed: a solution breaks the Sudoku rules\n");
            exit(3);
        }
    }
}

static void record_solution(const Board *b, Tally *t)
{
    t->solutions++;
    t->checksum += b->hash;
    if (validate_solutions)
        check_solution(b);
    if (first_solution && !first_saved) {
        for (int c = 0; c < CELLS; c++)
            first_solution[c] = (char)('0' + b->cell[c]);
        first_saved = 1;
    }
}

/* Finds the blank cell with the fewest possible digits, which keeps the tree small.
 * The scan order is fixed, so the same board always chooses the same cell. */
static inline int pick_cell(const Board *b, unsigned *mask)
{
    int best = 10, index = 0;
    *mask = 0;
    for (int i = 0; i < b->nempty; i++) {
        int c = b->empties[i];
        unsigned options = ~(unsigned)(b->row[row_of[c]] | b->col[col_of[c]] | b->box[box_of[c]]) & ALL_DIGITS;
        int n = __builtin_popcount(options);
        if (n < best) {
            best = n;
            index = i;
            *mask = options;
            if (n <= 1)
                break;
        }
    }
    return index;
}

static void search(Board *b, Tally *t)
{
    t->nodes++;
    if (b->nempty == 0) {
        record_solution(b, t);
        return;
    }
    unsigned mask;
    const int index = pick_cell(b, &mask);
    if (!mask)
        return;

    const int last = --b->nempty, c = b->empties[index];
    b->empties[index] = b->empties[last];
    b->empties[last] = (uint8_t)c;
    const int r = row_of[c], k = col_of[c], x = box_of[c];

    while (mask) {
        const unsigned bit = mask & -mask;
        const int d = __builtin_ctz(bit);
        mask ^= bit;
        b->row[r] |= (uint16_t)bit;
        b->col[k] |= (uint16_t)bit;
        b->box[x] |= (uint16_t)bit;
        b->cell[c] = (uint8_t)(d + 1);
        b->hash += zobrist[c][d];
        search(b, t);
        b->hash -= zobrist[c][d];
        b->row[r] &= (uint16_t)~bit;
        b->col[k] &= (uint16_t)~bit;
        b->box[x] &= (uint16_t)~bit;
    }
    b->cell[c] = 0;
    b->empties[last] = b->empties[index];
    b->empties[index] = (uint8_t)c;
    b->nempty = last + 1;
}

static void tally_add(Tally *total, const Tally *t)
{
    total->solutions += t->solutions;
    total->checksum += t->checksum;
    total->nodes += t->nodes;
}

/* ------------------------------- Splitting into tasks ------------------------------- */

/* One level of expansion. Visits the same nodes, in the same order, as search(). */
static long expand(const Board *in, long count, Board **out_ptr, Tally *base)
{
    long used = 0, room = count * 2 + 8;
    Board *out = malloc(sizeof(Board) * (size_t)room);
    if (!out)
        exit(1);
    for (long i = 0; i < count; i++) {
        const Board *b = &in[i];
        base->nodes++;
        if (b->nempty == 0) {
            record_solution(b, base);
            continue;
        }
        unsigned mask;
        const int index = pick_cell(b, &mask);
        while (mask) {
            const unsigned bit = mask & -mask;
            const int d = __builtin_ctz(bit);
            mask ^= bit;
            if (used == room) {
                room *= 2;
                out = realloc(out, sizeof(Board) * (size_t)room);
                if (!out)
                    exit(1);
            }
            Board *child = &out[used++];
            *child = *b;
            const int last = --child->nempty, c = child->empties[index];
            child->empties[index] = child->empties[last];
            child->empties[last] = (uint8_t)c;
            child->row[row_of[c]] |= (uint16_t)bit;
            child->col[col_of[c]] |= (uint16_t)bit;
            child->box[box_of[c]] |= (uint16_t)bit;
            child->cell[c] = (uint8_t)(d + 1);
            child->hash += zobrist[c][d];
        }
    }
    *out_ptr = out;
    return used;
}

/* Splits every puzzle into tasks by expanding its search tree breadth-first. The
 * result depends only on the options, never on the number of processes. Solutions
 * and nodes met during expansion go into *base. */
static Board *build_tasks(const Options *opt, long *count, Tally *base)
{
    int puzzles;
    char *text = load_puzzles(opt, &puzzles);
    long used = 0, room = (long)puzzles * opt->tasks_per_puzzle * 2 + 16;
    Board *tasks = malloc(sizeof(Board) * (size_t)room);
    if (!tasks)
        exit(1);
    memset(base, 0, sizeof *base);

    for (int p = 0; p < puzzles; p++) {
        Board *level = malloc(sizeof(Board));
        long size = 1;
        if (!level)
            exit(1);
        if (board_from_string(text + (size_t)p * CELLS, level) != 0)
            size = 0; /* conflicting clues: no solutions and nothing to search */
        while (size > 0 && size < opt->tasks_per_puzzle) {
            Board *next;
            long next_size = expand(level, size, &next, base);
            free(level);
            level = next;
            size = next_size;
        }
        if (used + size > room) {
            room = (used + size) * 2;
            tasks = realloc(tasks, sizeof(Board) * (size_t)room);
            if (!tasks)
                exit(1);
        }
        if (size > 0)
            memcpy(tasks + used, level, sizeof(Board) * (size_t)size);
        used += size;
        free(level);
    }
    free(text);
    *count = used;
    return tasks;
}

/* --------------------------------- Options and output --------------------------------- */

static void default_options(Options *opt)
{
    memset(opt, 0, sizeof *opt);
    opt->puzzles = 20;
    opt->clues = 26;
    opt->seed = 42;
    opt->tasks_per_puzzle = 64;
    opt->sched = "dynamic";
    opt->chunk = 1;
}

static void parse_options(int argc, char **argv, Options *opt)
{
    int c;
    default_options(opt);
    while ((c = getopt(argc, argv, "f:m:k:s:T:d:g:VPCSy")) != -1) {
        switch (c) {
        case 'f': opt->file = optarg; break;
        case 'm': opt->puzzles = atoi(optarg); break;
        case 'k': opt->clues = atoi(optarg); break;
        case 's': opt->seed = strtoul(optarg, NULL, 10); break;
        case 'T': opt->tasks_per_puzzle = atoi(optarg); break;
        case 'd': opt->sched = optarg; break;
        case 'g': opt->chunk = atoi(optarg); break;
        case 'V': opt->validate = 1; break;
        case 'P': opt->print = 1; break;
        case 'C': opt->check = 1; break;
        case 'S': opt->selftest = 1; break;
        case 'y': opt->accept = 1; break;
        default:
            fprintf(stderr, "Usage: %s [-f puzzles.txt | -m puzzles -k clues -s seed] [-T tasks_per_puzzle] "
                            "[-d block|cyclic|dynamic] [-g chunk] [-V] [-P] [-C] [-S] [-y] [picture]\n",
                    argv[0]);
            exit(2);
        }
    }
    if (optind < argc)
        opt->image = argv[optind++];
    if (optind < argc || (opt->image && opt->file)) {
        fprintf(stderr, "Give one puzzle source only: one picture, or -f with a text file.\n");
        exit(2);
    }
    if (opt->puzzles < 1 || opt->clues < 0 || opt->clues > CELLS || opt->tasks_per_puzzle < 1 || opt->chunk < 1) {
        fprintf(stderr, "Invalid option value.\n");
        exit(2);
    }
    if (strcmp(opt->sched, "block") && strcmp(opt->sched, "cyclic") && strcmp(opt->sched, "dynamic")) {
        fprintf(stderr, "Unknown schedule: %s\n", opt->sched);
        exit(2);
    }
    validate_solutions = opt->validate;
}

static double rss_mb(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return (double)u.ru_maxrss / 1e6; /* reported in bytes on macOS */
#else
    return (double)u.ru_maxrss * 1024.0 / 1e6; /* reported in KiB on Linux */
#endif
}

/* ------------------------------------ Reading a picture ------------------------------------ */

static char image_grid[CELLS];

/* Marks the cells whose digit repeats in a row, column or box. Returns how many. */
static int find_clashes(const int digits[81], int clash[81])
{
    int total = 0;
    memset(clash, 0, sizeof(int) * 81);
    for (int a = 0; a < 81; a++)
        for (int b = a + 1; b < 81; b++) {
            int same_row = a / 9 == b / 9, same_col = a % 9 == b % 9;
            int same_box = BOX(a / 9, a % 9) == BOX(b / 9, b % 9);
            if (digits[a] && digits[a] == digits[b] && (same_row || same_col || same_box))
                clash[a] = clash[b] = 1;
        }
    for (int i = 0; i < 81; i++)
        total += clash[i];
    return total;
}

static void show_scanned(const char *path, const ScannedGrid *g, const int clash[81])
{
    int digits = 0, unsure = 0, clashes = 0;
    tui_open("Puzzle read from picture");
    tui_row("%-14s %s", "Picture", path);
    tui_row("%s", "");
    tui_row("%s        1   2   3   4   5   6   7   8   9%s", C(DIM), C(RESET));
    for (int r = 0; r < 9; r++) {
        char line[512];
        int used = snprintf(line, sizeof line, "%s    %d%s |", C(DIM), r + 1, C(RESET));
        if (r % 3 == 0)
            tui_row("      +-----------+-----------+-----------+");
        for (int c = 0; c < 9; c++) {
            int i = r * 9 + c, d = g->digits[i];
            digits += d != 0;
            unsure += g->unsure[i];
            clashes += clash[i];
            if (clash[i])
                used += snprintf(line + used, sizeof line - (size_t)used, "%s!%d!%s", C(RED), d, C(RESET));
            else if (g->unsure[i])
                used += snprintf(line + used, sizeof line - (size_t)used, "%s[%d]%s", C(YELLOW), d, C(RESET));
            else if (d)
                used += snprintf(line + used, sizeof line - (size_t)used, " %d ", d);
            else
                used += snprintf(line + used, sizeof line - (size_t)used, " . ");
            used += snprintf(line + used, sizeof line - (size_t)used, "%s", c % 3 == 2 ? "|" : " ");
        }
        tui_row("%s", line);
    }
    tui_row("      +-----------+-----------+-----------+");
    tui_row("%s", "");
    tui_row("%d digits read, %s%d to check%s [5], %s%d repeated%s !5!", digits, C(unsure ? YELLOW : DIM), unsure, C(RESET),
            C(clashes ? RED : DIM), clashes, C(RESET));
    tui_close();
}

/* Reads opt->image, lets the person correct it, and points opt->grid at the result. One
 * wrong digit gives a wrong answer or none, so the digits are always shown first.
 * Returns 0, or 1 if the program should stop. */
static int prepare_image(Options *opt)
{
    ScannedGrid g;
    int clash[81];
    const char *problem = scan_puzzle_image(opt->image, &g);
    if (problem) {
        fprintf(stderr, "%s: %s\n", opt->image, problem);
        return 1;
    }
    for (;;) {
        int clashes = find_clashes(g.digits, clash);
        char line[128];
        int row, col, value;
        show_scanned(opt->image, &g, clash);
        if (opt->accept) {
            if (clashes) {
                fprintf(stderr, "Some digits repeat, so this puzzle has no solution. Run without -y to correct them.\n");
                return 1;
            }
            break;
        }
        printf("Press Enter if this matches the picture, type 'row column digit' to fix a cell\n"
               "(digit 0 clears it), or q to quit:\n"); /* the line break makes mpirun show it at once */
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { /* no keyboard attached */
            if (clashes) {
                fprintf(stderr, "Some digits repeat, so this puzzle has no solution.\n");
                return 1;
            }
            break;
        }
        printf("\n");
        if (line[0] == 'q' || line[0] == 'Q')
            return 1;
        if (line[0] == '\n' || line[0] == '\r' || line[0] == '\0') {
            if (!clashes)
                break;
            printf("%sSome digits repeat, so this puzzle has no solution. Fix them first.%s\n\n", C(RED), C(RESET));
            continue;
        }
        if (sscanf(line, "%d %d %d", &row, &col, &value) == 3 && row >= 1 && row <= 9 && col >= 1 && col <= 9 &&
            value >= 0 && value <= 9) {
            int i = (row - 1) * 9 + col - 1;
            g.digits[i] = value;
            g.unsure[i] = 0;
        } else {
            printf("Example: '3 5 7' puts a 7 in row 3, column 5.\n\n");
        }
    }
    int clues = 0;
    for (int i = 0; i < 81; i++) {
        image_grid[i] = g.digits[i] ? (char)('0' + g.digits[i]) : '.';
        clues += g.digits[i] != 0;
    }
    if (clues < 17)
        printf("%sOnly %d clues, so this has many solutions. Counting them all could take a very long time.\n"
               "Press Ctrl+C to stop.%s\n\n", C(YELLOW), clues, C(RESET));
    fflush(stdout);
    opt->grid = image_grid;
    return 0;
}

/* ------------------------------------ Verification ------------------------------------ */

static Tally solve_text(const char *text)
{
    Board b;
    Tally t = {0, 0, 0};
    if (board_from_string(text, &b) == 0)
        search(&b, &t);
    return t;
}

/* Solves every puzzle in one piece on one core, with no task splitting. */
static Tally solve_sequentially(const Options *opt)
{
    int puzzles;
    char *text = load_puzzles(opt, &puzzles);
    Tally total = {0, 0, 0};
    for (int p = 0; p < puzzles; p++) {
        Tally t = solve_text(text + (size_t)p * CELLS);
        tally_add(&total, &t);
    }
    free(text);
    return total;
}

static int same_tally(const Tally *a, const Tally *b)
{
    return a->solutions == b->solutions && a->checksum == b->checksum && a->nodes == b->nodes;
}

/* -C: compares a run's result with a reference computed the other way. */
static int print_check(const Tally *got, const Tally *reference, const char *reference_name)
{
    int ok = same_tally(got, reference);
    tui_open("Verification");
    tui_row("%s%-12s %20s %20s  %s%s", C(DIM), "", "This run", reference_name, "Match", C(RESET));
    tui_row("%-12s %20s %20s  %s", "Solutions", tui_num(got->solutions), tui_num(reference->solutions),
            got->solutions == reference->solutions ? g_ok : g_bad);
    tui_row("%-12s %20llx %20llx  %s", "Checksum", (unsigned long long)got->checksum,
            (unsigned long long)reference->checksum, got->checksum == reference->checksum ? g_ok : g_bad);
    tui_row("%-12s %20s %20s  %s", "Nodes", tui_num(got->nodes), tui_num(reference->nodes),
            got->nodes == reference->nodes ? g_ok : g_bad);
    tui_row("%s", "");
    tui_row("%sResult: %s%s", C(ok ? GREEN : RED), ok ? "PASS" : "FAIL", C(RESET));
    tui_close();
    return ok;
}

static int failures = 0;

static void test(const char *name, int ok)
{
    tui_row("%s%s%s  %s", C(ok ? GREEN : RED), ok ? g_ok : g_bad, C(RESET), name);
    failures += !ok;
}

/* A deliberately simple solver that shares no logic with search(): it fills cells
 * left to right and tests each digit by scanning the row, column and box. */
static int allowed(const char *g, int c, char v)
{
    int r = c / 9, k = c % 9;
    for (int i = 0; i < 9; i++) {
        if (g[r * 9 + i] == v || g[i * 9 + k] == v)
            return 0;
        if (g[(r / 3 * 3 + i / 3) * 9 + k / 3 * 3 + i % 3] == v)
            return 0;
    }
    return 1;
}

static void brute(char *g, int c, Tally *t)
{
    while (c < CELLS && g[c] != '.')
        c++;
    if (c == CELLS) {
        uint64_t h = 0;
        for (int i = 0; i < CELLS; i++)
            h += cell_hash(i, g[i] - '0');
        t->solutions++;
        t->checksum += h;
        return;
    }
    for (char v = '1'; v <= '9'; v++)
        if (allowed(g, c, v)) {
            g[c] = v;
            brute(g, c + 1, t);
            g[c] = '.';
        }
}

/* -S: checks the solver against answers it did not produce itself. */
static int self_test(void)
{
    tui_open("Built-in tests");
    /* A widely published puzzle with one published solution. */
    const char *puzzle = "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79";
    const char *answer = "534678912672195348198342567859761423426853791713924856961537284287419635345286179";
    char first[CELLS];

    validate_solutions = 1;
    first_solution = first;
    first_saved = 0;
    Tally t = solve_text(puzzle);
    first_solution = NULL;
    test("published puzzle has exactly one solution", t.solutions == 1);
    test("published puzzle matches the published answer", memcmp(first, answer, CELLS) == 0);
    test("a completed grid has exactly one solution", solve_text(answer).solutions == 1);

    char changed[CELLS + 1];
    memcpy(changed, puzzle, CELLS + 1);
    changed[2] = '5'; /* the row already contains a 5 */
    test("clues that break the rules give no solutions", solve_text(changed).solutions == 0);
    changed[2] = '1'; /* legal on its own, but the answer needs a 4 here */
    test("a legal but wrong clue gives no solutions", solve_text(changed).solutions == 0);

    /* The generated grids must be valid, and two seeds must give different puzzles. */
    int valid = 1, differ = 0;
    char full[CELLS], other[CELLS];
    for (unsigned long seed = 1; seed <= 200; seed++) {
        make_puzzle(seed, CELLS, full);
        make_puzzle(seed + 1, CELLS, other);
        valid &= solve_text(full).solutions == 1;
        differ |= memcmp(full, other, CELLS) != 0;
    }
    test("200 generated full grids obey the rules", valid);
    test("different seeds give different grids", differ);

    /* Compare with the independent solver on puzzles with several solutions. */
    int agree = 1, several = 0;
    for (unsigned long seed = 1; seed <= 40; seed++) {
        char text[CELLS];
        Tally slow = {0, 0, 0};
        make_puzzle(seed, 36, text);
        Tally fast = solve_text(text);
        brute(text, 0, &slow);
        agree &= fast.solutions == slow.solutions && fast.checksum == slow.checksum;
        several += fast.solutions > 1;
    }
    tui_row("   %s%d of 40 comparison puzzles had more than one solution%s", C(DIM), several, C(RESET));
    test("search matches the independent solver on 40 puzzles", agree);
    test("the comparison included puzzles with many solutions", several > 0);

    /* Splitting into tasks must not change the answer or the work. */
    int split = 1;
    for (int tasks = 1; tasks <= 4096; tasks *= 4) {
        Options opt;
        default_options(&opt);
        opt.puzzles = 3;
        opt.clues = 32;
        opt.seed = 5;
        opt.tasks_per_puzzle = tasks;

        Tally direct = solve_sequentially(&opt), base;
        long n;
        Board *list = build_tasks(&opt, &n, &base);
        Tally sum = base;
        for (long i = 0; i < n; i++)
            search(&list[i], &sum);
        split &= same_tally(&sum, &direct);
        free(list);
    }
    test("task splitting keeps solutions, checksum and node count", split);

    tui_row("%s", "");
    tui_row("%s%s: %d failure(s)%s", C(failures ? RED : GREEN), failures ? "TESTS FAILED" : "TESTS PASSED", failures, C(RESET));
    tui_close();
    return failures != 0;
}

#define TAG_REQUEST 1
#define TAG_WORK 2

/* Runs tasks start, start+stride, ... (count of them). */
static void run_tasks(const Board *tasks, long start, long count, long stride, Tally *out)
{
    for (long i = 0; i < count; i++) {
        Board b = tasks[start + i * stride];
        search(&b, out);
        tui_progress(i + 1, count);
    }
}

static void manager(long ntasks, int chunk, int workers)
{
    long next = 0;
    int stopped = 0;
    while (stopped < workers) {
        int dummy;
        MPI_Status st;
        MPI_Recv(&dummy, 1, MPI_INT, MPI_ANY_SOURCE, TAG_REQUEST, MPI_COMM_WORLD, &st);
        long job[2] = {next, 0};
        if (next < ntasks) {
            job[1] = ntasks - next < chunk ? ntasks - next : chunk;
            next += job[1];
        } else {
            stopped++;
        }
        MPI_Send(job, 2, MPI_LONG, st.MPI_SOURCE, TAG_WORK, MPI_COMM_WORLD);
        tui_progress(next, ntasks);
    }
}

static void worker(const Board *tasks, Tally *t, double *comm)
{
    for (;;) {
        int dummy = 0;
        long job[2];
        double begin = MPI_Wtime();
        MPI_Send(&dummy, 1, MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD);
        MPI_Recv(job, 2, MPI_LONG, 0, TAG_WORK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        *comm += MPI_Wtime() - begin;
        if (job[1] == 0)
            return;
        run_tasks(tasks, job[0], job[1], 1, t);
    }
}

static void print_board(const char *text)
{
    for (int r = 0; r < 9; r++) {
        char line[64];
        int used = 0;
        if (r && r % 3 == 0)
            tui_row("  ------+-------+------");
        for (int c = 0; c < 9; c++)
            used += snprintf(line + used, sizeof line - (size_t)used, "%c%s", text[r * 9 + c], c == 8 ? "" : (c % 3 == 2 ? " | " : " "));
        tui_row("  %s", line);
    }
}

/* Shows the answer to a picture's puzzle. The search is repeated outside the timed part. */
static void show_first_solution(const Options *opt, uint64_t solutions)
{
    char first[CELLS], title[64];
    snprintf(title, sizeof title, "Solution - first of %s", tui_num(solutions));
    tui_open(solutions ? title : "Solution");
    if (solutions) {
        first_solution = first;
        first_saved = 0;
        solve_text(opt->grid);
        first_solution = NULL;
        print_board(first);
    } else {
        tui_row("%sThis puzzle has no solution.%s", C(RED), C(RESET));
    }
    tui_close();
}

int main(int argc, char **argv)
{
    int rank, p, status = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    init_tables();
    tui_init();

    Options opt;
    parse_options(argc, argv, &opt);
    if (rank != 0)
        tui_live = 0; /* only rank 0 draws */
    if (opt.selftest) {
        if (rank == 0)
            status = self_test();
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return status;
    }
    if (opt.image) { /* only rank 0 reads the picture, so it need not be on every Pi */
        if (rank == 0)
            status = prepare_image(&opt);
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (status) {
            MPI_Finalize();
            return status;
        }
        MPI_Bcast(image_grid, CELLS, MPI_CHAR, 0, MPI_COMM_WORLD);
        opt.grid = image_grid;
    }

    if (rank == 0)
        tui_header("Sudoku Solver - MPI (distributed memory)", &opt, p, 1, 1);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    long ntasks;
    Tally base, t = {0, 0, 0};
    Board *tasks = build_tasks(&opt, &ntasks, &base);
    double setup = MPI_Wtime() - start;

    double comm = 0.0, begin = MPI_Wtime();
    const int dynamic = strcmp(opt.sched, "dynamic") == 0 && p > 1;
    if (!dynamic)
        tui_label = "Rank 0 share";
    if (dynamic) {
        if (rank == 0)
            manager(ntasks, opt.chunk, p - 1);
        else
            worker(tasks, &t, &comm);
    } else if (strcmp(opt.sched, "cyclic") == 0) {
        long count = ntasks / p + (rank < ntasks % p);
        run_tasks(tasks, rank, count, p, &t);
    } else {
        long each = ntasks / p, extra = ntasks % p;
        long first = rank * each + (rank < extra ? rank : extra);
        run_tasks(tasks, first, each + (rank < extra), 1, &t);
    }
    double busy = MPI_Wtime() - begin - comm;

    /* Time spent waiting for the slowest process is real parallel overhead. */
    double wait = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);
    comm += MPI_Wtime() - wait;

    uint64_t mine[3] = {t.solutions, t.checksum, t.nodes}, sum[3];
    MPI_Reduce(mine, sum, 3, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - start;
    tui_status_end();

    double rss = rss_mb(), rss_max, rss_sum, comm_max;
    uint64_t *all_nodes = rank == 0 ? malloc(sizeof(uint64_t) * (size_t)p) : NULL;
    double *all_busy = rank == 0 ? malloc(sizeof(double) * (size_t)p) : NULL;
    MPI_Reduce(&rss, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&rss, &rss_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Gather(&t.nodes, 1, MPI_UINT64_T, all_nodes, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Gather(&busy, 1, MPI_DOUBLE, all_busy, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    char *all_hosts = rank == 0 ? malloc((size_t)p * MPI_MAX_PROCESSOR_NAME) : NULL;
    int host_len;
    MPI_Get_processor_name(host, &host_len);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, all_hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        /* The dynamic manager does no searching, so balance only counts the workers. */
        int first = dynamic ? 1 : 0, doers = p - first;
        uint64_t most = 0, all = 0;
        double busy_most = 0.0, busy_all = 0.0;
        for (int i = first; i < p; i++) {
            all += all_nodes[i];
            busy_all += all_busy[i];
            if (all_nodes[i] > most)
                most = all_nodes[i];
            if (all_busy[i] > busy_most)
                busy_most = all_busy[i];
        }
        Result r = {.program = "mpi", .sched = opt.sched, .chunk = opt.chunk,
                    .procs = p, .threads = 1, .tasks = ntasks, .total_s = elapsed, .setup_s = setup,
                    .comm_s = comm_max,
                    .work_imb = all ? (double)most / ((double)all / doers) : 1.0,
                    .time_imb = busy_all > 0.0 ? busy_most / (busy_all / doers) : 1.0,
                    .rss_max_mb = rss_max, .rss_sum_mb = rss_sum,
                    .task_mb = sizeof(Board) * (double)ntasks / 1e6,
                    .tally = {sum[0] + base.solutions, sum[1] + base.checksum, sum[2] + base.nodes}};
        tui_workers("Rank", p, first, all_hosts, MPI_MAX_PROCESSOR_NAME, all_nodes, all_busy);
        report(&r);
        if (opt.grid)
            show_first_solution(&opt, r.tally.solutions);
        if (opt.check) {
            tui_status("Verifying: solving again sequentially...");
            Tally reference = solve_sequentially(&opt);
            tui_status_end();
            status = !print_check(&r.tally, &reference, "Sequential");
        }
        free(all_hosts);
        free(all_nodes);
        free(all_busy);
    }
    free(tasks);
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
