/*
 * sudoku100.h - shared code for the 100x100 Sudoku programs
 * (sudoku_seq.c, sudoku_omp.c, sudoku_mpi.c).
 *
 * The grid has 100 rows, 100 columns and 100 blocks of 10x10. Each row, column and
 * block must hold the numbers 1 to 100 once. The programs count EVERY solution of
 * the puzzle, so the total work is the same for any number of processors.
 *
 * Parts: puzzle making, image segmentation, terminal input/output, search, tasks.
 * Picture loading uses stb_image by Sean Barrett (public domain, stb_image.h).
 */
#ifndef SUDOKU100_H
#define SUDOKU100_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"

/* The size is chosen when the program runs: N = side of the grid (a perfect square from
 * 4 to 100: 4, 9, 16, 25, 36, 49, 64, 81, 100), B = side of one block, CELLS = N * N.
 * The MAX values below only set the size of the fixed arrays. */
#define MAXB 10
#define MAXN 100
#define MAXCELLS (MAXN * MAXN)
static int N = 100, B = 10, CELLS = 10000;
static uint64_t LOMASK = ~0ULL, HIMASK = (1ULL << (100 - 64)) - 1;   /* the N valid number bits */
#define BOX(r, c) (((r) / B) * B + (c) / B)

/* Sets the grid size. Returns 0, or -1 if n is not 4, 9, 16, ... 100. */
static int set_size(int n)
{
    int s = 0;
    while (s * s < n)
        s++;
    if (n < 4 || n > MAXN || s * s != n)
        return -1;
    N = n;
    B = s;
    CELLS = n * n;
    LOMASK = n >= 64 ? ~0ULL : (1ULL << n) - 1;
    HIMASK = n > 64 ? (1ULL << (n - 64)) - 1 : 0;
    return 0;
}

/* ------------------------------------ Types ------------------------------------ */

typedef struct {
    uint64_t row[MAXN][2], col[MAXN][2], box[MAXN][2]; /* numbers already used, N bits each */
    uint16_t empties[MAXCELLS];                  /* positions of the blank cells */
    uint8_t cell[MAXCELLS];                   /* 0 = blank, otherwise 1 to N */
    int nempty;
    uint64_t hash;                            /* fingerprint of the filled cells */
} Board;

/* grid keeps ONE solution: the one with the smallest hash, so every run and every
 * worker count shows the same answer. have = 1 once a solution is stored. */
typedef struct {
    uint64_t solutions, checksum, nodes;
    uint64_t best;
    int have;
    uint8_t grid[MAXCELLS];
} Tally;

typedef struct {
    int size, tasks, chunk, threads, yes, check, selftest;
    int printall;
    const char *sched, *image, *save, *solfile;
} Options;

/* A task is the list of moves that leads from the puzzle to one branch.
 * One move = cell * 128 + number. */
typedef struct {
    int depth;
    uint32_t *move;
} Task;

static uint8_t puzzle[MAXCELLS];

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static double peak_mb(void)
{
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return (double)u.ru_maxrss / 1e6;            /* bytes on macOS */
#else
    return (double)u.ru_maxrss * 1024.0 / 1e6;   /* KiB on Linux */
#endif
}

static void *must_alloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        fprintf(stderr, "Out of memory: could not get %.1f MB\n", (double)size / 1e6);
        exit(1);
    }
    return p;
}

#include "sudoku_ui.h"   /* terminal look and the automatic report */

/* ------------------------------------ Puzzle ------------------------------------ */

static uint64_t splitmix(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t cell_hash(int cell, int value)
{
    uint64_t state = (uint64_t)cell * 1000 + (uint64_t)value;
    return splitmix(&state);
}

static int bit_used(const uint64_t m[2], int d) { return (int)(m[d >> 6] >> (d & 63)) & 1; }
static void bit_flip(uint64_t m[2], int d) { m[d >> 6] ^= 1ULL << (d & 63); }

static void place(Board *b, int c, int v)
{
    int d = v - 1;
    bit_flip(b->row[c / N], d);
    bit_flip(b->col[c % N], d);
    bit_flip(b->box[BOX(c / N, c % N)], d);
    b->cell[c] = (uint8_t)v;
    b->hash += cell_hash(c, v);
}

/* Returns 0, or -1 if two equal numbers share a row, column or block. */
static int board_init(const uint8_t *grid, Board *b)
{
    memset(b, 0, sizeof *b);
    for (int c = 0; c < CELLS; c++) {
        int v = grid[c];
        if (v == 0) {
            b->empties[b->nempty++] = (uint16_t)c;
        } else if (v > N || bit_used(b->row[c / N], v - 1) || bit_used(b->col[c % N], v - 1) ||
                   bit_used(b->box[BOX(c / N, c % N)], v - 1)) {
            return -1;
        } else {
            place(b, c, v);
        }
    }
    return 0;
}

/* ------------------------------------ Search ------------------------------------ */

static uint64_t zobrist[MAXCELLS][MAXN];
static void init_tables(void)
{
    for (int c = 0; c < MAXCELLS; c++)
        for (int d = 0; d < MAXN; d++)
            zobrist[c][d] = cell_hash(c, d + 1);
}

/* Picks the blank cell with the fewest possible numbers. mask gets those numbers. */
static int pick_cell(const Board *b, uint64_t mask[2])
{
    int best = N + 1, index = 0;
    mask[0] = mask[1] = 0;
    for (int i = 0; i < b->nempty; i++) {
        int c = b->empties[i], r = c / N, k = c % N, x = BOX(r, k);
        uint64_t lo = ~(b->row[r][0] | b->col[k][0] | b->box[x][0]) & LOMASK;
        uint64_t hi = ~(b->row[r][1] | b->col[k][1] | b->box[x][1]) & HIMASK;
        int n = __builtin_popcountll(lo) + __builtin_popcountll(hi);
        if (n < best) {
            best = n;
            index = i;
            mask[0] = lo;
            mask[1] = hi;
            if (n <= 1)
                break;
        }
    }
    return index;
}

static void remove_empty(Board *b, int index)
{
    b->nempty--;
    memmove(&b->empties[index], &b->empties[index + 1], sizeof(uint16_t) * (size_t)(b->nempty - index));
}

static void keep_solution(Tally *t, const Board *b)
{
    if (!t->have || b->hash < t->best) {
        memcpy(t->grid, b->cell, CELLS);
        t->best = b->hash;
        t->have = 1;
    }
}

/* Takes the better of two stored solutions (used to join the workers' results). */
static void merge_solution(Tally *to, const uint8_t *grid, uint64_t best, int have)
{
    if (have && (!to->have || best < to->best)) {
        memcpy(to->grid, grid, CELLS);
        to->best = best;
        to->have = 1;
    }
}

static void search(Board *b, Tally *t)
{
    t->nodes++;
    if (b->nempty == 0) {
        t->solutions++;
        t->checksum += b->hash;
        keep_solution(t, b);
        return;
    }
    uint64_t mask[2];
    const int index = pick_cell(b, mask);
    if (!(mask[0] | mask[1]))
        return;

    const int c = b->empties[index], r = c / N, k = c % N, x = BOX(r, k);
    remove_empty(b, index);     /* the list stays in order, so the tree never changes */

    for (int w = 0; w < 2; w++) {
        for (uint64_t m = mask[w]; m; m &= m - 1) {
            const int d = w * 64 + __builtin_ctzll(m);
            bit_flip(b->row[r], d);
            bit_flip(b->col[k], d);
            bit_flip(b->box[x], d);
            b->cell[c] = (uint8_t)(d + 1);
            b->hash += zobrist[c][d];
            search(b, t);
            b->hash -= zobrist[c][d];
            bit_flip(b->row[r], d);
            bit_flip(b->col[k], d);
            bit_flip(b->box[x], d);
        }
    }
    b->cell[c] = 0;
    memmove(&b->empties[index + 1], &b->empties[index], sizeof(uint16_t) * (size_t)(b->nempty - index));
    b->empties[index] = (uint16_t)c;
    b->nempty++;
}

/* ------------------------------------ Tasks ------------------------------------ */

/* Puts a task's moves on a copy of the starting board. */
static void apply_task(const Board *root, const Task *task, Board *b)
{
    memcpy(b, root, sizeof *b);
    for (int i = 0; i < task->depth; i++)
        place(b, (int)(task->move[i] >> 7), (int)(task->move[i] & 127));
    int n = 0;
    for (int i = 0; i < b->nempty; i++)
        if (!b->cell[b->empties[i]])
            b->empties[n++] = b->empties[i];
    b->nempty = n;
}

static void run_task(const Board *root, const Task *task, Board *scratch, Tally *t)
{
    apply_task(root, task, scratch);
    search(scratch, t);
}

/* Splits the search tree breadth-first until there are at least `want` branches.
 * The list depends only on the puzzle and `want`, so every process builds the same
 * list and only task numbers are sent. Nodes met here are counted in *base. */
static Task *build_tasks(const Board *root, long want, long *count, Tally *base)
{
    long cap = want + N + 16, head = 0, tail = 0;
    Task *q = must_alloc(sizeof(Task) * (size_t)cap);
    Board *b = must_alloc(sizeof *b);
    uint32_t *path = must_alloc(sizeof(uint32_t) * CELLS);
    memset(base, 0, sizeof *base);
    q[tail].depth = 0;
    q[tail++].move = NULL;

    while (head < tail && tail - head < want) {
        Task task = q[head++ % cap];
        apply_task(root, &task, b);
        int depth = task.depth, index = 0;
        uint64_t mask[2] = {0, 0};
        if (depth > 0)
            memcpy(path, task.move, sizeof(uint32_t) * (size_t)depth);
        free(task.move);
        while (b->nempty) {                 /* fill cells that have only one choice */
            index = pick_cell(b, mask);
            if (__builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) != 1)
                break;
            int v = mask[0] ? __builtin_ctzll(mask[0]) + 1 : __builtin_ctzll(mask[1]) + 65;
            int c = b->empties[index];
            path[depth++] = (uint32_t)(c * 128 + v);
            place(b, c, v);
            remove_empty(b, index);
            base->nodes++;
        }
        base->nodes++;
        if (!b->nempty) {
            base->solutions++;
            base->checksum += b->hash;
            keep_solution(base, b);
            continue;
        }
        int c = b->empties[index];
        for (int w = 0; w < 2; w++)
            for (uint64_t m = mask[w]; m; m &= m - 1) {
                Task *child = &q[tail++ % cap];
                path[depth] = (uint32_t)(c * 128 + w * 64 + __builtin_ctzll(m) + 1);
                child->depth = depth + 1;
                child->move = must_alloc(sizeof(uint32_t) * (size_t)child->depth);
                memcpy(child->move, path, sizeof(uint32_t) * (size_t)child->depth);
            }
    }
    *count = tail - head;
    Task *out = must_alloc(sizeof(Task) * (size_t)*count);
    for (long i = 0; i < *count; i++)
        out[i] = q[(head + i) % cap];
    free(q);
    free(b);
    free(path);
    return out;
}

static double task_mb(const Task *tasks, long n)
{
    double bytes = (double)n * sizeof(Task);
    for (long i = 0; i < n; i++)
        bytes += (double)tasks[i].depth * sizeof(uint32_t);
    return bytes / 1e6;
}

static void free_tasks(Task *tasks, long n)
{
    for (long i = 0; i < n; i++)
        free(tasks[i].move);
    free(tasks);
}

/* ------------------------------------ Pictures ------------------------------------ */

#define CELL_PX 40
#define IMG_SIDE (N * CELL_PX + 4)

/* 5x7 shapes of the digits, one byte per row. */
static const uint8_t FONT[10][7] = {
    {14,17,19,21,25,17,14}, {4,12,4,4,4,4,14},     {14,17,1,2,4,8,31},   {31,2,4,2,1,17,14},
    {2,6,10,18,31,2,2},     {31,16,30,1,1,17,14},  {6,8,16,30,17,17,14}, {31,1,2,4,8,8,8},
    {14,17,17,14,17,17,14}, {14,17,17,15,1,2,12}};

static int write_bmp(const char *path, const uint8_t *rgb, int w, int h)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        perror(path);
        return -1;
    }
    int stride = (w * 3 + 3) & ~3;
    uint32_t size = 54u + (uint32_t)stride * (uint32_t)h;
    uint8_t head[54] = {'B', 'M'};
    uint32_t fields[][2] = {{2, size}, {10, 54}, {14, 40}, {18, (uint32_t)w}, {22, (uint32_t)h},
                            {26, 1 | (24u << 16)}, {34, size - 54}};
    for (int i = 0; i < 7; i++)
        memcpy(head + fields[i][0], &fields[i][1], 4);
    fwrite(head, 1, 54, f);
    uint8_t *line = calloc((size_t)stride, 1);
    for (int y = h - 1; line && y >= 0; y--) {
        for (int x = 0; x < w; x++) {
            const uint8_t *p = rgb + ((size_t)y * w + x) * 3;
            line[x * 3] = p[2];
            line[x * 3 + 1] = p[1];
            line[x * 3 + 2] = p[0];
        }
        fwrite(line, 1, (size_t)stride, f);
    }
    free(line);
    return fclose(f);
}

static void fill_rect(uint8_t *img, int x, int y, int w, int h, int r, int g, int b)
{
    for (int j = y; j < y + h; j++)
        for (int i = x; i < x + w; i++) {
            uint8_t *p = img + ((size_t)j * IMG_SIDE + i) * 3;
            p[0] = (uint8_t)r;
            p[1] = (uint8_t)g;
            p[2] = (uint8_t)b;
        }
}

/* Draws the puzzle. With segmented = 1 each 10x10 block gets its own colour, to show
 * how the picture was cut into blocks and cells. */
static int draw_puzzle(const char *path, const uint8_t *grid, int segmented)
{
    uint8_t *img = must_alloc((size_t)IMG_SIDE * IMG_SIDE * 3);
    memset(img, 255, (size_t)IMG_SIDE * IMG_SIDE * 3);
    for (int c = 0; c < CELLS; c++) {
        int r = c / N, k = c % N, x = k * CELL_PX + 2, y = r * CELL_PX + 2, v = grid[c];
        if (segmented) {
            int x_id = BOX(r, k);
            int shade = v ? 0 : 45;
            fill_rect(img, x, y, CELL_PX, CELL_PX, 150 + (x_id * 37) % 60 + shade,
                      150 + (x_id * 59) % 60 + shade, 150 + (x_id * 83) % 60 + shade);
        }
        if (!v)
            continue;
        char text[8];
        int len = snprintf(text, sizeof text, "%d", v);
        int tx = x + (CELL_PX - (len * 12 - 2)) / 2, ty = y + 13;
        for (int i = 0; i < len; i++)
            for (int row = 0; row < 7; row++)
                for (int col = 0; col < 5; col++)
                    if (FONT[text[i] - '0'][row] & (16 >> col))
                        fill_rect(img, tx + i * 12 + col * 2, ty + row * 2, 2, 2, 0, 0, 0);
    }
    for (int i = 0; i <= N; i++) {
        int thick = i % B == 0 ? 4 : 1, at = i * CELL_PX + (i % B == 0 ? 0 : 2);
        if (at + thick > IMG_SIDE)
            at = IMG_SIDE - thick;
        fill_rect(img, at, 0, thick, IMG_SIDE, 60, 60, 60);
        fill_rect(img, 0, at, IMG_SIDE, thick, 60, 60, 60);
    }
    int status = write_bmp(path, img, IMG_SIDE, IMG_SIDE);
    free(img);
    return status;
}

/* ---- Reading a picture ----
 * The picture can come from anywhere (a screenshot, a photo of a page, another program), so it can have
 * any font, colours, thin or grey lines, a margin or no outer border. The steps are:
 *   1. find the paper colour; ink = how much darker a pixel is than the paper (light text on a dark
 *      page is flipped first);
 *   2. find the grid lines (rows/columns that are mostly ink) and keep the set that makes a regular
 *      N x N grid (N = 4, 9 ... 100); a missing outer border is added from the cell size;
 *   3. cut out every cell, split it into glyphs (one per digit) and compare each glyph with the
 *      digit shapes of many fonts (digit_templates.h) plus the 5x7 font this program draws with;
 *   4. choose the number from the glyph scores, but only numbers 1 .. N are allowed.            */

#include "digit_templates.h"

#define UNSURE_COST 13.0 /* a number read at a higher cost per glyph is reported as unsure */
#define HOLE_COST 1.5 /* extra cost for each hole that differs from the template */
#define SHAPE_PIX (TPL_W * TPL_H)
static float tpl_pix[TPL_COUNT + 10][SHAPE_PIX]; /* shapes: the fonts first, then the built-in 5x7 font */
static float tpl_asp[TPL_COUNT + 10];
static char tpl_digit[TPL_COUNT + 10], tpl_holes[TPL_COUNT + 10];
static int tpl_total = 0;

/* Shrinks a glyph (ink 0..1 per pixel, w x h pixels) to TPL_W x TPL_H by averaging the area. */
static void shrink_glyph(const float *ink, int stride, int w, int h, float *out)
{
    for (int ty = 0; ty < TPL_H; ty++)
        for (int tx = 0; tx < TPL_W; tx++) {
            double fx0 = (double)tx * w / TPL_W, fx1 = (double)(tx + 1) * w / TPL_W;
            double fy0 = (double)ty * h / TPL_H, fy1 = (double)(ty + 1) * h / TPL_H, sum = 0, area = 0;
            for (int y = (int)fy0; y < h && y < fy1; y++)
                for (int x = (int)fx0; x < w && x < fx1; x++) {
                    double ox = (x + 1 < fx1 ? x + 1 : fx1) - (x > fx0 ? x : fx0);
                    double oy = (y + 1 < fy1 ? y + 1 : fy1) - (y > fy0 ? y : fy0);
                    sum += ink[(size_t)y * stride + x] * ox * oy;
                    area += ox * oy;
                }
            out[ty * TPL_W + tx] = area > 0 ? (float)(sum / area) : 0;
        }
    float peak = 0;
    for (int i = 0; i < SHAPE_PIX; i++)
        peak = out[i] > peak ? out[i] : peak;
    for (int i = 0; peak > 0 && i < SHAPE_PIX; i++)
        out[i] /= peak;
}

/* Number of holes (closed white areas, like the loops of 0, 6, 8, 9, 4) in a TPL_W x TPL_H shape. */
static int shape_holes(const float *pix)
{
    int mark[TPL_H + 2][TPL_W + 2], stack[(TPL_H + 2) * (TPL_W + 2)], holes = 0;
    for (int y = 0; y < TPL_H + 2; y++)
        for (int x = 0; x < TPL_W + 2; x++)
            mark[y][x] = (y > 0 && y <= TPL_H && x > 0 && x <= TPL_W && pix[(y - 1) * TPL_W + x - 1] >= 0.5f) ? 2 : 0;
    for (int y = 0; y < TPL_H + 2; y++)
        for (int x = 0; x < TPL_W + 2; x++) {
            if (mark[y][x])
                continue;
            int top = 0, edge = 0;
            stack[top++] = y * (TPL_W + 2) + x;
            mark[y][x] = 1;
            while (top) {
                int at = stack[--top], cy = at / (TPL_W + 2), cx = at % (TPL_W + 2);
                edge |= cy == 0 || cx == 0 || cy == TPL_H + 1 || cx == TPL_W + 1;
                static const int dy[4] = {1, -1, 0, 0}, dx[4] = {0, 0, 1, -1};
                for (int k = 0; k < 4; k++) {
                    int ny = cy + dy[k], nx = cx + dx[k];
                    if (ny >= 0 && ny < TPL_H + 2 && nx >= 0 && nx < TPL_W + 2 && !mark[ny][nx]) {
                        mark[ny][nx] = 1;
                        stack[top++] = ny * (TPL_W + 2) + nx;
                    }
                }
            }
            holes += !edge;
        }
    return holes;
}

static void init_shapes(void)
{
    if (tpl_total)
        return;
    for (int i = 0; i < TPL_COUNT; i++) {
        for (int p = 0; p < SHAPE_PIX; p++) {
            char ch = TPL[i].pix[p];
            tpl_pix[i][p] = (ch <= '9' ? ch - '0' : ch - 'a' + 10) / 15.0f;
        }
        tpl_asp[i] = TPL[i].aspect / 100.0f;
        tpl_digit[i] = TPL[i].digit;
    }
    tpl_total = TPL_COUNT;
    /* the 5x7 font of draw_puzzle(), so the pictures made by this program are always read */
    for (int d = 0; d < 10; d++) {
        float ink[7 * 5];
        int left = 5, right = 0;
        for (int row = 0; row < 7; row++)
            for (int col = 0; col < 5; col++) {
                ink[row * 5 + col] = (FONT[d][row] & (16 >> col)) ? 1.0f : 0.0f;
                if (ink[row * 5 + col] > 0) {
                    left = col < left ? col : left;
                    right = col > right ? col : right;
                }
            }
        shrink_glyph(ink + left, 5, right - left + 1, 7, tpl_pix[tpl_total]);
        tpl_asp[tpl_total] = (float)(right - left + 1) / 7;
        tpl_digit[tpl_total++] = (char)d;
    }
    for (int i = 0; i < tpl_total; i++)
        tpl_holes[i] = (char)shape_holes(tpl_pix[i]);
}

/* Cost of reading a glyph as each digit: the lowest distance to any shape of that digit. */
static void glyph_costs(const float *ink, int stride, int w, int h, double cost[10])
{
    float shape[SHAPE_PIX];
    shrink_glyph(ink, stride, w, h, shape);
    int holes = shape_holes(shape);
    double asp = (double)w / h, low[10][3];
    for (int d = 0; d < 10; d++)
        low[d][0] = low[d][1] = low[d][2] = 1e30;
    for (int t = 0; t < tpl_total; t++) {
        double dist = 0;
        for (int p = 0; p < SHAPE_PIX; p++) {
            double e = shape[p] - tpl_pix[t][p];
            dist += e * e;
        }
        double shift = asp > tpl_asp[t] ? asp / tpl_asp[t] : tpl_asp[t] / asp;
        dist += 4.0 * (shift - 1.0) + HOLE_COST * abs(holes - tpl_holes[t]);
        double *l = low[(int)tpl_digit[t]];
        if (dist < l[2]) { /* keep the 3 lowest distances of this digit, sorted */
            l[2] = dist;
            if (l[2] < l[1]) { double x = l[1]; l[1] = l[2]; l[2] = x; }
            if (l[1] < l[0]) { double x = l[0]; l[0] = l[1]; l[1] = x; }
        }
    }
    for (int d = 0; d < 10; d++)
        cost[d] = (low[d][0] + low[d][1] + low[d][2]) / 3;
}

/* Is there a regular set of `want` lines among pos[0..found-1]? Returns the first index or -1. The
 * lines must be evenly spaced; others (a frame, text, a side bar) are ignored. */
static int regular_run(const int *pos, int found, int want, double *pitch)
{
    for (int i = 0; i + want <= found; i++) {
        double p = (double)(pos[i + want - 1] - pos[i]) / (want - 1);
        int ok = p >= 6;
        for (int k = 0; ok && k < want; k++)
            ok = abs(pos[i + k] - (int)(pos[i] + k * p + 0.5)) <= (int)(p * 0.12) + 1;
        if (ok) {
            *pitch = p;
            return i;
        }
    }
    return -1;
}

/* Finds the grid lines along one direction. count[i] = ink pixels in row/column i. Tries several
 * levels, from strict to loose, and takes the largest N whose lines are evenly spaced. If the outer
 * border is missing, N - 1 inner lines are found and the two outer lines are added. Returns N
 * (lines in out[0..N]) or 0. */
static int find_grid_lines(const int *count, int len, int *out, int exact_n)
{
    int peak = 0, pos[1024];
    for (int i = 0; i < len; i++)
        peak = count[i] > peak ? count[i] : peak;
    if (peak < 8)
        return 0;
    for (int outer = 1; outer >= 0; outer--)
        for (double level = 0.85; level > 0.3; level -= 0.1) {
            int found = 0, start = -1;
            for (int i = 0; i <= len; i++) {
                int line = i < len && count[i] >= level * peak;
                if (line && start < 0)
                    start = i;
                if (!line && start >= 0) {
                    if (found < 1024)
                        pos[found++] = (start + i - 1) / 2;
                    start = -1;
                }
            }
            for (int n = MAXN; n >= 4; n--) {
                int s = 0;
                while (s * s < n)
                    s++;
                if (s * s != n || (exact_n && n != exact_n))
                    continue;
                int want = outer ? n + 1 : n - 1;
                double pitch;
                int at = want >= 3 ? regular_run(pos, found, want, &pitch) : -1;
                if (at < 0)
                    continue;
                for (int k = 0; k < want; k++)
                    out[k + (outer ? 0 : 1)] = pos[at + k];
                if (!outer) {
                    out[0] = pos[at] - (int)(pitch + 0.5);
                    out[n] = pos[at + want - 1] + (int)(pitch + 0.5);
                    if (out[0] < 0 || out[n] >= len)
                        continue;
                }
                return n;
            }
        }
    return 0;
}

#define MAXGLYPH 4
#define INK_ON 0.35f /* a pixel is part of a glyph when it is this share of the darkest ink */

/* Reads glyphs 0..glyphs-1 (columns gx0..gx1 of the cell picture c, rows y0..y1) as one number
 * 1 .. N: the digits with the lowest total cost. Returns 0 if no number fits. */
static int decode_glyphs(const float *c, int cw, int y0, int y1, const int *gx0, const int *gx1, int glyphs, double *per)
{
    double cost[3][10];
    for (int g = 0; g < glyphs; g++) {
        int x0 = gx0[g], x1 = gx1[g], gy0 = y1, gy1 = y0;
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++)
                if (c[y * cw + x] > INK_ON) {
                    gy0 = y < gy0 ? y : gy0;
                    gy1 = y > gy1 ? y : gy1;
                }
        if (gy1 < gy0 || x1 < x0)
            return 0;
        glyph_costs(c + (size_t)gy0 * cw + x0, cw, x1 - x0 + 1, gy1 - gy0 + 1, cost[g]);
    }
    int combos = glyphs == 1 ? 10 : (glyphs == 2 ? 100 : 1000), best = 0;
    double best_cost = 1e30;
    for (int v = 0; v < combos; v++) {
        int digit[3] = {0, 0, 0}, rest = v;
        for (int g = glyphs - 1; g >= 0; g--) {
            digit[g] = rest % 10;
            rest /= 10;
        }
        int value = 0;
        double total = 0;
        for (int g = 0; g < glyphs; g++) {
            value = value * 10 + digit[g];
            total += cost[g][digit[g]];
        }
        if (value < 1 || value > N || (glyphs > 1 && digit[0] == 0))
            continue;
        if (total < best_cost) {
            best_cost = total;
            best = value;
        }
    }
    *per = best ? best_cost / glyphs : 1e30;
    return best;
}

/* Reads the number in one cell (the rectangle between the grid lines), 0 if it is empty.
 * `ink` is 0..1 per pixel of the whole picture. *unsure is set when no good reading was found. */
static int read_cell(const float *ink, int w, int left, int right, int top, int bottom, float strong, int *unsure)
{
    int pitch = right - left < bottom - top ? right - left : bottom - top;
    int mx = pitch / 16 + 1, my = pitch / 16 + 1;
    left += mx, right -= mx, top += my, bottom -= my;
    if (right - left < 2 || bottom - top < 2)
        return 0;
    int cw = right - left + 1, ch = bottom - top + 1;
    float peak = 0;
    for (int y = top; y <= bottom; y++)
        for (int x = left; x <= right; x++)
            peak = ink[(size_t)y * w + x] > peak ? ink[(size_t)y * w + x] : peak;
    if (peak < 0.25f * strong)
        return 0;
    /* a copy of the cell, scaled so the darkest pixel is 1, with ink < 0.5 dropped to its own level */
    float *c = must_alloc((size_t)cw * ch * sizeof *c);
    for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++)
            c[y * cw + x] = ink[(size_t)(top + y) * w + left + x] / peak;
    /* remove what touches the edge and runs along it: it is the grid line, not a digit */
    for (int pass = 0; pass < 3; pass++) {
        for (int side = 0; side < 4; side++) {
            int lenx = side < 2 ? cw : ch, depth = side < 2 ? ch : cw, got = 0;
            for (int i = 0; i < lenx; i++) {
                int x = side < 2 ? i : (side == 2 ? 0 : cw - 1), y = side < 2 ? (side == 0 ? 0 : ch - 1) : i;
                got += c[y * cw + x] > INK_ON;
            }
            (void)depth;
            if (got * 10 > lenx * 7)
                for (int i = 0; i < lenx; i++) {
                    int x = side < 2 ? i : (side == 2 ? 0 : cw - 1), y = side < 2 ? (side == 0 ? 0 : ch - 1) : i;
                    c[y * cw + x] = 0;
                }
        }
    }
    int y0 = ch, y1 = -1;
    for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++)
            if (c[y * cw + x] > INK_ON) {
                y0 = y < y0 ? y : y0;
                y1 = y > y1 ? y : y1;
            }
    if (y1 < 0 || y1 - y0 + 1 < ch / 6 || y1 - y0 + 1 < 3) {
        free(c);
        return 0;
    }
    /* glyphs = runs of columns that have ink */
    int gx0[MAXGLYPH + 8], gx1[MAXGLYPH + 8], glyphs = 0, start = -1;
    for (int x = 0; x <= cw; x++) {
        int has = 0;
        for (int y = y0; x < cw && y <= y1 && !has; y++)
            has = c[y * cw + x] > INK_ON;
        if (has && start < 0)
            start = x;
        if (!has && start >= 0) {
            if (glyphs < MAXGLYPH + 8) {
                gx0[glyphs] = start;
                gx1[glyphs++] = x - 1;
            }
            start = -1;
        }
    }
    /* drop specks (a dot or a bit of a line) that are much smaller than the digits */
    int kept = 0, gh = y1 - y0 + 1;
    for (int g = 0; g < glyphs; g++) {
        int area = 0;
        for (int y = y0; y <= y1; y++)
            for (int x = gx0[g]; x <= gx1[g]; x++)
                area += c[y * cw + x] > INK_ON;
        if (area >= 3 && (gx1[g] - gx0[g] + 1) * 12 >= gh) {
            gx0[kept] = gx0[g];
            gx1[kept++] = gx1[g];
        }
    }
    glyphs = kept;
    /* Digits of one number, read from the glyphs gx0..gx1 (columns of c). Returns the number (0 if
     * none fits 1 .. N) and its cost per glyph in *per. */
    int value = 0;
    double per = 1e30;
    if (glyphs >= 1 && glyphs <= 3) {
        value = decode_glyphs(c, cw, y0, y1, gx0, gx1, glyphs, &per);
    } else if (glyphs == 0) {
        free(c);
        return 0;
    }
    /* Digits that touch look like one wide glyph: cut each wide glyph where it is thinnest and
     * see whether the pieces read better (a lower cost per glyph) than the glyphs as they are. */
    if (N >= 10 && glyphs >= 1 && glyphs <= 2) {
        int sx0[3], sx1[3], pieces = 0, wide = 0;
        for (int g = 0; g < glyphs; g++) {
            int gw = gx1[g] - gx0[g] + 1, k = gw * 100 < gh * 95 ? 1 : (gw * 100 < gh * 170 ? 2 : 3);
            if (k == 3 && N < 100)
                k = 2;
            if (pieces + k > 3) {
                pieces = 99;
                break;
            }
            wide |= k > 1;
            int prev = gx0[g];
            for (int j = 1; j < k; j++) {
                int mid = gx0[g] + gw * j / k, best = mid, least = 1 << 30;
                for (int x = mid - gw / 6 - 1; x <= mid + gw / 6 + 1; x++) {
                    int sum = 0;
                    if (x < prev + 2 || x > gx1[g] - 2)
                        continue;
                    for (int y = y0; y <= y1; y++)
                        sum += c[y * cw + x] > INK_ON;
                    if (sum < least) {
                        least = sum;
                        best = x;
                    }
                }
                sx0[pieces] = prev;
                sx1[pieces++] = best - 1;
                prev = best;
            }
            sx0[pieces] = prev;
            sx1[pieces++] = gx1[g];
        }
        if (wide && pieces <= 3) {
            double p2;
            int v2 = decode_glyphs(c, cw, y0, y1, sx0, sx1, pieces, &p2);
            if (v2 && p2 < per) {
                value = v2;
                per = p2;
            }
        }
    }
    free(c);
    if (value == 0 || per > UNSURE_COST)
        *unsure = 1;
    return value;
}

/* Image segmentation: picture -> ink map -> grid lines -> N blocks and N*N cells -> one number per
 * cell. With OpenMP the cells are read in parallel. Returns NULL on success, or a message that says
 * what went wrong. */
static const char *segment_image(const char *path, uint8_t *grid, int size)
{
    static char message[200];
    int w, h, channels, xs[MAXN + 2], ys[MAXN + 2];
    double t0 = now_s();
    unsigned char *rgba = stbi_load(path, &w, &h, &channels, 4);
    if (!rgba)
        return "cannot open this picture";
    size_t pixels = (size_t)w * h;
    uint8_t *gray = must_alloc(pixels);
    long histogram[256] = {0};
    for (size_t i = 0; i < pixels; i++) {
        unsigned a = rgba[i * 4 + 3];
        unsigned v = (rgba[i * 4] * 77u + rgba[i * 4 + 1] * 150u + rgba[i * 4 + 2] * 29u) >> 8;
        gray[i] = (uint8_t)((v * a + 255u * (255u - a)) / 255u); /* a see-through pixel is paper-white */
        histogram[gray[i]]++;
    }
    stbi_image_free(rgba);
    /* the paper is the most common level (of 32 steps); a dark page is turned round */
    long steps[8] = {0};
    int paper = 0;
    for (int v = 0; v < 256; v++)
        steps[v >> 5] += histogram[v];
    for (int s = 1; s < 8; s++)
        paper = steps[s] > steps[paper] ? s : paper;
    int dark_page = paper < 4;
    long near = 0;
    paper = paper * 32 + 16;
    {
        long best = -1;
        for (int v = (paper - 16 > 0 ? paper - 16 : 0); v < paper + 16 && v < 256; v++)
            if (histogram[v] > best) {
                best = histogram[v];
                near = v;
            }
    }
    paper = (int)near;
    float *ink = must_alloc(pixels * sizeof *ink);
    float strong = 0;
    for (size_t i = 0; i < pixels; i++) {
        int diff = dark_page ? gray[i] - paper : paper - gray[i];
        ink[i] = diff > 0 ? (float)diff / 255.0f : 0;
        strong = ink[i] > strong ? ink[i] : strong;
    }
    free(gray);
    if (strong < 0.25f) {
        free(ink);
        return "the picture has no clear dark lines or numbers on a light page";
    }
    /* grid lines: count the ink pixels of every row and column (any ink darker than 18% of the darkest) */
    int *colsum = calloc((size_t)w + 1, sizeof(int)), *rowsum = calloc((size_t)h + 1, sizeof(int));
    float level = 0.18f * strong;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            if (ink[(size_t)y * w + x] >= level) {
                colsum[x]++;
                rowsum[y]++;
            }
    int nx = find_grid_lines(colsum, w, xs, size), ny = nx ? find_grid_lines(rowsum, h, ys, nx) : 0;
    int tmp[MAXN + 2], bigger = size && nx == size ? find_grid_lines(colsum, w, tmp, 0) : 0;
    free(colsum);
    free(rowsum);
    double t1 = now_s();
    if (bigger > size) { /* the lines also fit a bigger grid: the size given is probably wrong */
        free(ink);
        snprintf(message, sizeof message, "you said %dx%d, but this picture looks like a %dx%d grid; check the size", size, size, bigger, bigger);
        return message;
    }
    if (size && (!nx || nx != ny)) {
        free(ink);
        snprintf(message, sizeof message, "this picture does not show a %dx%d grid (%d lines across and %d down were expected); is the size right, the picture straight and the whole grid in it?", size, size, size + 1, size + 1);
        return message;
    }
    if (!nx || nx != ny || set_size(nx)) {
        free(ink);
        return "cannot find the grid lines of a 4x4, 9x9, 16x16 ... or 100x100 Sudoku (is the picture straight and the whole grid in it?)";
    }
    init_shapes();
    int unsure_total = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : unsure_total)
#endif
    for (int c = 0; c < CELLS; c++) {
        int unsure = 0;
        grid[c] = (uint8_t)read_cell(ink, w, xs[c % N], xs[c % N + 1], ys[c / N], ys[c / N + 1], strong, &unsure);
        unsure_total += unsure;
    }
    free(ink);
    printf("Image segmentation: %dx%d pixels, %d+%d grid lines, %d blocks, %d cells (size %dx%d)\n", w, h, N + 1, N + 1, N, CELLS, N, N);
    printf("  find grid %.4f s, read cells %.4f s\n", t1 - t0, now_s() - t1);
    if (unsure_total)
        printf("  Note: %d cell%s could not be read with confidence. Check the puzzle shown below"
               " (use the menu command set to fix it, or use a clearer picture).\n", unsure_total, unsure_total == 1 ? "" : "s");
    return NULL;
}

/* ------------------------------------ Terminal ------------------------------------ */

/* Shows one 10x10 block. Numbers the solver filled in are green; blanks are dots. */
static void show_block(const uint8_t *grid, int block)
{
    ui_init();
    int top = (block - 1) / B * B, left = (block - 1) % B * B;
    printf("\n%sBlock %d%s  (rows %d-%d, columns %d-%d)\n", UI_C(UI_BOLD), block, UI_C(UI_RESET), top + 1,
           top + B, left + 1, left + B);
    printf("%s     ", UI_C(UI_DIM));
    for (int c = 0; c < B; c++)
        printf("%4d", left + c + 1);
    printf("%s\n", UI_C(UI_RESET));
    for (int r = top; r < top + B; r++) {
        printf("%s%4d %s", UI_C(UI_DIM), r + 1, UI_C(UI_RESET));
        for (int c = left; c < left + B; c++) {
            int v = grid[r * N + c];
            if (!v)
                printf("%s%4s%s", UI_C(UI_DIM), ".", UI_C(UI_RESET));
            else if (!puzzle[r * N + c])
                printf("%s%4d%s", UI_C(UI_GREEN), v, UI_C(UI_RESET));
            else
                printf("%4d", v);
        }
        printf("\n");
    }
}

static int count_blanks(const uint8_t *grid)
{
    int n = 0;
    for (int c = 0; c < CELLS; c++)
        n += grid[c] == 0;
    return n;
}

static int save_text(const char *path, const uint8_t *grid)
{
    FILE *f = fopen(path, "w");
    if (!f) {
        perror(path);
        return -1;
    }
    for (int c = 0; c < CELLS; c++)
        fprintf(f, "%d%c", grid[c], c % N == N - 1 ? '\n' : ' ');
    return fclose(f);
}

/* Asks for one whole number. Enter keeps the default. Returns -1 at end of input. */
static long ask(const char *question, long def, long lo, long hi)
{
    char line[128];
    ui_init();
    for (;;) {
        printf("  %s  %s[%ld]%s: ", question, UI_C(UI_DIM), def, UI_C(UI_RESET));
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin))
            return -1;
        if (line[0] == '\n')
            return def;
        char *end;
        long v = strtol(line, &end, 10);
        if (end != line && (*end == '\n' || *end == '\0') && v >= lo && v <= hi)
            return v;
        printf("  %sPlease type a number from %ld to %ld.%s\n", UI_C(UI_RED), lo, hi, UI_C(UI_RESET));
    }
}

static void help_line(const char *cmd, const char *what)
{
    printf("    %s%-22s%s %s\n", UI_C(UI_CYAN), cmd, UI_C(UI_RESET), what);
}

static void print_menu_help(void)
{
    printf("\n  %sYou can change the puzzle first. Type a command, or just press Enter to solve.%s\n\n",
           UI_C(UI_BOLD), UI_C(UI_RESET));
    help_line("solve", "start solving now");
    help_line("show <1-100>", "look at one 10x10 block");
    help_line("set <row> <col> <n>", "put number n in a cell (0 = make it blank)");
        help_line("picture <file.bmp>", "save the puzzle as a picture");
    help_line("help", "show this list again");
    help_line("quit", "leave without solving");
}

/* Lets the user look at and change the puzzle. Returns 1 to quit. */
static int menu(uint8_t *grid)
{
    char line[512], path[480];
    print_menu_help();
    for (;;) {
        printf("\n  %s>%s ", UI_C(UI_BOLD), UI_C(UI_RESET));
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin))
            return 0;
        int a, r, c, v;
        if (sscanf(line, "show %d", &a) == 1 && a >= 1 && a <= N) {
            show_block(grid, a);
        } else if (sscanf(line, "set %d %d %d", &r, &c, &v) == 3 && r >= 1 && r <= N && c >= 1 && c <= N &&
                   v >= 0 && v <= N) {
            int i = (r - 1) * N + c - 1, old = grid[i];
            Board *b = must_alloc(sizeof *b);
            grid[i] = (uint8_t)v;
            if (board_init(grid, b)) {
                grid[i] = (uint8_t)old;
                printf("  %sNot allowed: %d is already in that row, column or block.%s\n", UI_C(UI_RED), v,
                       UI_C(UI_RESET));
            } else {
                printf("  %sDone:%s row %d, column %d is now %d.\n", UI_C(UI_GREEN), UI_C(UI_RESET), r, c, v);
            }
            free(b);
        } else if (sscanf(line, "picture %479s", path) == 1) {
            if (!draw_puzzle(path, grid, 0))
                printf("  %sSaved%s %s\n", UI_C(UI_GREEN), UI_C(UI_RESET), path);
        } else if (!strcmp(line, "solve\n") || !strcmp(line, "\n")) {
            return 0;
        } else if (!strcmp(line, "quit\n")) {
            return 1;
        } else if (!strcmp(line, "help\n") || !strcmp(line, "?\n")) {
            print_menu_help();
        } else {
            printf("  %sI do not understand that. Type help to see the commands.%s\n", UI_C(UI_RED),
                   UI_C(UI_RESET));
        }
    }
}

static int parse_options(int argc, char **argv, Options *o)
{
    int c;
    *o = (Options){.solfile = "solution.txt", .tasks = 2000, .chunk = 1, .sched = "dynamic"};
    while ((c = getopt(argc, argv, "n:i:o:r:T:d:g:t:ypCS")) != -1) {
        switch (c) {
        case 'n': o->size = atoi(optarg); break;
        case 'i': o->image = optarg; break;
        case 'o': o->save = optarg; break;
        case 'r': o->solfile = optarg; break;
        case 'p': o->printall = 1; break;
        case 'T': o->tasks = atoi(optarg); break;
        case 'd': o->sched = optarg; break;
        case 'g': o->chunk = atoi(optarg); break;
        case 't': o->threads = atoi(optarg); break;
        case 'y': o->yes = 1; break;
        case 'C': o->check = 1; break;
        case 'S': o->selftest = 1; break;
        default: goto usage;
        }
    }
    if (o->size && set_size(o->size)) {
        fprintf(stderr, "Size must be 4, 9, 16, 25, 36, 49, 64, 81 or 100 (a perfect square).\n");
        return -1;
    }
    if (optind == argc && o->tasks >= 1 && o->tasks <= 2000000 &&
        o->chunk >= 1 && o->threads >= 0 &&
        (!strcmp(o->sched, "block") || !strcmp(o->sched, "cyclic") || !strcmp(o->sched, "dynamic")))
        return 0;
usage:
    fprintf(stderr,
            "Usage: %s [-y] [-n size (4, 9, 16 ... 100)] [-i picture of a Sudoku (.png .jpg .bmp)] [-o segmented.bmp]\n"
            "       [-r solution.txt] [-p (print the whole solved grid)]\n"
            "       [-T tasks] [-d block|cyclic|dynamic] [-g chunk] [-t threads] [-C] [-S]\n",
            argv[0]);
    return -1;
}

/* Gets the puzzle from the user (or from the options with -y).
 * ask_threads = 1 also asks for the number of threads. Returns 0 to go on. */
static int get_puzzle(Options *o, int ask_threads)
{
    if (!o->yes) {
        ui_banner();
        int steps = (o->image ? 0 : 1) + (ask_threads && !o->threads ? 1 : 0);
        int step = 0;
        if (!o->image) {
            static char path[480];
            ui_step(++step, steps, "Choose your puzzle: its size, then a picture of it");
            if (!o->size) {
                long n;
                do {
                    n = ask("Size N of the N x N Sudoku (4, 9, 16, 25, 36, 49, 64, 81, 100)", 9, 4, 100);
                } while (n >= 0 && set_size((int)n) && printf("N must be a perfect square: 4, 9, 16, 25, 36, 49, 64, 81 or 100.\n"));
                if (n < 0)
                    return 1;
                o->size = (int)n;
            }
            printf("  %sThe picture can be .png, .jpg or .bmp.%s\n", UI_C(UI_DIM), UI_C(UI_RESET));
            printf("  Picture file name: ");
            fflush(stdout);
            if (!fgets(path, sizeof path, stdin))
                return 1;
            path[strcspn(path, "\n")] = '\0';
            o->image = path;
        }
        if (ask_threads && !o->threads) {
            ui_step(++step, steps, "Choose how many threads to use");
            printf("  %sThis computer has %d cores. Using about that many is usually fastest.%s\n",
                   UI_C(UI_DIM), ui_cores(), UI_C(UI_RESET));
            long t = ask("Number of threads", ui_cores() < 4 ? ui_cores() : 4, 1, 100000);
            if (t < 0)
                return 1;
            o->threads = (int)t;
        }
    }
    if (!o->image) {
        fprintf(stderr, "Give a picture of the Sudoku with -i picture.png (the program reads pictures only).\n");
        return 1;
    }
    const char *problem = segment_image(o->image, puzzle, o->size);
    if (problem) {
        fprintf(stderr, "%s: %s\n", o->image, problem);
        return 1;
    }
    ui_init();
    printf("\n%sYour puzzle:%s %dx%d, %d given, %d blank   %s(block 1 shown)%s\n", UI_C(UI_BOLD), UI_C(UI_RESET), N, N,
           CELLS - count_blanks(puzzle), count_blanks(puzzle), UI_C(UI_DIM), UI_C(UI_RESET));
    show_block(puzzle, 1);
    if (!o->yes && menu(puzzle))
        return 1;
    if (o->save && !draw_puzzle(o->save, puzzle, 1))
        printf("  Segmented picture saved to %s\n", o->save);
    return 0;
}

static void print_header(const char *name, int workers, const Options *o)
{
    ui_run_box(name, workers, o, count_blanks(puzzle));
}

/* Checks that the grid is a full valid Sudoku and keeps every clue of the puzzle. */
static int solution_ok(const uint8_t *g)
{
    for (int i = 0; i < CELLS; i++)
        if (puzzle[i] && puzzle[i] != g[i])
            return 0;
    for (int u = 0; u < N; u++) {
        uint8_t r[MAXN + 1] = {0}, c[MAXN + 1] = {0}, x[MAXN + 1] = {0};
        for (int k = 0; k < N; k++) {
            int a = g[u * N + k], b = g[k * N + u];
            int d = g[((u / B) * B + k / B) * N + (u % B) * B + k % B];
            if (a < 1 || a > N || b < 1 || b > N || d < 1 || d > N || r[a]++ || c[b]++ || x[d]++)
                return 0;
        }
    }
    return 1;
}

/* Shows one solved grid: block 1 on screen (the whole grid with -p), all of it saved to a file. */
static void print_solution(const Tally *t, const Options *o)
{
    if (!t->have) {
        printf("\nNo solution to show: the puzzle has no solution.\n");
        return;
    }
    ui_section("The solved grid");
    ui_note("One of %s solutions; it is the same one for any number of workers.", ui_num(t->solutions));
    if (o->printall) {
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++)
                printf("%d%c", t->grid[r * N + c], c == N - 1 ? '\n' : ' ');
        }
    } else {
        ui_note("Block 1 is shown (green = filled in by the solver). Use -p to print the whole grid.");
        show_block(t->grid, 1);
    }
    if (!save_text(o->solfile, t->grid))
        printf("\n  %sSaved:%s the whole solved grid (%d rows of %d numbers) is in %s\n", UI_C(UI_GREEN),
               UI_C(UI_RESET), N, N, o->solfile);
    fflush(stdout);
}

/* Solves the whole puzzle on one core. Returns 0 if two clues clash. */
static int solve_one(const uint8_t *grid, Tally *t)
{
    Board *b = must_alloc(sizeof *b);
    memset(t, 0, sizeof *t);
    int ok = board_init(grid, b) == 0;
    if (ok)
        search(b, t);
    free(b);
    return ok;
}

#endif
