/*
 * sudoku_ui.h - terminal look and the automatic performance report
 * (used by sudoku_seq.c, sudoku_omp.c, sudoku_mpi.c through sudoku100.h).
 *
 * What is in here:
 *   - small drawing tools: colours, boxes, lines, bars
 *   - ui_banner / ui_run_box : the screen shown before solving
 *   - ui_report              : the report shown automatically after solving
 *   - the baseline file      : the one-core time is saved, so the parallel
 *                              programs can show the real speedup later
 *
 * Colours and box characters are used only on a real terminal. In a pipe or a file
 * the output is plain text. Set NO_COLOR=1 to switch colours off, or SUDOKU_COLOR=1
 * to force them on (mpirun hides the terminal from the programs).
 */
#ifndef SUDOKU_UI_H
#define SUDOKU_UI_H

#include <stdarg.h>

#define UI_WIDTH 70                      /* width of every box and line */
#define BASELINE_FILE "sudoku_baseline.txt"

static int ui_ready, ui_color, ui_fancy;

/* Things the report needs from sudoku100.h (defined further down in that file). */
static int solution_ok(const uint8_t *g);
static int solve_one(const uint8_t *grid, Tally *t);

#define UI_RESET "\033[0m"
#define UI_BOLD "\033[1m"
#define UI_DIM "\033[2m"
#define UI_RED "\033[31m"
#define UI_GREEN "\033[32m"
#define UI_YELLOW "\033[33m"
#define UI_CYAN "\033[36m"
#define UI_C(code) (ui_color ? (code) : "")

static void ui_init(void)
{
    if (ui_ready)
        return;
    ui_ready = 1;
    const char *force = getenv("SUDOKU_COLOR"), *term = getenv("TERM");
    int tty = isatty(STDOUT_FILENO);
    /* mpirun gives the ranks a pipe, so also accept an MPI rank with a normal TERM. */
    if (!tty && getenv("OMPI_COMM_WORLD_RANK") && term && strcmp(term, "dumb"))
        tty = 1;
    ui_fancy = tty;
    ui_color = tty && !getenv("NO_COLOR") && term && strcmp(term, "dumb");
    if (force && *force) {
        ui_color = ui_fancy = *force != '0';
    }
}

/* Number of characters you SEE in s (colour codes and UTF-8 tails do not count). */
static int ui_vlen(const char *s)
{
    int n = 0;
    for (; *s; s++) {
        if (*s == '\033') {
            while (*s && *s != 'm')
                s++;
            if (!*s)
                break;
        } else if (((unsigned char)*s & 0xC0) != 0x80) {
            n++;
        }
    }
    return n;
}

static void ui_repeat(const char *s, int n)
{
    for (int i = 0; i < n; i++)
        fputs(s, stdout);
}

static const char *ui_h(void) { return ui_fancy ? "─" : "-"; }

/* A box line:  | text            |  (text may hold colours) */
static void ui_box_line(const char *text)
{
    int pad = UI_WIDTH - 4 - ui_vlen(text);
    printf("%s%s %s", UI_C(UI_CYAN), ui_fancy ? "│" : "|", UI_C(UI_RESET));
    fputs(text, stdout);
    ui_repeat(" ", pad > 0 ? pad : 0);
    printf(" %s%s%s\n", UI_C(UI_CYAN), ui_fancy ? "│" : "|", UI_C(UI_RESET));
}

static void ui_box_edge(int top)
{
    printf("%s%s", UI_C(UI_CYAN), ui_fancy ? (top ? "╭" : "╰") : "+");
    ui_repeat(ui_h(), UI_WIDTH - 2);
    printf("%s%s\n", ui_fancy ? (top ? "╮" : "╯") : "+", UI_C(UI_RESET));
}

/* Centred text in a box (one or two lines). */
static void ui_title(const char *line1, const char *line2)
{
    char buf[256];
    const char *lines[2] = {line1, line2};
    ui_box_edge(1);
    for (int i = 0; i < 2; i++) {
        if (!lines[i])
            continue;
        int pad = (UI_WIDTH - 4 - ui_vlen(lines[i])) / 2;
        snprintf(buf, sizeof buf, "%*s%s%s%s", pad > 0 ? pad : 0, "", i == 0 ? UI_C(UI_BOLD) : UI_C(UI_DIM),
                 lines[i], UI_C(UI_RESET));
        ui_box_line(buf);
    }
    ui_box_edge(0);
}

/* "-- Section name ------------" */
static void ui_section(const char *name)
{
    printf("\n%s%s%s %s%s%s ", UI_C(UI_CYAN), ui_h(), ui_h(), UI_C(UI_BOLD), name, UI_C(UI_RESET));
    printf("%s", UI_C(UI_CYAN));
    ui_repeat(ui_h(), UI_WIDTH - 4 - ui_vlen(name));
    printf("%s\n", UI_C(UI_RESET));
}

/* "  Label           : value" - run_tests.sh reads some of these lines. */
static void ui_row(const char *label, const char *fmt, ...)
{
    char value[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(value, sizeof value, fmt, ap);
    va_end(ap);
    printf("  %s%-18s%s: %s\n", UI_C(UI_DIM), label, UI_C(UI_RESET), value);
}

static void ui_note(const char *fmt, ...)
{
    char text[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    printf("  %s%s%s\n", UI_C(UI_DIM), text, UI_C(UI_RESET));
}

/* A bar of width w that is full when frac = 1. */
static void ui_bar(double frac, int w)
{
    if (frac < 0)
        frac = 0;
    if (frac > 1)
        frac = 1;
    int full = (int)(frac * w + 0.5);
    printf("%s", UI_C(UI_GREEN));
    for (int i = 0; i < full; i++)
        fputs(ui_fancy ? "█" : "#", stdout);
    printf("%s%s", UI_C(UI_RESET), UI_C(UI_DIM));
    for (int i = full; i < w; i++)
        fputs(ui_fancy ? "░" : ".", stdout);
    printf("%s", UI_C(UI_RESET));
}

/* 12345678 -> "12,345,678" (into a rotating buffer, so it can be used inside printf). */
static const char *ui_num(unsigned long long v)
{
    static char ring[6][32];
    static int at;
    char raw[32], *out = ring[at = (at + 1) % 6];
    int n = snprintf(raw, sizeof raw, "%llu", v), j = 0;
    for (int i = 0; i < n; i++) {
        if (i && (n - i) % 3 == 0)
            out[j++] = ',';
        out[j++] = raw[i];
    }
    out[j] = '\0';
    return out;
}

static const char *ui_secs(double s)
{
    static char ring[4][32];
    static int at;
    char *out = ring[at = (at + 1) % 4];
    if (s < 1)
        snprintf(out, 32, "%.3f s", s);
    else if (s < 60)
        snprintf(out, 32, "%.2f s", s);
    else
        snprintf(out, 32, "%dm %04.1fs", (int)(s / 60), s - 60 * (int)(s / 60));
    return out;
}

static int ui_cores(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

/* ------------------------------ before solving ------------------------------ */

static void ui_banner(void)
{
    ui_init();
    char sub[96];
    snprintf(sub, sizeof sub, "counts EVERY solution of a %dx%d Sudoku  (seq / OpenMP / MPI)", N, N);
    printf("\n");
    ui_title("SUDOKU SOLVER", sub);
}

static void ui_step(int n, int of, const char *what)
{
    printf("\n%s%sSTEP %d of %d%s  %s%s%s\n", UI_C(UI_BOLD), UI_C(UI_YELLOW), n, of, UI_C(UI_RESET),
           UI_C(UI_BOLD), what, UI_C(UI_RESET));
}

/* Settings box shown just before the search starts. */
static void ui_run_box(const char *model, int workers, const Options *o, int blanks)
{
    ui_init();
    char line[200];
    printf("\n");
    ui_box_edge(1);
    snprintf(line, sizeof line, "%sRUNNING%s  %s", UI_C(UI_BOLD), UI_C(UI_RESET), model);
    ui_box_line(line);
    snprintf(line, sizeof line, "Puzzle    : %dx%d, %d given, %d blank", N, N, CELLS - blanks, blanks);
    ui_box_line(line);
    if (workers > 0) {
        snprintf(line, sizeof line, "Workers   : %d   (this computer has %d cores)", workers, ui_cores());
        ui_box_line(line);
        snprintf(line, sizeof line, "Schedule  : %s, chunk %d, %d tasks", o->sched, o->chunk, o->tasks);
        ui_box_line(line);
    } else {
        ui_box_line("Workers   : 1   (one core, no parallel work)");
    }
    ui_box_edge(0);
    printf("\nSolving...  (every solution is counted)\n");
    fflush(stdout);
}

/* ---------------------------- the baseline file ---------------------------- */
/* One line per puzzle:  <puzzle fingerprint> <one-core seconds> */

static uint64_t ui_puzzle_key(void)
{
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < CELLS; i++)
        h = (h ^ puzzle[i]) * 1099511628211ULL;
    return h;
}

static double ui_baseline_load(void)
{
    FILE *f = fopen(BASELINE_FILE, "r");
    if (!f)
        return -1;
    unsigned long long key, want = ui_puzzle_key();
    double sec, found = -1;
    while (fscanf(f, "%llx %lf", &key, &sec) == 2)
        if (key == want)
            found = sec;
    fclose(f);
    return found;
}

static void ui_baseline_save(double seconds)
{
    unsigned long long keys[64], want = ui_puzzle_key();
    double secs[64];
    int n = 0;
    FILE *f = fopen(BASELINE_FILE, "r");
    if (f) {
        while (n < 63 && fscanf(f, "%llx %lf", &keys[n], &secs[n]) == 2)
            if (keys[n] != want)
                n++;
        fclose(f);
    }
    keys[n] = want;
    secs[n++] = seconds;
    f = fopen(BASELINE_FILE, "w");
    if (!f)
        return;
    for (int i = 0; i < n; i++)
        fprintf(f, "%016llx %.6f\n", keys[i], secs[i]);
    fclose(f);
}

/* ------------------------------ after solving ------------------------------ */

typedef struct {
    const char *model;            /* "Sequential", "OpenMP", "MPI" */
    const char *kind;             /* "Thread" or "Rank" */
    int workers;                  /* how many do real work (0 = sequential) */
    int count, first;             /* arrays hold entries first..count-1 */
    const long *tasks;
    const uint64_t *nodes;
    const double *busy;
    const Tally *t;
    double seconds, setup;
    long ntasks;
    double task_mb;
    double mem_each, mem_total;   /* MB; mem_total = mem_each when one process */
    int verified;                 /* -1 not asked, 1 pass, 0 fail */
    double ref_seconds;           /* one-core time measured by verification, or -1 */
    int is_sequential;
} Report;

/* Re-solves on one core and compares. Quiet: the report prints the answer. */
static int ui_verify(const Tally *got, double *ref_seconds)
{
    Tally ref;
    double t0 = now_s();
    solve_one(puzzle, &ref);
    *ref_seconds = now_s() - t0;
    return got->solutions == ref.solutions && got->checksum == ref.checksum && got->nodes == ref.nodes;
}

/* One scorecard line: mark (0 good, 1 fair, 2 bad), title, plain explanation. */
static void ui_score(int mark, const char *title, const char *why)
{
    static const char *tag[3] = {"GOOD", "FAIR", "POOR"};
    static const char *sym_f[3] = {"✔", "~", "✘"};
    static const char *sym_p[3] = {"+", "~", "x"};
    const char *colour[3] = {UI_GREEN, UI_YELLOW, UI_RED};
    printf("  %s%s %-4s%s  %-20s %s\n", UI_C(colour[mark]), ui_fancy ? sym_f[mark] : sym_p[mark], tag[mark],
           UI_C(UI_RESET), title, why);
}

static void ui_report(const Report *r)
{
    ui_init();
    const Tally *t = r->t;
    const int solved = t->solutions > 0;
    const int answer_ok = solved && solution_ok(t->grid) && r->verified != 0;
    char line[200];

    /* ---- headline ---- */
    printf("\n");
    ui_box_edge(1);
    if (solved)
        snprintf(line, sizeof line, "%s%s SOLVED%s  %s solution%s found in %s", UI_C(UI_BOLD),
                 ui_fancy ? "✔" : "[OK]", UI_C(UI_RESET), ui_num(t->solutions), t->solutions == 1 ? "" : "s",
                 ui_secs(r->seconds));
    else
        snprintf(line, sizeof line, "%s%s NO SOLUTION%s  the search finished in %s", UI_C(UI_BOLD),
                 ui_fancy ? "✘" : "[X]", UI_C(UI_RESET), ui_secs(r->seconds));
    ui_box_line(line);
    snprintf(line, sizeof line, "%s%s, 1 core%s", UI_C(UI_DIM), r->model, UI_C(UI_RESET));
    if (!r->is_sequential)
        snprintf(line, sizeof line, "%s%s with %d %s%s", UI_C(UI_DIM), r->model, r->workers,
                 r->kind[0] == 'T' ? "threads" : "processes", UI_C(UI_RESET));
    ui_box_line(line);
    ui_box_edge(0);

    /* ---- the answer ---- */
    ui_section("Answer");
    ui_row("Solutions", "%llu", (unsigned long long)t->solutions);
    ui_row("Checksum", "%016llx", (unsigned long long)t->checksum);
    if (solved)
        ui_row("Solution check", "%s%s%s  every row, column and block holds 1 to %d once; clues kept",
               UI_C(solution_ok(t->grid) ? UI_GREEN : UI_RED), solution_ok(t->grid) ? "PASS" : "FAIL",
               UI_C(UI_RESET), N);
    if (r->verified >= 0)
        ui_row("Re-check (1 core)", "%s%s%s  same solutions, checksum and nodes as a one-core search",
               UI_C(r->verified ? UI_GREEN : UI_RED), r->verified ? "PASS" : "FAIL", UI_C(UI_RESET));

    /* ---- speed ---- */
    double rate = r->seconds > 0 ? (double)t->nodes / r->seconds : 0;
    ui_section("Speed");
    ui_row("Execution time", "%.6f s", r->seconds);
    ui_row("Nodes searched", "%llu", (unsigned long long)t->nodes);
    ui_row("Search speed", "%s nodes per second", ui_num((unsigned long long)rate));
    if (!r->is_sequential && r->workers > 0) {
        ui_row("Per worker", "%s nodes per second", ui_num((unsigned long long)(rate / r->workers)));
        ui_row("Task setup", "%.6f s  (%ld tasks, %.2f MB)", r->setup, r->ntasks, r->task_mb);
    }

    /* ---- teamwork (parallel only) ---- */
    double all_nodes = 0, busy_sum = 0, busy_max = 0, nodes_max = 0;
    int nw = r->count - r->first;
    if (!r->is_sequential && nw > 0) {
        for (int i = r->first; i < r->count; i++) {
            all_nodes += (double)r->nodes[i];
            busy_sum += r->busy[i];
            busy_max = r->busy[i] > busy_max ? r->busy[i] : busy_max;
            nodes_max = (double)r->nodes[i] > nodes_max ? (double)r->nodes[i] : nodes_max;
        }
        ui_section("Teamwork  (how the work was shared)");
        printf("  %s%-8s %-26s %7s %9s %8s%s\n", UI_C(UI_DIM), r->kind, "share of the search", "tasks", "busy",
               "share", UI_C(UI_RESET));
        for (int i = r->first; i < r->count; i++) {
            if (nw > 16 && i >= r->first + 8 && i < r->count - 4) {
                if (i == r->first + 8)
                    ui_note("... %d more %s ...", nw - 12, r->kind[0] == 'T' ? "threads" : "ranks");
                continue;
            }
            double share = all_nodes > 0 ? (double)r->nodes[i] / all_nodes : 0;
            printf("  %-8d ", i);
            ui_bar(nodes_max > 0 ? (double)r->nodes[i] / nodes_max : 0, 26);
            printf(" %7ld %8.3fs %7.1f%%\n", r->tasks[i], r->busy[i], 100 * share);
        }
        if (all_nodes > 0 && busy_sum > 0)
            printf("  Load imbalance (most / average): work %.3f, time %.3f\n", nodes_max * nw / all_nodes,
                   busy_max * nw / busy_sum);
    }

    /* ---- memory ---- */
    ui_section("Memory");
    if (r->mem_total > r->mem_each * 1.01)
        ui_row("Peak memory", "%.1f MB per process, %.1f MB all processes", r->mem_each, r->mem_total);
    else
        ui_row("Peak memory", "%.1f MB", r->mem_each);

    /* ---- scorecard ---- */
    double base = r->ref_seconds > 0 ? r->ref_seconds : ui_baseline_load();
    const int cores = ui_cores();
    ui_section("Scorecard  (did the program do well?)");
    ui_score(answer_ok ? 0 : 2, "Correct answer",
             answer_ok ? (r->verified == 1 ? "checked by an independent one-core search"
                                           : "the solution follows every Sudoku rule")
                       : (solved ? "the answer failed a check" : "this puzzle has no solution"));
    int worst = answer_ok ? 0 : 2, worst_note = 0;
    const int tiny = !r->is_sequential && r->seconds < 0.25;   /* too short to judge speed */
    if (tiny) {
        ui_note("  Speed not judged: the run took only %s, and starting up the workers", ui_secs(r->seconds));
        ui_note("  is a large part of that. Use more blank cells for a fair test.");
    }
    if (!tiny && !r->is_sequential && nw > 1 && all_nodes > 0 && busy_sum > 0) {
        double imb = busy_max * nw / busy_sum;
        snprintf(line, sizeof line, "busiest worker took %.0f%% of the average time", 100 * imb);
        int m = imb <= 1.15 ? 0 : imb <= 1.5 ? 1 : 2;
        ui_score(m, "Work shared evenly", line);
        worst = m > worst ? m : worst;
        int eff_workers = r->workers < cores ? r->workers : cores;
        double util = busy_sum / (eff_workers * r->seconds);
        snprintf(line, sizeof line, "workers were busy %.0f%% of the run", 100 * (util > 1 ? 1 : util));
        m = util >= 0.85 ? 0 : util >= 0.6 ? 1 : 2;
        ui_score(m, "Workers kept busy", line);
        worst = m > worst ? m : worst;
    }
    if (!tiny && !r->is_sequential && base > 0 && r->seconds > 0) {
        double sp = base / r->seconds;
        int eff_workers = r->workers < cores ? r->workers : cores;
        double eff = sp / eff_workers;
        snprintf(line, sizeof line, "%.2fx faster than 1 core (%s); efficiency %.0f%%", sp, ui_secs(base),
                 100 * eff);
        int m = eff >= 0.7 ? 0 : eff >= 0.4 ? 1 : 2;
        ui_score(m, "Speedup", line);
        worst = m > worst ? m : worst;
        if (r->workers > cores) {
            ui_note("  Note: %d workers share %d cores, so the best possible speedup is about %dx.", r->workers,
                    cores, cores);
            worst_note = 1;
        }
    } else if (!tiny && !r->is_sequential) {
        ui_note("  Speedup: no one-core time saved for this puzzle yet. Run ./sudoku_seq with the");
        ui_note("  same settings once, or add -C here, and this report will show the speedup.");
    }
    if (r->is_sequential) {
        ui_baseline_save(r->seconds);
        ui_note("  This is the one-core time (ts). It was saved to %s, so the OpenMP and", BASELINE_FILE);
        ui_note("  MPI programs can now show their speedup for this same puzzle.");
    }
    (void)worst_note;

    printf("\n  %sOverall:%s ", UI_C(UI_BOLD), UI_C(UI_RESET));
    if (!answer_ok)
        printf("%s%sPROBLEM%s - %s\n", UI_C(UI_RED), UI_C(UI_BOLD), UI_C(UI_RESET),
               solved ? "the answer did not pass its check." : "there is nothing to compare.");
    else if (tiny)
        printf("%s%sGOOD%s - correct answer; the run was too short to judge speed.\n", UI_C(UI_GREEN),
               UI_C(UI_BOLD), UI_C(UI_RESET));
    else if (r->is_sequential)
        printf("%s%sDONE%s - correct answer, base time recorded.\n", UI_C(UI_GREEN), UI_C(UI_BOLD),
               UI_C(UI_RESET));
    else if (worst == 0)
        printf("%s%sEXCELLENT%s - correct, well balanced and fast.\n", UI_C(UI_GREEN), UI_C(UI_BOLD),
               UI_C(UI_RESET));
    else if (worst == 1)
        printf("%s%sGOOD%s - correct; some room to be faster or more balanced.\n", UI_C(UI_YELLOW),
               UI_C(UI_BOLD), UI_C(UI_RESET));
    else
        printf("%s%sSLOW%s - correct, but the workers were not used well (see POOR above).\n", UI_C(UI_YELLOW),
               UI_C(UI_BOLD), UI_C(UI_RESET));
    fflush(stdout);
}

#endif
