/*
 * progress.h - live progress bar for the Sudoku programs (sequential, OpenMP, MPI).
 * Include it AFTER sudoku100.h (it uses now_s()), and before mpi.h is not needed:
 * the MPI part switches on by itself when mpi.h is already included.
 *
 * What the user sees (two lines that redraw in place):
 *   Progress [██████████░░░░░░░░░░░░░░░░░░░░]  34%  tasks 680/2000  elapsed 0:12  ETA ~0:23
 *   Live     solutions 1,204   nodes 2.41G (201M/s)   workers 4
 *
 * How it works (kept small so it does not slow the search):
 *   - The work is a list of tasks. A worker adds 1 to a counter after each task.
 *   - The node and solution counts are read straight from each worker's own Tally
 *     (a plain read, no lock, no atomic add in the search loop).
 *   - Sequential and OpenMP: a small helper thread redraws every 0.1 s.
 *   - MPI: workers send 4 numbers to rank 0 at most every 0.25 s; rank 0 draws.
 *     No helper thread, so MPI stays single-threaded.
 *
 * Where it draws: on the screen if stdout is a terminal, otherwise on /dev/tty
 * (this is what makes it work under mpirun, which pipes stdout). If there is no
 * terminal at all, or the environment variable SUDOKU_PROGRESS=0 is set (the
 * timing scripts do this), nothing is drawn and nothing is sent.
 *
 * The ETA is a guess from the share of tasks finished. Tasks differ in size, so
 * it can jump around. It is marked with "~".
 */
#ifndef PROGRESS_H
#define PROGRESS_H

#include <pthread.h>

#define PROG_MAX 1024   /* most workers shown (threads or MPI ranks) */
#define PROG_TAG 3      /* MPI tag for progress messages (1 and 2 are used by the manager) */

typedef struct {
    FILE *out;                       /* where to draw; NULL on ranks that do not draw */
    int on;                          /* 1 = progress is active (same on every MPI rank) */
    int workers, drawn;
    long total, done;                /* tasks to do, tasks finished here */
    double start, last_draw, last_send;
    uint64_t base_nodes, base_sols;  /* found while splitting the search tree */
    uint64_t *nodes_p[PROG_MAX], *sols_p[PROG_MAX];   /* live counters of local workers */
    uint64_t r_nodes[PROG_MAX], r_sols[PROG_MAX];     /* last report of each MPI rank */
    long r_done[PROG_MAX];
    int finals;                      /* MPI ranks that sent their last report */
    pthread_t thread;
    int threaded;
    volatile int stop;
} ProgState;

static ProgState P;

/* ---- small helpers ---- */

static void prog_human(char *buf, size_t n, double v)
{
    if (v >= 1e9) snprintf(buf, n, "%.2fG", v / 1e9);
    else if (v >= 1e6) snprintf(buf, n, "%.2fM", v / 1e6);
    else if (v >= 1e3) snprintf(buf, n, "%.1fK", v / 1e3);
    else snprintf(buf, n, "%.0f", v);
}

static void prog_clock(char *buf, size_t n, double s)
{
    long t = s > 0 ? (long)(s < 3.5e8 ? s + 0.5 : 3.5e8) : 0;
    if (t >= 3600) snprintf(buf, n, "%ld:%02ld:%02ld", t / 3600, t / 60 % 60, t % 60);
    else snprintf(buf, n, "%ld:%02ld", t / 60, t % 60);
}

static void prog_comma(char *buf, size_t n, uint64_t v)
{
    char raw[32];
    snprintf(raw, sizeof raw, "%llu", (unsigned long long)v);
    size_t len = strlen(raw), o = 0;
    for (size_t i = 0; i < len && o + 2 < n; i++) {
        if (i && (len - i) % 3 == 0)
            buf[o++] = ',';
        buf[o++] = raw[i];
    }
    buf[o] = 0;
}

/* Adds up the work of every worker (local counters plus MPI reports). */
static void prog_totals(long *done, uint64_t *nodes, uint64_t *sols)
{
    *done = __atomic_load_n(&P.done, __ATOMIC_RELAXED);
    *nodes = P.base_nodes;
    *sols = P.base_sols;
    for (int i = 0; i < P.workers; i++) {
        uint64_t *np = __atomic_load_n(&P.nodes_p[i], __ATOMIC_ACQUIRE);
        uint64_t *sp = __atomic_load_n(&P.sols_p[i], __ATOMIC_ACQUIRE);
        if (np) *nodes += __atomic_load_n(np, __ATOMIC_RELAXED);
        if (sp) *sols += __atomic_load_n(sp, __ATOMIC_RELAXED);
        *done += P.r_done[i];
        *nodes += P.r_nodes[i];
        *sols += P.r_sols[i];
    }
}

/* ---- drawing ---- */

static void prog_draw(int final)
{
    if (!P.out)
        return;
    long done;
    uint64_t nodes, sols;
    prog_totals(&done, &nodes, &sols);
    if (done > P.total || final)
        done = P.total;
    const double now = now_s(), el = now - P.start;
    const double frac = P.total ? (double)done / (double)P.total : 1.0;
    const int width = 30, fill = (int)(frac * width + 0.5);
    static const char *spin[] = {"|", "/", "-", "\\"};

    char bar[3 * 30 + 1] = "", elt[40], eta[48], hn[40], hr[48], sc[48];
    for (int i = 0; i < width; i++)
        strcat(bar, i < fill ? "\xE2\x96\x88" : "\xE2\x96\x91");
    prog_clock(elt, sizeof elt, el);
    if (final) snprintf(eta, sizeof eta, "done");
    else if (done > 0 && frac < 1.0) {
        char t[40];
        prog_clock(t, sizeof t, el * (1.0 - frac) / frac);
        snprintf(eta, sizeof eta, "~%s", t);
    } else snprintf(eta, sizeof eta, "...");
    prog_human(hn, sizeof hn, (double)nodes);
    char hrate[40];
    prog_human(hrate, sizeof hrate, el > 0 ? (double)nodes / el : 0);
    snprintf(hr, sizeof hr, "%s/s", hrate);
    prog_comma(sc, sizeof sc, sols);

    if (P.drawn)
        fputs("\r\033[1A", P.out);
    fprintf(P.out, "\r\033[K %s Progress [%s] %3.0f%%  tasks %ld/%ld  elapsed %s  ETA %s\n",
            final ? "*" : spin[(long)(el * 10) & 3], bar, frac * 100.0, done, P.total, elt, eta);
    fprintf(P.out, "\r\033[K   Live     solutions %s   nodes %s (%s)   workers %d", sc, hn, hr, P.workers);
    fflush(P.out);
    P.drawn = 1;
    P.last_draw = now;
}

static void *prog_thread(void *arg)
{
    (void)arg;
    while (!P.stop) {
        prog_draw(0);
        struct timespec ts = {0, 100 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    return NULL;
}

/* ---- life cycle ---- */

/* Decides if progress is shown. Call on the rank that draws (rank 0). */
static int prog_open(void)
{
    const char *env = getenv("SUDOKU_PROGRESS");
    P.out = NULL;
    P.on = 0;
    if (env && env[0] == '0')
        return 0;
    if (isatty(1))
        P.out = stdout;
    else
        P.out = fopen("/dev/tty", "w");
    P.on = P.out != NULL;
    return P.on;
}

/* Starts the bar. total = number of tasks; base_* = work done while splitting.
 * threaded = 1 starts the helper thread (sequential and OpenMP). */
static void prog_begin(long total, int workers, const Tally *base, int threaded)
{
    P.total = total;
    P.workers = workers < PROG_MAX ? workers : PROG_MAX;
    P.base_nodes = base ? base->nodes : 0;
    P.base_sols = base ? base->solutions : 0;
    P.start = now_s();
    P.done = 0;
    P.drawn = 0;
    P.stop = 0;
    if (!P.out)
        return;
    fputs("\033[?25l", P.out);          /* hide the cursor while the bar moves */
    prog_draw(0);
    if (threaded && pthread_create(&P.thread, NULL, prog_thread, NULL) == 0)
        P.threaded = 1;
}

/* A worker tells the bar where its live counters are (the Tally's fields). */
static void prog_slot(int id, uint64_t *nodes, uint64_t *sols)
{
    if (!P.on || id < 0 || id >= PROG_MAX)
        return;
    __atomic_store_n(&P.sols_p[id], sols, __ATOMIC_RELEASE);
    __atomic_store_n(&P.nodes_p[id], nodes, __ATOMIC_RELEASE);
}

static void prog_task_done(void)
{
    if (P.on)
        __atomic_add_fetch(&P.done, 1, __ATOMIC_RELAXED);
}

/* Stops the helper thread and draws the finished bar. Every worker's counters
 * must still be alive and final when this is called. */
static void prog_end(void)
{
    if (!P.out)
        return;
    if (P.threaded) {
        P.stop = 1;
        pthread_join(P.thread, NULL);
        P.threaded = 0;
    }
    prog_draw(1);
    fputs("\n\033[?25h", P.out);
    fflush(P.out);
    if (P.out != stdout)
        fclose(P.out);
    P.out = NULL;
    P.drawn = 0;
}

/* ---- MPI part ---- */

#ifdef MPI_VERSION

/* Rank 0 decides; every rank learns it. Call after MPI_Init, before the work. */
static void prog_mpi_open(int rank)
{
    int on = 0;
    if (rank == 0)
        on = prog_open();
    MPI_Bcast(&on, 1, MPI_INT, 0, MPI_COMM_WORLD);
    P.on = on;
}

/* Rank 0: takes in every waiting report, then redraws if 0.1 s has passed. */
static void prog_mpi_pump(void)
{
    if (!P.on)
        return;
    for (;;) {
        int flag = 0;
        MPI_Status st;
        MPI_Iprobe(MPI_ANY_SOURCE, PROG_TAG, MPI_COMM_WORLD, &flag, &st);
        if (!flag)
            break;
        uint64_t m[4];
        MPI_Recv(m, 4, MPI_UINT64_T, st.MPI_SOURCE, PROG_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        const int r = st.MPI_SOURCE;
        if (r < PROG_MAX) {
            P.r_done[r] = (long)m[0];
            P.r_nodes[r] = m[1];
            P.r_sols[r] = m[2];
        }
        if (m[3])
            P.finals++;
    }
    if (P.out && now_s() - P.last_draw >= 0.1)
        prog_draw(0);
}

/* After each task (or chunk). Rank 0 updates its own count and draws; the other
 * ranks send a report to rank 0 at most every 0.25 s, or at once if last = 1. */
static void prog_mpi_step(int rank, long done, const Tally *t, int last)
{
    if (!P.on)
        return;
    if (rank == 0) {
        __atomic_store_n(&P.done, done, __ATOMIC_RELAXED);
        prog_mpi_pump();
        return;
    }
    const double now = now_s();
    if (!last && now - P.last_send < 0.25)
        return;
    P.last_send = now;
    uint64_t m[4] = {(uint64_t)done, t->nodes, t->solutions, (uint64_t)last};
    MPI_Send(m, 4, MPI_UINT64_T, 0, PROG_TAG, MPI_COMM_WORLD);
}

/* Rank 0, when its own work is over: waits for the last report of every other
 * rank (so no message is left over) while the bar keeps moving. */
static void prog_mpi_finish(int size)
{
    if (!P.on)
        return;
    while (P.finals < size - 1) {
        prog_mpi_pump();
        struct timespec ts = {0, 1000 * 1000};
        nanosleep(&ts, NULL);
    }
}

#endif /* MPI_VERSION */

#endif
