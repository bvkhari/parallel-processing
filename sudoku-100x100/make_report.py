"""Builds the graphs and Sudoku_amendments_report.docx from results.csv and logs/."""
import csv
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt

rows = list(csv.DictReader(open("results.csv")))


def med(study, program, workers, schedule="dynamic", blanks=2770, key="time_s"):
    v = [float(r[key]) for r in rows
         if r["study"] == study and r["program"] == program and int(r["workers"]) == workers
         and r["schedule"] == ("none" if program == "seq" else schedule) and int(r["blanks"]) == blanks]
    return st.median(v)


P = [1, 2, 4, 8, 10, 12, 13, 16, 24, 32, 64]
ts = med("scaling", "seq", 1)
omp = [med("scaling", "omp", p) for p in P]
mpi = [med("scaling", "mpi", p) for p in P]

for name, label, ya, yb, line in [
        ("fig_time.png", "Execution time (s)", omp, mpi, None),
        ("fig_speedup.png", "Speedup (ts / tp)", [ts / t for t in omp], [ts / t for t in mpi], True)]:
    plt.figure(figsize=(7, 4))
    x = range(len(P))
    plt.plot(x, ya, "o-", label="OpenMP threads")
    plt.plot(x, yb, "s-", label="MPI processes")
    if line:
        plt.plot(x[:5], P[:5], "k--", label="linear")
    plt.xticks(x, P)
    plt.axvline(4, color="grey", linestyle=":")
    plt.xlabel("Threads or processes (dotted line = 10 cores of the test computer)")
    plt.ylabel(label)
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig("images/" + name, dpi=200)
    plt.close()

d = Document()
d.styles["Normal"].font.name = "Calibri"
d.styles["Normal"].font.size = Pt(11)
H = d.add_heading
T = d.add_paragraph


def bullets(items):
    for i in items:
        d.add_paragraph(i, style="List Bullet")


def table(head, body):
    t = d.add_table(rows=1, cols=len(head), style="Light Grid Accent 1")
    for i, h in enumerate(head):
        t.rows[0].cells[i].text = h
    for row in body:
        for c, v in zip(t.add_row().cells, row):
            c.text = str(v)
    T("")


def output(path, start=None, lines=40):
    text = open(path).read().replace("\r", "").split("\n")
    if start:
        text = text[next(i for i, l in enumerate(text) if start in l):]
    p = d.add_paragraph()
    r = p.add_run("\n".join(text[:lines]).strip())
    r.font.name = "Courier New"
    r.font.size = Pt(8)


def figure(path, caption, width=6.0):
    d.add_picture(path, width=Inches(width))
    T(caption).italic = True


H("Parallel Sudoku Solver: Project Amendments", 0)
T("TMS4013 Parallel Processing. Due 30 December 2026, 5:00 PM.")
T("All times in this report were measured on one Apple Mac with 10 cores (4 fast and 6 slower), "
  "not on the Raspberry Pi cluster. Text in the small fixed-width font is program output saved from "
  "the terminal.")

H("1. What changed", 1)
table(["Amendment", "What was done"], [
    ["Use a 100×100 puzzle only", "New programs for a 100×100 grid (10×10 blocks, numbers 1 to 100)"],
    ["Program talks with the user", "Questions and commands in the terminal"],
    ["Bigger task for execution time", "2,770 blank cells, about 23 s on one core"],
    ["Time recorded as 0", "Cause found and fixed (section 4)"],
    ["More than 12 processors", "Tested up to 512 processes and 4,097 threads (section 7)"],
    ["System crashes", "Causes tested and listed (section 7)"],
    ["Image segmentation", "A picture of the puzzle is cut into 100 blocks and 10,000 cells"],
    ["Task distribution table", "Appendix A and B"]])

H("2. The problem and the method", 1)
T("Each row, column and 10×10 block must contain the numbers 1 to 100 once. The program counts every "
  "solution of the puzzle, so the amount of work is the same for any number of processors. It uses "
  "backtracking: it picks the blank cell with the fewest possible numbers, tries each number, and goes "
  "back when a cell has no possible number. The puzzle is made from a random seed, so it can be made again.")
T("For the parallel programs, the search tree is opened level by level until there are at least 2,000 "
  "branches. Each branch is one task. OpenMP threads share the task list. In MPI, every process builds "
  "the same list and rank 0 gives out task numbers when a worker asks (dynamic schedule).")
T("Speedup S(p) = ts / tp and efficiency E = S(p) / p, where ts is the one-core time and tp is the time "
  "with p processors.")

H("3. Interaction with the user", 1)
T("The program asks for the puzzle source, the number of blank cells, the seed and the number of threads. "
  "The user can then look at any block, change a cell, save the puzzle or solve it. A number that breaks "
  "the Sudoku rules is refused.")
output("logs/interaction.txt", "=== 100x100", 16)
output("logs/interaction.txt", "> ", 40)

H("4. Why the time was recorded as 0", 1)
T("The old programs solved a 9×9 puzzle. The search had only 189 nodes and finished in less than "
  "0.00005 seconds. The times were printed with 3 or 4 decimal places, so they showed as 0.000 or "
  "0.0000. We ran the old programs again and saw the same result. It was not a fault in the clock.")
T("Fix: the 100×100 puzzle has 42,622,009 nodes and takes seconds, and times are now printed with "
  "6 decimal places.")

H("5. Image segmentation", 1)
T("The program loads a picture, turns it into black and white, and finds the 101 horizontal and 101 "
  "vertical grid lines. The lines give 100 blocks and 10,000 cells. The digits in each cell are separated "
  "and matched with the digit shapes. A test reads all 10,000 cells back correctly. It works for straight, "
  "clean computer pictures. It does not correct the angle of a photo from a camera.")
figure("images/segmented.png", "Figure 1. Segmented puzzle. Each block has its own colour and blank cells are lighter.", 5.5)
figure("images/segmented_zoom.png", "Figure 2. Close view of nine blocks.", 5.0)

H("6. Performance", 1)
T("Each time is the middle value (median) of 3 runs. One-core sequential time: %.2f s. All runs found "
  "221,184 solutions with the same checksum." % ts)
table(["p", "OpenMP time (s)", "S", "E", "MPI time (s)", "S", "E"],
      [[p, "%.2f" % a, "%.2f" % (ts / a), "%.2f" % (ts / a / p), "%.2f" % b, "%.2f" % (ts / b),
        "%.2f" % (ts / b / p)] for p, a, b in zip(P, omp, mpi)])
figure("images/fig_time.png", "Figure 3. Execution time.")
figure("images/fig_speedup.png", "Figure 4. Speedup.")
bullets([
    "OpenMP is fastest at 10 threads, which is the number of cores. More threads do not help.",
    "MPI with 2 processes is slower than 1 process, because rank 0 only gives out tasks and there is "
    "only 1 worker.",
    "MPI is fastest near 12 to 16 processes, then slowly gets worse.",
    "Speedup stays far below linear. Six of the 10 cores are slower cores."])
H("Schedules (load balance)", 2)
table(["Schedule", "OpenMP 4", "OpenMP 10", "MPI 4", "MPI 10"],
      [[s] + ["%.2f s" % med("schedule", g, p, s) for g, p in (("omp", 4), ("omp", 10), ("mpi", 4), ("mpi", 10))]
       for s in ("block", "cyclic", "dynamic")])
T("Dynamic is the best, because the tasks have very different sizes. Block is the worst.")
H("Task size", 2)
table(["Blank cells", "Sequential (s)", "OpenMP 8 threads (s)"],
      [[b, "%.2f" % med("size", "seq", 1, blanks=b), "%.2f" % med("size", "omp", 8, blanks=b)]
       for b in (2740, 2750, 2760)] + [[2770, "%.2f" % ts, "%.2f" % med("scaling", "omp", 8)]])
T("With the same seed, all four puzzles have the same 221,184 solutions. More blank cells mean a much "
  "longer search. A small puzzle gains less from parallel work.")
H("Memory and number of tasks (10 threads)", 2)
table(["Tasks", "Time (s)", "Task setup (s)", "Task list (MB)", "Peak memory (MB)"],
      [[2000, 5.13, 0.05, 2.7, 16], [20000, 5.99, 0.87, 31.6, 49], [100000, 10.04, 5.81, 167.9, 211]])
T("More tasks need more memory and more setup time, so 2,000 tasks is a good choice.")

H("7. Breaking point and crashes", 1)
table(["Test", "Result"], [
    ["13 MPI processes when only 12 slots are given", "Does not start: \"not enough slots\""],
    ["16 to 384 MPI processes (--oversubscribe)", "Finishes, but slower as processes increase"],
    ["512 MPI processes", "Did not finish in 5 minutes, so we stopped it"],
    ["4,096 threads", "Finishes"],
    ["4,097 threads", "Crashes: \"Thread creation failed\""],
    ["2,800 blank cells, 10 threads", "No crash, but no answer in 120 s"]])
T("The 12-slot test was made on the Mac with a limit of 12, to copy a cluster of 3 computers with 4 cores.")
output("logs/break_slots.txt", lines=8)
output("logs/break_omp4097.txt", "libgomp", 2)
T("MPI test with a small puzzle (seed 1), so that the cost of many processes is clear:")
table(["Processes", "Time (s)", "Memory, all processes (MB)"],
      [[16, 0.93, 460], [64, 3.68, 1893], [128, 7.54, 3859], [256, 15.33, 7422], [384, 22.45, 8581]])
T("Conclusion: the crashes and hangs come from too many processors (processes or threads). Each MPI "
  "process needs its own memory, about 25 to 35 MB here. A bigger puzzle does not crash the program, but the "
  "time grows very fast. The limits on the Raspberry Pi cluster will be lower and must be measured there.")

H("8. Verification", 1)
T("The built-in tests pass: a full grid has 1 solution, a repeated number is refused, task splitting keeps "
  "the same solutions and checksum, and picture reading is correct. A check mode compares the parallel "
  "result with the one-core result (solutions, checksum and nodes). It passed for OpenMP and MPI.")
output("logs/run_mpi10.txt", "--- MPI", 30)

H("9. Demonstration steps", 1)
for s in ["Run the sequential program and answer the questions.",
          "Show a block, try a wrong number, then type solve.",
          "Read the puzzle from a picture and show the segmented picture.",
          "Run OpenMP and MPI with 1, 4 and 10 processors and compare the times.",
          "Ask for 13 MPI processes on 12 slots, then 4,097 threads, to show the errors."]:
    d.add_paragraph(s, style="List Number")

H("10. Conclusion", 1)
T("The solver now works on a 100×100 puzzle, talks with the user, reads a puzzle from a picture and "
  "records real times. On the test computer OpenMP reached a speedup of %.2f and MPI %.2f. The dynamic "
  "schedule gave the best load balance." % (ts / min(omp), ts / min(mpi)))
H("Reference", 1)
T("S. Barrett, stb_image v2.30 (public domain), https://github.com/nothings/stb. Used to open picture files.")

H("Appendix A. Task distribution between processes", 1)
T("MPI, 10 processes, dynamic schedule. Rank 0 is the manager.")
log = open("logs/run_mpi10.txt").read().split("\n")
i = next(k for k, l in enumerate(log) if l.startswith("Rank "))
table(["Rank", "Tasks", "Nodes", "Busy time (s)", "Share"], [l.split() for l in log[i + 1:i + 10]])
d.save("Sudoku_amendments_report.docx")
print("ts", ts, "best omp", ts / min(omp), "best mpi", ts / min(mpi))
