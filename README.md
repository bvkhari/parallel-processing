# Parallel Processing

> **University coursework.** These are my labs, assignments and group project for **TMS4013 Parallel Processing** at Universiti Malaysia Sarawak (UNIMAS), Semester 1, 2026/2027. They are shared for reference. If you are taking this course, please do not submit them as your own work.

C programs using MPI, OpenMP and CUDA, ending with a parallel Sudoku solver for a Raspberry Pi cluster.

## Contents

| Folder | What it is |
| --- | --- |
| [`sudoku-100x100/`](sudoku-100x100) | Group project, final version. Reads an N×N Sudoku (4×4 to 100×100) from a picture and counts every solution. Sequential, OpenMP and MPI programs. |
| [`sudoku-9x9/`](sudoku-9x9) | Group project, first version, for 9×9 puzzles. |
| [`cluster-check/`](cluster-check) | Checks that an MPI cluster works: nodes, ring, messages and compute. |
| [`labs/`](labs) | Lab 1 (MPI basics), Lab 2 (MPI communication), Lab 6 (OpenMP hello), Lab 7 (Pi with OpenMP). |
| [`reports/`](reports) | Reports for Assignments 3 to 5 and Labs 6 to 8, and the project slides. |

The source code for Assignments 3 to 5 and Lab 8 (CUDA) is not included as separate files. Only their reports are here.

## Results

Measured on an Apple M4 with 10 cores (4 performance, 6 efficiency). Details are in the reports.

| Work | Result |
| --- | --- |
| Assignment 3: Pi by numerical integration (MPI) | 4.98× speedup with 10 processes, n = 10⁹ |
| Assignment 4: matrix multiplication (OpenMP) | 4.42× speedup with 16 threads, N = 590 |
| Assignment 5: heat distribution (OpenMP) | 2.77× speedup with 4 threads, N = 1000 |

![Sudoku 100x100 speedup](sudoku-100x100/images/fig_speedup.png)

## Build

You need a C compiler with OpenMP, and Open MPI.

```bash
# Linux / Raspberry Pi
sudo apt install build-essential openmpi-bin libopenmpi-dev
make

# Mac
brew install gcc open-mpi
make OMPCC=gcc-16
```

## Run

```bash
cd sudoku-100x100
./sudoku_omp -y -n 100 -i samples/sudoku_100.png -t 8
mpirun -np 4 ./sudoku_mpi -y -n 25 -i samples/sudoku_25.png -C   # -C checks against one core
./sudoku_seq                                                     # asks for input
```

```bash
cd sudoku-9x9
./sudoku_seq -S                  # built-in tests
./sudoku_seq sudoku_puzzle.jpg   # read a puzzle from a picture
```

Lab programs are built next to their source as `.out` files, for example `mpirun -np 4 labs/lab1-mpi-basics/MPIHello.out`.

## Credits

- The Sudoku solver was a group project.
- Some lab programs are based on starter code from the course. `reduce.c` is by Wes Kendall ([mpitutorial.com](https://www.mpitutorial.com)). `mpi_scatter.c` and `mpi_vector.c` are by Blaise Barney.
- `stb_image.h` is by Sean Barrett ([nothings/stb](https://github.com/nothings/stb), public domain).

Groupmates' names and matric numbers, signatures and team photos were removed from the reports and slides.
