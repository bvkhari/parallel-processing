#!/bin/sh
# demo.sh - the demonstration, step by step. Press Enter to move to the next step.
# On Linux / Raspberry Pi use CC_OMP=gcc ./demo.sh
CC_OMP=${CC_OMP:-gcc-16}
set -x
cc -O3 -std=gnu11 -w -o sudoku_seq sudoku_seq.c -lm
$CC_OMP -O3 -std=gnu11 -w -fopenmp -o sudoku_omp sudoku_omp.c -lm
mpicc -O3 -std=gnu11 -w -o sudoku_mpi sudoku_mpi.c -lm
set +x
step() { printf '\n>>> %s  (press Enter)' "$1"; read -r _; }
step "1. Program asks for a picture of a Sudoku (type samples/sudoku_100.png; then try: show 45, set 1 2 14, solve)"
./sudoku_seq
step "2. Read the picture, cut it into blocks and cells, solve with 10 threads"
./sudoku_omp -y -t 10 -i samples/sudoku_100.png -o segmented.bmp
step "3. MPI with 4 processes, checked against one core"
mpirun -np 4 ./sudoku_mpi -y -n 100 -i samples/sudoku_100.png -C
step "4. MPI with 10 processes"
mpirun -np 10 ./sudoku_mpi -y -n 100 -i samples/sudoku_100.png
step "5. 13 processes on 12 slots (error)"
mpirun --host localhost:12 -np 13 ./sudoku_mpi -y -n 100 -i samples/sudoku_100.png
step "6. 4097 threads (crash)"
./sudoku_omp -y -n 100 -i samples/sudoku_100.png -t 4097
