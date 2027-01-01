# Builds the labs and the cluster check. The Sudoku programs have their own folders and targets.
# Mac (Homebrew):  make OMPCC=gcc-16      Linux / Raspberry Pi:  make
CC     ?= cc
OMPCC  ?= gcc
MPICC  ?= mpicc
CFLAGS ?= -O3 -std=gnu11 -w

MPI_SRC := $(wildcard labs/lab1-*/*.c labs/lab2-*/*.c) cluster-check/cluster_check.c
OMP_SRC := $(wildcard labs/lab6-*/*.c labs/lab7-*/*.c)
SUDOKU  := sudoku-9x9 sudoku-100x100

all: labs sudoku
labs: $(MPI_SRC:.c=.out) $(OMP_SRC:.c=.out)
sudoku: $(foreach d,$(SUDOKU),$(d)/sudoku_seq $(d)/sudoku_omp $(d)/sudoku_mpi)

$(MPI_SRC:.c=.out): %.out: %.c
	$(MPICC) $(CFLAGS) -o $@ $< -lm
$(OMP_SRC:.c=.out): %.out: %.c
	$(OMPCC) $(CFLAGS) -fopenmp -o $@ $< -lm
%/sudoku_seq: %/sudoku_seq.c
	$(CC) $(CFLAGS) -o $@ $< -lm
%/sudoku_omp: %/sudoku_omp.c
	$(OMPCC) $(CFLAGS) -fopenmp -o $@ $< -lm
%/sudoku_mpi: %/sudoku_mpi.c
	$(MPICC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f $(MPI_SRC:.c=.out) $(OMP_SRC:.c=.out) $(foreach d,$(SUDOKU),$(d)/sudoku_seq $(d)/sudoku_omp $(d)/sudoku_mpi)

.PHONY: all labs sudoku clean
