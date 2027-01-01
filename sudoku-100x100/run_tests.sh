#!/bin/sh
# run_tests.sh - timing tests for the 100x100 Sudoku programs. Adds lines to results.csv.
export SUDOKU_PROGRESS=0   # no live bar while timing

# Usage: ./run_tests.sh seq | omp | mpi | sched | size      RUNS=3 by default
# Pi cluster: MPIRUN="mpirun --host node1:4,node2:4,node3:4 --map-by node" ./run_tests.sh mpi
MPIRUN=${MPIRUN:-mpirun}
RUNS=${RUNS:-3}
CSV=results.csv
export NO_COLOR=1   # plain text, so the numbers can be read from the output
[ -f $CSV ] || echo "study,program,workers,schedule,picture,run,time_s,solutions,checksum,imbalance_work" > $CSV

one() {  # study program workers schedule blanks run
    case $2 in
    seq) out=$(./sudoku_seq -y -n 100 -i samples/$5.png) ;;
    omp) out=$(./sudoku_omp -y -n 100 -i samples/$5.png -t $3 -d $4) ;;
    mpi) out=$($MPIRUN --oversubscribe -np $3 ./sudoku_mpi -y -n 100 -i samples/$5.png -d $4) ;;
    esac
    t=$(echo "$out" | awk -F': *' '/Execution time/{print $2+0}')
    s=$(echo "$out" | awk -F': *' '/^ *Solutions *:/{print $2}')
    c=$(echo "$out" | awk -F': *' '/^ *Checksum *:/{print $2}')
    w=$(echo "$out" | awk '/Load imbalance \(most/{sub(",","",$7); print $7}')
    echo "$1,$2,$3,$4,$5,$6,$t,$s,$c,$w" | tee -a $CSV
}

r=1
while [ $r -le $RUNS ]; do
    case $1 in
    seq) one scaling seq 1 none sudoku_100 $r ;;
    omp) for p in 1 2 4 8 10 12 13 16 24 32 64; do one scaling omp $p dynamic sudoku_100 $r; done ;;
    mpi) for p in 1 2 4 8 10 12 13 16 24 32 64; do one scaling mpi $p dynamic sudoku_100 $r; done ;;
    sched) for d in block cyclic dynamic; do one schedule omp 4 $d sudoku_100 $r; one schedule mpi 4 $d sudoku_100 $r
               one schedule omp 10 $d sudoku_100 $r; one schedule mpi 10 $d sudoku_100 $r; done ;;
    size) for b in sudoku_100_b2740 sudoku_100_b2750 sudoku_100_b2760; do one size seq 1 none $b $r; one size omp 8 dynamic $b $r; done ;;
    esac
    r=$((r + 1))
done
