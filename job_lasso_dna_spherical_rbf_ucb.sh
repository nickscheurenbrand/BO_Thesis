#!/bin/bash
#PBS -l select=1:ncpus=4:mem=32gb:ngpus=1
#PBS -l walltime=24:00:00
#PBS -N boundary_lasso_dna_spherical_rbf_ucb

module load Python/3.12.3-GCCcore-13.3.0

source $HOME/Experiments/boundaryExperiments/linear-bo/.venv/bin/activate

cd $HOME/Experiments/boundaryExperiments/linear-bo/

mkdir -p logs
# -u: unbuffered so logs stream live; tee to a per-job file you can `tail -f`.
python -u scripts/boundary_lasso_dna_spherical_rbf_ucb.py 2>&1 | tee "logs/boundary_lasso_dna_spherical_rbf_ucb.${PBS_JOBID}.log"
