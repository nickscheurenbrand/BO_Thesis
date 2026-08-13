#!/bin/bash
#PBS -l select=1:ncpus=4:mem=32gb:ngpus=1
#PBS -l walltime=20:00:00
#PBS -N boundary_analysis_acqisition

module load Python/3.12.3-GCCcore-13.3.0

source $HOME/Experiments/boundaryExperiments/linear-bo/.venv/bin/activate

cd $HOME/Experiments/boundaryExperiments/linear-bo/

jupyter nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout=-1 \
    --inplace \
    notebooks/boundary_analysis_acq_decomposition.ipynb
