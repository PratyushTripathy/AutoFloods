#!/bin/bash
#SBATCH --job-name=af_meanstd_bihar318
#SBATCH --partition=emlab_nodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=./scripts/logs/260817_meanstd_bihar318_%j.out
#SBATCH --error=./scripts/logs/260817_meanstd_bihar318_%j.err

cd ./scripts
mamba run -n autofloods python 260817_MeanStdFloodMap_Bihar318.py
