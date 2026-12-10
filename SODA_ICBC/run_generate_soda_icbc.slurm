#!/bin/bash
#SBATCH --job-name=soda_icbc
#SBATCH --partition=bight
#SBATCH --qos=bight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=soda_icbc_%j.out
#SBATCH --error=soda_icbc_%j.err

# Regenerate MOM6 IC and the four OBC files (001 S, 002 N, 003 W, 004 E)
# from SODA3.15.2. Settings are in soda_icbc_config.json.
# Submit from this directory with: sbatch run_generate_soda_icbc.slurm
# NOTE: overwrites the files in MOM6_SODA/ (output_dir in the config).

set -euo pipefail

WORKDIR=/user/yang.yu/Clark/application/MOM6/SODA_ICBC
cd "$WORKDIR"

# Python env that has xarray, netCDF4 and scipy (the last run used py39).
# conda activate hooks (e.g. ncl-activate.sh) use unset variables, so
# relax "set -u" while activating.
set +u
source /user/yang.yu/opt/miniconda3/etc/profile.d/conda.sh
conda activate py39
set -u

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export HDF5_USE_FILE_LOCKING=FALSE

echo "Job $SLURM_JOB_ID on $(hostname) started $(date)"
echo "Python: $(which python)"

python generate_soda_icbc.py

echo "Finished $(date)"
ls -l MOM6_SODA/
