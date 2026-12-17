#!/bin/bash
set -eo pipefail
base=${1:?absolute work root}
rev=${2:?commit}
[[ "$base" =~ ^/[a-zA-Z0-9_./-]+$ && "$rev" =~ ^[0-9a-f]{40}$ ]]
code=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$base/slurm_scripts" "$base/slurm_logs"
script=$(mktemp "$base/slurm_scripts/s2_fit_42.XXXXXX.slurm")
{
printf '%s\n' '#!/bin/bash'
LC_ALL=C sed -e $'s/\xC2\xA0/ /g; s/\r$//' -e "s|@BASE@|$base|g" <<'SLURM'
#SBATCH --job-name=s2_fit_42
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=cpu6348
#SBATCH --qos=32cores
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --chdir=@BASE@/multimodal-sentiment-gain
#SBATCH --output=@BASE@/slurm_logs/%x_%j.out
#SBATCH --error=@BASE@/slurm_logs/%x_%j.err
set -eo pipefail
repo="$PWD"
cd "$1"
export S2_COMMIT="$2"
test "$(git rev-parse HEAD)" = "$S2_COMMIT"
git diff --quiet HEAD --
test -z "$(git status --porcelain)"
printf 'code=%s commit=%s\n' "$PWD" "$S2_COMMIT"
module load anaconda3
source activate @BASE@/.conda/env/msa
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$repo/runs/s2-fit-$SLURM_JOB_ID"
python -u -m scripts.s2_fit "$repo/runs/s2-export-3342210" "$out"
cd "$out"
sha256sum -c SHA256SUMS
cat lock.json run.json
tar -czf "s2-fit-$SLURM_JOB_ID.tar.gz" folds.csv oof.npz lock.json lock.sha256 run.json *.pt SHA256SUMS
printf 'S2_FIT_PACKAGE_OK %s\n' "$out/s2-fit-$SLURM_JOB_ID.tar.gz"
SLURM
} > "$script"
bash -n "$script"
job=$(sbatch --parsable "$script" "$code" "$rev")
printf 'Job ID: %s\nLog: %s/slurm_logs/s2_fit_42_%s.{out,err}\n' "${job%%;*}" "$base" "${job%%;*}"
