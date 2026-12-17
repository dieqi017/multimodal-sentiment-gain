#!/bin/bash
set -eo pipefail
base=${1:?absolute work root}
rev=${2:?commit}
[[ "$base" =~ ^/[a-zA-Z0-9_./-]+$ && "$rev" =~ ^[0-9a-f]{40}$ ]]
code=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$base/slurm_scripts" "$base/slurm_logs"
script=$(mktemp "$base/slurm_scripts/s3_eval_42.XXXXXX.slurm")
{
printf '%s\n' '#!/bin/bash'
LC_ALL=C sed -e $'s/\xC2\xA0/ /g; s/\r$//' -e "s|@BASE@|$base|g" <<'SLURM'
#SBATCH --job-name=s3_eval_42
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
export S3_COMMIT="$2"
test "$(git rev-parse HEAD)" = "$S3_COMMIT"
git diff --quiet HEAD --
test -z "$(git status --porcelain)"
printf 'code=%s commit=%s\n' "$PWD" "$S3_COMMIT"
module load anaconda3
source activate @BASE@/.conda/env/msa
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$repo/runs/s3-eval-$SLURM_JOB_ID"
python -u -m scripts.s3_eval "$repo/runs/s2-export-3342210" "$repo/runs/s2-fit-3343699" "$repo/ch-simsv2s/meta.csv" "$out"
cd "$out"
sha256sum -c SHA256SUMS

tar -czf "s3-eval-$SLURM_JOB_ID.tar.gz" report.json predictions.csv *_curves.csv SHA256SUMS
printf 'S3_PACKAGE_OK %s\n' "$out/s3-eval-$SLURM_JOB_ID.tar.gz"
SLURM
} > "$script"
bash -n "$script"
job=$(sbatch --parsable "$script" "$code" "$rev")
printf 'Job ID: %s\nLog: %s/slurm_logs/s3_eval_42_%s.{out,err}\n' "${job%%;*}" "$base" "${job%%;*}"
