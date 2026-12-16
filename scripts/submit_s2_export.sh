#!/bin/bash
# 登录节点：bash scripts/submit_s2_export.sh 工作根目录 paths哈希 concat哈希
set -eo pipefail
base=${1:?absolute work root required}
[[ $# == 3 && "$base" =~ ^/[a-zA-Z0-9_./-]+$ && "$2" =~ ^[0-9a-f]{64}$ && "$3" =~ ^[0-9a-f]{64}$ ]]
code=$(cd "$(dirname "$0")/.." && pwd)
repo="$base/multimodal-sentiment-gain"
mkdir -p "$base/slurm_scripts" "$base/slurm_logs"
script=$(mktemp "$base/slurm_scripts/s2_export_42.XXXXXX.slurm")
{
printf '%s\n' '#!/bin/bash'
LC_ALL=C sed -e $'s/\xC2\xA0/ /g; s/\r$//' -e "s|@BASE@|$base|g" <<'SLURM'
#SBATCH --job-name=s2_export_42
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=2gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --chdir=@BASE@/multimodal-sentiment-gain
#SBATCH --output=@BASE@/slurm_logs/%x_%j.out
#SBATCH --error=@BASE@/slurm_logs/%x_%j.err
set -eo pipefail
module load anaconda3
source activate @BASE@/.conda/env/msa
export HF_HOME="$PWD/cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
repo="$PWD"
out="$repo/runs/s2-export-$SLURM_JOB_ID"
cd "$1"
python -u -m scripts.s2_export --s1-dir "$repo/runs/s1-full-3339855" \
    --cache-manifest "$repo/runs/s0-hpc-audit-3187226/manifest.csv" \
    --paths-sha256 "$2" --concat-sha256 "$3" --output-dir "$out"
cd "$out"
sha256sum -c SHA256SUMS
tar -czf "s2-export-$SLURM_JOB_ID.tar.gz" B.csv B.npz C.csv C.npz summary.json SHA256SUMS
printf 'S2_PACKAGE_OK %s\n' "$out/s2-export-$SLURM_JOB_ID.tar.gz"
SLURM
} > "$script"
bash -n "$script"
test -s "$code/scripts/s2_export.py"
test -s "$repo/runs/s0-hpc-audit-3187226/manifest.csv"
for kind in paths concat; do
    test -s "$repo/runs/s1-full-3339855/run/$kind/best.pt"
done
job=$(sbatch --parsable "$script" "$code" "$2" "$3")
printf 'Job ID: %s\nLog: %s/slurm_logs/s2_export_42_%s.{out,err}\n' "${job%%;*}" "$base" "${job%%;*}"
