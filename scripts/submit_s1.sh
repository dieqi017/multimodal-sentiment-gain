#!/bin/bash
# 在 HPC 登录节点执行。第一个参数为账户工作根目录，第二个参数为 pilot 或 full。
set -eo pipefail
base=${1:?provide absolute work root}
profile=${2:?provide pilot or full}
case "$profile" in
    pilot) walltime=00:30:00 ;;
    full) walltime=12:00:00 ;;
    *) exit 2 ;;
esac
[[ "$base" =~ ^/[a-zA-Z0-9_./-]+$ ]]
repo="$base/multimodal-sentiment-gain"
shift 2
resume_id=""
options=()
variant=s1
while (( $# )); do
    case "$1" in
        --v2c)
            variant=s1-v2c
            options+=(--v2c --v1-inputs "$repo/runs/s1-full-3339855/run/inputs.json")
            shift
            continue
            ;;
        --resume)
            [[ ${2:-} =~ ^[0-9]+$ ]] || exit 2
            resume_id=$2
            ;;
        --micro-batch)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || exit 2
            effective=32
            if [[ "$profile" == pilot ]]; then effective=4; fi
            (( effective % $2 == 0 )) || exit 2
            options+=(--micro-batch "$2")
            ;;
        *) exit 2 ;;
    esac
    shift 2
done
if [[ -n "$resume_id" ]]; then
    test -s "$repo/runs/$variant-$profile-$resume_id/run/inputs.json"
fi
if [[ "$variant" == s1-v2c ]]; then
    test -s "$repo/runs/s1-full-3339855/split/split_manifest.csv"
    test -s "$repo/runs/s1-full-3339855/run/inputs.json"
fi
logs="$base/slurm_logs"
scripts="$base/slurm_scripts"
mkdir -p "$scripts" "$logs"
code=$(cd "$(dirname "$0")/.." && pwd)
commit=""
if [[ "$variant" == s1-v2c ]]; then
    commit=$(git -C "$code" rev-parse HEAD)
    test -z "$(git -C "$code" status --porcelain)"
    printf 'commit=%s code=%s\n' "$commit" "$code"
fi
job_name="${variant}_${profile}_42"
script=$(mktemp "$scripts/$job_name.XXXXXX.slurm")
{
printf '%s\n' '#!/bin/bash'
LC_ALL=C sed -e $'s/\xC2\xA0/ /g; s/\r$//' -e "s|@BASE@|$base|g" \
    -e "s|@JOB@|$job_name|g" -e "s|@TIME@|$walltime|g" <<'SLURM'
#SBATCH --job-name=@JOB@
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpu3090
#SBATCH --qos=2gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=@TIME@
#SBATCH --chdir=@BASE@/multimodal-sentiment-gain
#SBATCH --output=@BASE@/slurm_logs/%x_%j.out
#SBATCH --error=@BASE@/slurm_logs/%x_%j.err
set -eo pipefail
module load anaconda3
source activate @BASE@/.conda/env/msa
export HF_HOME="$PWD/cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
repo="$PWD"
code="$1"
profile="$2"
resume_id="$3"
variant="$4"
commit="$5"
shift 5
out="$repo/runs/$variant-$profile-${resume_id:-$SLURM_JOB_ID}"
cd "$code"
if [[ "$variant" == s1-v2c ]]; then
    test "$(git rev-parse HEAD)" = "$commit"
    test -z "$(git status --porcelain)"
    printf 'commit=%s code=%s job=%s\n' "$commit" "$code" "$SLURM_JOB_ID"
fi
hostname
nvidia-smi
if [[ -n "$resume_id" ]]; then
    set -- "$@" --resume
else
    mkdir "$out"
    if [[ "$variant" == s1-v2c ]]; then
        mkdir "$out/split"
        cp "$repo/runs/s1-full-3339855/split/split_manifest.csv" "$out/split/"
    else
        python -u -m scripts.s1_prepare_split --meta "$repo/ch-simsv2s/meta.csv" --output-dir "$out/split"
    fi
fi
python -u -m s1 --profile "$profile" --meta "$repo/ch-simsv2s/meta.csv" \
    --split "$out/split/split_manifest.csv" \
    --cache-manifest "$repo/runs/s0-hpc-audit-3187226/manifest.csv" --run-dir "$out/run" "$@"
cd "$out"
tar -czf "$variant-$profile-$SLURM_JOB_ID.tar.gz" split run/*.json run/*.csv run/*/curve.csv run/*/selection.json
printf 'S1_EXPORT_OK %s\n' "$out/$variant-$profile-$SLURM_JOB_ID.tar.gz"
SLURM
} > "$script"
bash -n "$script"
test -s "$repo/ch-simsv2s/meta.csv"
test -s "$repo/runs/s0-hpc-audit-3187226/manifest.csv"
job_id=$(sbatch --parsable "$script" "$code" "$profile" "$resume_id" "$variant" "$commit" "${options[@]}")
job_id=${job_id%%;*}
printf 'Job ID: %s\n' "$job_id"
printf 'stdout: %s/%s_%s.out\n' "$logs" "$job_name" "$job_id"
printf 'stderr: %s/%s_%s.err\n' "$logs" "$job_name" "$job_id"
