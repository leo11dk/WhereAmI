#!/usr/bin/env bash
set -eo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
env_name=haic_mission6

case "${1:-run}" in
    -h|--help)
        printf '%s\n' 'bash m6.sh        Run three visible sync60 trials and commit summaries on jun/mission6.' \
            'bash m6.sh setup  Prepare or refresh the ROS Humble and Conda environment.'
        exit 0 ;;
    run|setup) ;;
    *) printf 'Usage: bash m6.sh [setup]\n' >&2; exit 2 ;;
esac

require_mission6_branch() {
    if [[ $(git branch --show-current) != jun/mission6 ]]; then
        printf 'Run this on the jun/mission6 branch.\n' >&2
        exit 1
    fi
}
require_mission6_branch

if ! command -v conda >/dev/null 2>&1; then
    for candidate in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
        if [[ -x $candidate ]]; then
            export PATH="${candidate%/*}:$PATH"
            break
        fi
    done
fi
if ! command -v conda >/dev/null 2>&1 || [[ ! -r /opt/ros/humble/setup.bash ]]; then
    printf 'The notebook needs Conda and ROS 2 Humble. See README.md, Setup.\n' >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"

setup() {
    while [[ -n ${CONDA_PREFIX:-} ]]; do conda deactivate; done
    bash src/setup/install_ros_deps.sh
    source /opt/ros/humble/setup.bash
    colcon build --symlink-install --base-paths src/custom --packages-up-to haic_navigation
    HAIC_ENV="$env_name" bash src/setup/install_conda_env.sh
}

if [[ ${1:-run} == setup ]]; then
    setup
    exit 0
fi
if [[ ! -r install/setup.bash ]] || ! conda env list | awk '{print $1}' | grep -Fxq "$env_name"; then
    setup
fi
if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
    printf 'Run this from a desktop terminal so the MuJoCo window can open.\n' >&2
    exit 1
fi

conda activate "$env_name"
source /opt/ros/humble/setup.bash
source install/setup.bash
export PYTHONPATH="$root/src:${PYTHONPATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-156}" ROS_LOCALHOST_ONLY=1 HAIC_NAV_SHOW_MAP=true
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset MUJOCO_GL

batch=$(date +%Y%m%d-%H%M%S)
raw_dir=$(mktemp -d "${TMPDIR:-/tmp}/whereami-m6-$batch.XXXXXXXX")
result_dir="mission6-results/$batch"
mkdir -p "$result_dir"
printf 'Raw ROS logs: %s\n' "$raw_dir"

interrupted=0
trap 'interrupted=1' INT
for trial in 01 02 03; do
    if (( interrupted )); then break; fi
    require_mission6_branch
    printf '\nMission 6 trial %s/03\n' "$trial"
    raw="$raw_dir/$trial"
    result="$result_dir/$trial"
    rc=0
    timeout --foreground --signal=INT --kill-after=45s 90m \
        python -u src/custom/mission_6/run_sync60_foreground.py --output "$raw" || rc=$?
    mkdir -p "$result"
    printf '%s\n' "$rc" > "$result/exit-code.txt"
    for name in config.yaml contract.json status.json referee.json outcome.json failure.json; do
        if [[ -f $raw/$name ]]; then cp "$raw/$name" "$result/"; fi
    done
    for name in events.jsonl publisher_audit.json; do
        if [[ -f $raw/mission/$name ]]; then cp "$raw/mission/$name" "$result/"; fi
    done
    if (( rc == 130 )); then
        interrupted=1
        break
    fi
done
trap - INT

if [[ -n $(find "$result_dir" -type f -print -quit) ]]; then
    require_mission6_branch
    git add -- "$result_dir"
    git diff --cached --check -- "$result_dir"
    git commit --only -m "Record foreground Mission 6 trials $batch" -- "$result_dir"
    printf 'Result summaries: %s\n' "$result_dir"
fi
if (( interrupted )); then exit 130; fi
