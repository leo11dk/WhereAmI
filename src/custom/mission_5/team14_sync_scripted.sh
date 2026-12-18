#!/usr/bin/env bash
# Run on the Ubuntu laptop after validating the scripted .h5 files.
set -euo pipefail

cd /home/aril/Desktop/WhereAmI
recordings=src/custom/mission_5/dataset_scripted_v1
trainer=src/custom/mission_5/team14_scripted_train.py
team=/home/irteam/gpu-share/teams/team14/assignment10
upload="scripted_upload_$(date +%Y%m%d_%H%M%S_%N)"

shopt -s nullglob
files=("$recordings"/episode_*.h5)
if (( ${#files[@]} == 0 )); then
    printf 'No approved episodes in %s\n' "$recordings" >&2
    exit 1
fi
printf 'Uploading %d recorded episodes and the training script\n' "${#files[@]}"
tar -cf - "$trainer" "${files[@]}" |
    ssh -T gpu-team14 "cd '$team' && mkdir '$upload' && tar -xf - -C '$upload'"

sha256sum "$trainer" "${files[@]}" |
    ssh -T gpu-team14 "cd '$team/$upload' && sha256sum -c - &&
        cp -- '$trainer' '$team/src/openpi/team14_scripted_train.py' &&
        cd '$team/src/openpi' &&
        HF_LEROBOT_HOME='$team/lerobot' .venv/bin/python ../tools/convert_panda_hdf5_to_lerobot.py \
            ../../raw_demos_grasp_v2 ../../raw_demos_grasp_additions '$team/$upload/$recordings' \
            --repo-id local/team14_panda_scripted_v1"
