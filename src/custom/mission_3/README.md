# Mission 3 — stopped depth scan for the 1.6 m jump

The depth gate defaults to a **1.6 m** jump target. The offline tests replay the existing lecture's task-reward PPO policy with simulator-derived actor observations; the tests do not retrain it. The ROS route preview can request turns and bounded walking steps but does not send jump joint targets. It stops at the first gap (or an earlier unconfirmed section) until a qualified jump adapter is available.

## Runtime inputs and decision

- `/camera/depth/image_raw`: optical-axis depth in metres (`32FC1`). Pair with the same-stamp `/camera/camera_info`. An invalid/missing value never means a hole.
- `/scan`: the team's gravity-leveled LiDAR scan (`haic_lidar_level`). It fits the left wall across doorway openings and supplies wall angle and distance; it is not used to infer that the floor is missing. After the doorway, go 0.65 m inward, turn toward world heading −90°, and finish aligning with the wall observed on the left. When entering westward (180°), the shortest turn to world −90° is +90° relative to the robot. The controller keeps about 0.65 m from the wall and stops if the local wall or forward floor cannot be confirmed.
- `/imu` and joint-state TF: estimate level ground and the stance from the IMU and both sole poses. Use only fresh `odom -> pelvis` accompanied by the team's `/haic/odometry_status` to ensure the robot has stopped. Discard accumulated frames when pose or localization epoch changes.
- Sample the ground plane with multiple frames at one stopped pose. Require a measured drop at roughly 0.20 m from the frontmost toe, positively observed far-side floor, and both inflated sole footprints on floor. The vertical far wall can produce a short ambiguous band; it is not counted as floor or used to bridge an obstacle.
- Leave the shared `custom/robot.yaml` unchanged. The preview uses a **57° downward mount** (about 60° relative to the floor at the validated PPO stance). A physical camera pitch override rotates the URDF camera transform about the torso's lateral axis, keeping the measured mount translation. Do not set the override unless the physical camera is actually using that pitch.
- The 57° preview is retained for near-lip visibility; it does not see the entire 1.6 m landing envelope. The offline 1.6 m test uses a **51° fixed mount** (about 54° to the floor). It observes the near lip from a stopped pose 0.20 m behind takeoff, then scans again from the takeoff pose with the toes about 0.20 m from the lip. The earlier view can fill missing cells near the lip only. A disagreement means `HOLD`; the final view must positively see the full landing envelope. This test assumes correctly registered planar odometry, not that live ROS odometry is already accurate enough.
- Use `--route` for the **51° fixed-mount** walking experiment. The turn starts farther back on the entry platform, so the camera can see the approach floor after the support feet swing. The robot advances only over the measured floor corridor, targets 0.20 m from a confirmed lip (within two 0.02 m depth cells), and reprojects both image groups into the latest settled pose of the same odometry epoch. A slightly slanted lip never extends the measured walking support. The route checks the left wall and grounded corridor again on recovery. No preset gap positions are used.
- If the first takeoff stop is more than 0.24 m from the lip, the route can request **one** extra forward step of up to 0.08 m. It checks the entire motion budget, including braking overrun, against the previously observed walking strip and rejects a current obstacle or drop in that strip. After the step, it must remeasure toe clearance and both landing footprints in the new pose. The first and second stops each have their own elapsed-time and odometry checks. A conflicting, stale, or out-of-bounds view, a stop that is too close, or a failed correction still means `HOLD`.

## Run the ROS preview (Ubuntu/WSL with the complete HAIC + ROS checkout)

From `src`, in the existing HAIC environment:

```bash
# Door approach, LiDAR alignment, and first-gap diagnostic
python custom/mission_3/preview.py --route
# Same route without opening the simulator window
python custom/mission_3/preview.py --route --no-view

# Original stationary perception preview only
python custom/mission_3/preview.py
```

Both variants use the ordinary referee/runner and a Mission 3-only sensor profile. The stationary preview starts on the entry platform; `--route` starts at the published competition spawn because the team's world-anchored mapping initializes there. The runner prints `[mission 3 depth]` or `[mission 3 crossing]` with clearance, width, landing support and the effective camera pitch. The preview deliberately does not declare a mission pass. When already running the simulator at the appropriate camera angle, the normal Mission 3 entry point can use the live TF pitch or the matching `HAIC_M3_CALIBRATED_PITCH_DEG` override. Optional `HAIC_M3_STAGE_AT_ENTRANCE=1` asks the team's navigation client to stage the stationary scan; it is not needed with `--route`.

This Windows checkout was missing `src/main.py` and `src/mission_api.py` before the work. The simulator and team ROS packages were brought up in a separate ROS Humble container using a scratch copy of the team checkout. This is not a completed ROS route validation. Existing deletions and the shared robot configuration were left unchanged.

The `--route` preview uses the same `NavigationClient`, LiDAR preprocessing, odometry and stock walking policy as the team stack. It disables force-based idle hold and uses the simulator's existing command-bias option to keep the stock gait active at 0.006 m/s when a zero command comes in. This is a small velocity input, not an external force or a guarantee of a stationary pose. Local steps start braking up to 0.055 m early and require fresh, settled odometry before the next depth scan. In offline first-gap tests with small reset-pose variations, five trials ended with 0.188–0.211 m of toe clearance and 0.50 s of stable two-foot support. These were separate approach trials, not a continuous run or ROS qualification of the command bias.

Before a competition run, verify this braking and two-view odometry registration after the doorway turn and after each landing. A sensor-only 1.6 m policy adapter must explicitly verify flight and stable two-foot recovery; the current ROS route still holds instead of publishing jump targets without that adapter.

On the checkout's full course, the baseline held at the third gap with 0.264 m of measured toe clearance. With the correction, the same continuous offline replay requested a 0.064 m advance, measured 0.180 m of toe clearance at the second stop, and cleared the 0.85 m third gap after the first two jumps. The robot entered through the doorway and used the team's walking and joint-command switch with no external hold or in-course reset. The offline jump actor and odometry read simulator state. It is a three-crossing replay, not a sensor-only ROS result or an exit test.

Three independent third-approach tests with small changes in starting pose did not authorize a jump. Two stopped on registration checks; the third corrected to 0.185 m of toe clearance but could not confirm the far lip. The continuous success is not a measured repeatability rate.

## 1.6 m offline results on the HAIC G1, MuJoCo 3.7.0

Flat floor: **10/10** complete standing jumps, with mean rear-heel displacement **1.656 m**. The nominal pelvis advances about **0.82 m during flight**; the commanded distance is not the airborne pelvis displacement.

Three successive commands, with no walking or reset between jumps: **5/5** flat-floor sequences. Final pelvis advance was 4.56–4.62 m, with up to 0.16 m lateral drift and 1.84° final yaw error. This is not enough advance to cover the room without moving between takeoff points.

Independent strip replicas of the three crossings on the public straight lane (`x ≈ 12.35`, heading −90°). These match the gap widths and forward shelf lengths, not the full room or a continuous navigation run. The depth-estimated clearance at takeoff was about 0.196 m.

| Gap width | Landing shelf length | Depth-authorized and recovered | Worst sole margin |
|---:|---:|---:|---:|
| 0.35 m | 2.80 m | 5/5 | 0.752 m |
| 0.65 m | 3.05 m | 5/5 | 0.452 m |
| 0.85 m | 1.15 m | 5/5 | 0.252 m |

The same independent strips also passed 5/5 each with the earlier 48° mount and a two-view scan; this is not a continuous ROS run. The route's synthetic sensor fixture completes three stops and resumes only when its test callback confirms a landing.

The 0.35 m gap with a shorter, 1.15 m shelf returned `HOLD`: the full predicted landing footprint was not on measured floor. A small gap by itself does not establish that a fixed 1.6 m jump is safe.

Windows PowerShell from the repository root, using the existing local Python environment and external lecture-policy lab:

```powershell
$env:PYTHONPATH = ((Join-Path (Get-Location) 'src'), (Join-Path $env:TEMP 'G1Ppo3m/ort313')) -join ';'
$m3Python = "$env:USERPROFILE\Desktop\G1GapLab\.venv\Scripts\python.exe"
& $m3Python -B -m unittest discover -s src/custom/mission_3/tests -v
& $m3Python -B src/custom/mission_3/tests/simulate_gap.py --lab "$env:USERPROFILE\Desktop\G1Ppo3m" --target 1.6 --width .85 --near .32 --shelf 1.15 --pitch 51 --lead-in .20 --trials 5 --out "$env:TEMP\whereami-mission3-1p6m.json"
```

The harness requires at least 0.06 s of flight, at most 0.05 m of grounded toe displacement before takeoff, no nonfoot terrain contact or fall, 0.50 s of stable recovery and at least 0.05 m of sole clearance from both platform edges from two-foot touchdown through recovery. It records airborne pelvis distance, touchdown heel distance, final pelvis displacement, lateral error and yaw. `--replay-without-gate` is an offline diagnostic only and does not count as a depth-authorized crossing.

## Reference: earlier 1.3 m trials

Five trials per width (one nominal and four with small reset-pose perturbations), 1.5 m deep straight gap. The nominal front-toe clearance was **0.176 m**. The actor received a 1.3 m command only when the sensor gate authorized it. These are individual flat-platform crossings, not a full mission or shuffled-course success rate. The estimated widths and sole margins below are for the nominal trial.

| Actual gap | Depth estimate | Gate and offline crossing |
|---:|---:|---|
| 0.35 m | 0.34 m | 5/5 landed and recovered; nominal sole margin 0.597 m |
| 0.50 m | 0.48 m | 5/5 landed and recovered; nominal margin 0.447 m |
| 0.65 m | 0.62 m | 5/5 landed and recovered; nominal margin 0.297 m |
| 0.75 m | 0.72 m | 5/5 landed and recovered; nominal margin 0.197 m |
| 0.85 m | 0.82 m | 5/5 HOLD; inflated sole envelope not fully supported by the observed floor |

The approved cases measured about **1.312 m** rear-heel displacement and **1.305 m** final pelvis displacement. With a 60° **mount** the settled torso made the camera about 63° down, losing part of the landing envelope near the far image edge; that setting was not selected.

To rerun the older cases use `--target 1.3 --near .30 --pitch 57 --lead-in 0` and omit `--width` and `--shelf`. The external lab supplies the competition robot copy, policy bundle, and offline actor. Before enabling a live jump, validate the two-stop registration, estimates of body velocity, pelvis height and each foot's contact throughout the jump, and the walking-to-jump handover. The actor in the offline test sees quantities that are not directly published as competition sensor inputs.
