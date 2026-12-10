# Mission 2

Find the requested cone with RGB-D and stop 0.75 m toward the doorway from its center. Mission 2 takes `{"color": "blue"}` from the planner. The other valid colors are `green` and `orange`.

`NavigationClient` handles the shared doorway route and approach. Mission 2 pairs RGB and depth, transforms the cone position into world coordinates, and confirms it across three observations. A change of localization session invalidates the observation.

## Run

From the repository root, with ROS 2 Humble and the built workspace sourced:

```bash
FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/src/custom/practice/mission_2_fastdds.xml" \
python src/custom/practice/benchmark_mission_2.py --output /tmp/m2-stable --cruise 0.28
```

For one case, add `--case ogb-blue`. The output directory must be new. The runner records the official verdict in `results.csv` and writes a log for each run.

The stable run passed all 18 combinations of cone order and target color with zero respawns. Mean mission time was 75.10 s with the viewer off, RGB-D at 10 Hz, and the shared-memory profile above. The benchmark applies its own cruise and camera settings.

## Integration

Base the team integration on `integration/upstream-20261204`. The Mission 2 implementation is commit `d8d69a1`. It includes changes to shared navigation, so integrate that commit with the current team code.

For the competition run, use the TA starter and the team's merged `custom/`. The planner must pass the target color in its Mission 2 step. Verify the Mission 1 → 2 transition under `python main.py --llm-web` with recording enabled.
