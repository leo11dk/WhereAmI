# Mission command format

Put `Please` before the first clause and `, then` before each following clause. Include each mission once.

| Mission | Command example | Planner output item |
| --- | --- | --- |
| 1. Go to a point | `run mission 1 at (14.5, 7.25)` | `(1, {"goal": [14.5, 7.25]})` |
| 2. Find a cone | `run mission 2 for the blue cone` | `(2, {"color": "blue"})` |
| 3. Cross the cliff course | `run mission 3` | `3` |
| 4. Identify rooms and deliver the pencil | `run mission 4` | `4` |
| 5. Put the pencil in the holder | `run mission 5` | `5` |
| 6. Score a goal | `run mission 6` | `6` |

`goal` takes two world coordinates `[x, y]` in meters. `color` takes `blue`, `green`, or `orange`.

```text
Please run mission 2 for the blue cone, then run mission 4, then run mission 5, then run mission 6, then run mission 1 at (14.5, 7.25), then run mission 3.
```

```python
[(2, {"color": "blue"}), 4, 5, 6, (1, {"goal": [14.5, 7.25]}), 3]
```
