"""Launch a Mission 3-only scan preview, or --route for the walking preview."""
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory


if __name__ == "__main__":
    path = Path(__file__).resolve().parent
    src = path.parents[1]
    if not (src / "main.py").is_file():
        raise SystemExit("The full HAIC runner (src/main.py) is missing from this checkout.")

    import yaml

    os.chdir(src)
    sys.path.insert(0, str(src))
    from main import main
    from custom.mission_3.wall_motion import STAND_VX_BIAS_MPS

    config_path = path / "preview_config.yaml"
    profile = yaml.safe_load((path / "scan_sensors.yaml").read_text(encoding="utf-8"))
    camera = profile["sensors"]["g1"]["camera"]
    argv = sys.argv[1:]
    route, headless = "--route" in argv, "--no-view" in argv
    argv = [arg for arg in argv if arg not in ("--route", "--no-view")]
    with TemporaryDirectory(prefix="haic-m3-") as run_dir:
        if route or headless:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if headless:
                config["simulator"]["view"] = False
            if route:
                from custom.common.landmarks import SPAWN_POSE

                os.environ["HAIC_M3_ROUTE"] = "1"
                camera["pitch_deg"] = 51.
                profile_path = Path(run_dir) / "sensors.yaml"
                profile_path.write_text(yaml.safe_dump(profile), encoding="utf-8")
                # The team's world-anchored odometry assumes the official spawn.
                config["simulator"]["start_pose"] = list(SPAWN_POSE)
                config["simulator"]["extra_args"] = [
                    "--sensors", str(profile_path), "--no-panda", "--no-idle-hold",
                    "--idle-threshold", ".001", "--cmd-bias", str(STAND_VX_BIAS_MPS), "0", "0",
                ]
            config_path = Path(run_dir) / "preview.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        os.environ["HAIC_M3_CALIBRATED_PITCH_DEG"] = str(camera["pitch_deg"])
        raise SystemExit(main([*argv, "--config", str(config_path), "--missions", "3"]))
