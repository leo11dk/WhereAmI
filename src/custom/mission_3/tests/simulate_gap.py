"""Offline-only: gate real rendered depth, then test the supplied actor on a gap strip.

This harness uses MuJoCo state for the offline actor and for scoring. The ROS
mission never imports this file, and never issues the resulting jump.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np

from custom.mission_3.gap_guard import (
    JUMP_DISTANCE, MAX_JUMP_DISTANCE, Camera, DepthGrid, StandStatus, mount_transform,
)


def exercise(lab: Path, width: float, pitch: float, seed: int | None, *,
             target_m: float, near: float, shelf: float, replay_without_gate: bool,
             lead_in_m: float = 0.):
    import mujoco as mj
    import probe_competition as base
    from jump_lab.haic_asset import DIRECT_PD, ROBOT_XML

    if mj.__version__ != "3.7.0":
        raise RuntimeError("This HAIC trial needs MuJoCo 3.7.0.")
    # Judge the toe clearance from the sensors, not these fixture dimensions.
    far = near + width
    shelf_end = far + shelf
    native = base.robot_spec

    class PitSpec:
        def __init__(self, spec):
            self.spec = spec
            self.worldbody = self

        def add_geom(self, **kwargs):
            # The replay helper would otherwise add a z=0 plane across the gap.
            return self.spec.worldbody.add_geom(pos=(0, 0, -1.5), **kwargs)

        def compile(self):
            return self.spec.compile()

    def with_gap(robot_xml, pd):
        spec = native(robot_xml, pd)
        angle = math.radians(pitch)
        spec.camera("d435i_color").alt.xyaxes = (0, 1, 0, -math.sin(angle), 0, math.cos(angle))
        for name, x0, x1 in (("gap_near", -5., near), ("gap_far", far, shelf_end)):
            spec.worldbody.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX,
                                    pos=((x0+x1)/2, 0., -.10),
                                    size=((x1-x0)/2, 2., .10), friction=(1., .01, .001),
                                    rgba=(.41, .44, .47, 1.))
        return PitSpec(spec)

    class GapPlayback(base.CompetitionFlat):
        def foot_forces(self):
            m, d = self.model, self.data
            tops = {m.geom("gap_near").id, m.geom("gap_far").id}
            totals = np.zeros(2)
            force = np.zeros(6)
            for idx, ((a, b), adr, frame) in enumerate(zip(d.contact.geom, d.contact.efc_address,
                                                          d.contact.frame, strict=True)):
                if adr < 0 or abs(frame[2]) < .75:
                    continue
                other = int(b if a in tops else a) if a in tops or b in tops else None
                side = self.foot_geom_side.get(other)
                if side is not None:
                    mj.mj_contactForce(m, d, idx, force)
                    totals[side] += force[0]
            return totals

    base.robot_spec = with_gap
    try:
        player = GapPlayback(lab / "policies" / "jump", ROBOT_XML, DIRECT_PD)
        lead_in = GapPlayback(lab / "policies" / "jump", ROBOT_XML, DIRECT_PD) if lead_in_m else None
    finally:
        base.robot_spec = native
    m, d = player.model, player.data
    foot_ids = np.array(sorted(player.foot_geom_side))

    def capture(standing, start_x, clock_offset):
        model, data = standing.model, standing.data
        standing.reset()
        # Initialize the separate sensing episode behind the takeoff point.
        # The jumping episode is never repositioned after it starts.
        data.qpos[0] += start_x
        if seed is not None:
            rng = np.random.default_rng(seed)
            data.qpos[standing.qpos_ids] += rng.uniform(-.008, .008, len(standing.qpos_ids))
        mj.mj_forward(model, data)
        standing.contact = standing.foot_forces() > standing.threshold
        if not math.isclose(float(data.geom_xpos[standing.floor, 2]), -1.5):
            raise RuntimeError("The gap fixture is not a depression.")
        grid = DepthGrid()
        camera = Camera(617.2, 617.2, 320., 240.)
        camera_id = model.camera("d435i_color").id
        phase_count = round(2 / standing.dt)
        model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
        with mj.Renderer(model, height=480, width=640) as renderer:
            renderer.enable_depth_rendering()
            for i in range(phase_count):
                standing.step()
                if i not in {phase_count - 11, phase_count - 6, phase_count - 1}:
                    continue
                renderer.update_scene(data, camera=camera_id)
                depth = renderer.render()
                pelvis_r = data.xmat[standing.pelvis_id].reshape(3, 3)
                pelvis_p = data.xpos[standing.pelvis_id]
                mount = np.eye(4)
                mount[:3, :3] = (pelvis_r.T @ data.cam_xmat[camera_id].reshape(3, 3)
                                 @ np.diag((1., -1., -1.)))
                mount[:3, 3] = pelvis_r.T @ (data.cam_xpos[camera_id] - pelvis_p)
                sole = data.geom_xpos[foot_ids].copy()
                sole[:, 2] -= model.geom_size[foot_ids, 0]
                # Emulate correctly registered planar odometry. This measures
                # coverage, not the accuracy of the live odometry system.
                estimate, toe = mount_transform(
                    mount, (sole - pelvis_p) @ pelvis_r, data.sensor("imu_lin_acc").data,
                    data.sensor("imu_ang_vel").data, (start_x, 0.), 0.
                )
                grid.add(depth, camera, estimate, float(data.time) + clock_offset)
        return grid, toe, math.degrees(math.asin(-estimate[2, 2]))

    prior = capture(lead_in, -lead_in_m, 0.)[0] if lead_in is not None else None
    offset = 2. if prior is not None else 0.
    grid, toe, floor_pitch = capture(player, 0., offset)
    speed = float(np.linalg.norm(d.sensor("imu_lin_vel").data[:2]))
    verdict = grid.decide(float(d.time) + offset, StandStatus(0., 0., speed, .30), toe_x_m=toe+.005,
                          target_m=target_m, policy_qualified=True, registered_lead_in=prior)
    record = {"width_m": width, "target_m": target_m, "shelf_length_m": shelf,
              "near_edge_from_initial_pelvis_m": near, "initial_pose_seed": seed,
              "camera_mount_pitch_deg": pitch, "camera_floor_pitch_deg": floor_pitch,
              "lead_in_m": lead_in_m,
              "gate": asdict(verdict), "jump": None}
    if verdict.status != "ARM" and not replay_without_gate:
        return record

    start = d.xpos[player.pelvis_id][:2].copy()
    initial = player.inputs()
    start_yaw = float(initial["yaw"])
    start_toes = initial["toe"][:, :2].copy()
    tops = {m.geom("gap_near").id, m.geom("gap_far").id, player.floor}
    rear_lip = m.geom("gap_near").id
    player.request(target_m)
    fail = takeoff = touchdown = None
    grounded_toe_shift = 0.
    min_margin = math.inf
    for _ in range(round(4 / player.dt)):
        player.step()
        for (a, b), addr in zip(d.contact.geom, d.contact.efc_address, strict=True):
            if addr < 0:
                continue
            if (a in tops and b not in tops) or (b in tops and a not in tops):
                other = b if a in tops else a
                if m.geom_bodyid[other] not in player.foot_ids:
                    fail = "nonfoot_terrain_contact"
                    break
                if player.state.took_off and rear_lip in (a, b):
                    fail = "foot_recontacted_takeoff_platform"
                    break
                if player.floor in (a, b):
                    fail = "foot_contacted_pit_floor"
                    break
        if fail or d.qpos[2] < .25:
            fail = fail or "fell_into_gap"
            break
        pelvis = d.xpos[player.pelvis_id][:2] - start
        if not player.state.took_off and player.contact.any():
            toes = player.inputs()["toe"][:, :2]
            shift = np.linalg.norm((toes - start_toes)[player.contact], axis=1).max()
            grounded_toe_shift = max(grounded_toe_shift, float(shift))
        if player.state.took_off and takeoff is None:
            takeoff = float(d.time), float(pelvis[0])
        if player.state.landed:
            if touchdown is None:
                yaw_delta = float(player.inputs()["yaw"]) - start_yaw
                touchdown = (float(d.time), float(pelvis[0]), float(pelvis[1]),
                             math.degrees(math.atan2(math.sin(yaw_delta), math.cos(yaw_delta))))
            x = d.geom_xpos[foot_ids, 0]
            radius = m.geom_size[foot_ids, 0]
            min_margin = min(min_margin, float(np.min(x - radius) - far),
                             float(shelf_end - np.max(x + radius)))
    flight_s = touchdown[0] - takeoff[0] if takeoff and touchdown else None
    recovered = (player.state.took_off and player.state.landed and player.state.phase == 0
                 and player.state.stable_time >= .50 and fail is None and min_margin >= .05
                 and flight_s is not None and flight_s >= .06 and grounded_toe_shift <= .05)
    record["jump"] = {"authorized_by_depth": verdict.status == "ARM",
                      "took_off": player.state.took_off, "landed": player.state.landed,
                      "recovered_on_far_floor": bool(recovered),
                      "flight_s": flight_s,
                      "air_pelvis_forward_m": touchdown[1] - takeoff[1] if takeoff and touchdown else None,
                      "heel_forward_m": player.state.landing_distance,
                      "end_pelvis_forward_m": float(d.xpos[player.pelvis_id, 0] - start[0]),
                      "landing_lateral_m": touchdown[2] if touchdown else None,
                      "landing_yaw_deg": touchdown[3] if touchdown else None,
                      "max_grounded_toe_shift_before_takeoff_m": grounded_toe_shift,
                      "minimum_sole_margin_m": min_margin if math.isfinite(min_margin) else None,
                      "failure": fail}
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lab", type=Path, required=True, help="The external G1Ppo3m experiment directory")
    ap.add_argument("--pitch", type=float, default=57.)
    ap.add_argument("--target", type=float, default=JUMP_DISTANCE)
    ap.add_argument("--width", type=float, nargs="+", default=(.35, .50, .65, .75, .85))
    ap.add_argument("--near", type=float, default=.30, help="First lip from reset pelvis (m)")
    ap.add_argument("--shelf", type=float, default=4., help="Far platform length (m)")
    ap.add_argument("--lead-in", type=float, default=0.,
                    help="Add an earlier stopped depth view this far behind takeoff (m)")
    ap.add_argument("--replay-without-gate", action="store_true",
                    help="Offline physics diagnostic only; never counts as a depth-authorized trial")
    ap.add_argument("--trials", type=int, default=1, help="First nominal, then perturbed reset poses")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be positive")
    if not 0 < args.target <= MAX_JUMP_DISTANCE:
        ap.error(f"--target must be in (0, {MAX_JUMP_DISTANCE}]")
    if any(not 0 < value < math.inf for value in (*args.width, args.near, args.shelf)):
        ap.error("--width, --near and --shelf must be positive and finite")
    if not 0 <= args.lead_in <= .40:
        ap.error("--lead-in must be between 0 and 0.40 m")
    lab = args.lab.resolve()
    sys.path[:0] = [str(lab), str(lab / "src")]
    cases = [exercise(lab, width, args.pitch, 3100 + i if i else None,
                      target_m=args.target, near=args.near, shelf=args.shelf,
                      replay_without_gate=args.replay_without_gate, lead_in_m=args.lead_in)
             for width in args.width for i in range(args.trials)]
    output = {"offline_only": True, "actor_inputs_simulator_only": True, "cases": cases}
    text = json.dumps(output, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
