"""Panda observation feedback. Only schedule inference or return to the referee.

No action is produced here. All positions used by the monitor are measured or
estimated from the two RGB streams and finger/arm encoders.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _colors(rgb):
    # Integer comparisons on 256 x 256 RGB avoid dependence on OpenCV.
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    yellow = (r > 128) & (r > g) & (g > 2 * b) & (100 * g > 65 * r + 35 * b)
    gray = (b > r + 4) & (b >= g - 1) & (g > r + 2) & (b > 35) & (b < 155)
    # The pencil darkens as it enters the holder. Only use this broader
    # response INSIDE a visually detected opening, never on the desktop.
    warm = (r > 98) & (r > g + 15) & (g > 1.4 * b) & (100 * g > 51 * r + 49 * b)
    return yellow, gray, warm


def _regions(mask):
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    counts = np.bincount(labels.ravel())
    for index, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        yield counts[index], (xs.start, ys.start, xs.stop, ys.stop), labels, index


def pencil_mask(yellow):
    """Preserve both visible halves when the fingers occlude the middle."""
    result = np.zeros_like(yellow)
    for n, (x0, y0, x1, y1), labels, index in _regions(yellow):
        if n >= 14 and max(x1 - x0, y1 - y0) >= 6:
            result[y0:y1, x0:x1] |= labels[y0:y1, x0:x1] == index
    return result


def find_holder(gray):
    best, area = None, 0
    for n, box, _, _ in _regions(gray):
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if (
            18 <= w <= 90
            and 24 <= h <= 100
            and 0.82 <= h / w <= 2.25
            and n >= 0.45 * w * h
            and n > area
        ):
            best, area = np.array(box), n
    return best


def shifted(old, new):
    """A two-way change is harder to trigger by simply covering the pencil."""
    if old is None:
        return False
    n, m = np.count_nonzero(old), np.count_nonzero(new)
    if min(n, m) < 45 or min(n, m) < 0.35 * max(n, m):
        return False

    def novel(a, b):
        dilated = ndimage.maximum_filter(b, size=5)
        return np.count_nonzero(a & ~dilated)

    return novel(new, old) >= max(18, 0.12 * m) and novel(old, new) >= max(18, 0.12 * n)


def opening_mark(warm, box):
    """Image evidence only. Never infer a physical insertion depth from pixels."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    lo, hi = x0 + int(0.14 * w), x1 - int(0.14 * w)
    top, edge = y0 + int(0.08 * h), y0 + int(0.53 * h)
    ys, xs = np.nonzero(warm[top:edge, lo:hi])
    if len(xs) < max(22, 0.012 * w * h) or np.ptp(ys) < 5:
        return None
    # A pencil lying across the front face is weak evidence of placement.
    if np.count_nonzero(warm[edge + 2 : y0 + int(0.88 * h), lo:hi]) > 0.012 * w * h:
        return None
    return np.array([lo + xs.mean(), top + ys.mean()])


class Feedback:
    """State is local to one mission. 'refresh' only cancels an unsent suffix."""

    def __init__(self, log):
        self.log = log
        self.last_stamp = None
        self.holder = None
        self.holder_votes = 0
        self.ref = None
        self.movement_votes = 0
        self.phase = "approach"
        self.closed = False
        self.low_z = None
        self.release_pos = None
        self.empty_votes = self.lift_votes = 0
        self.mark = None
        self.stable_since = None
        self.stable_count = 0
        self.near_holder = False
        self.xyz = None
        self.refreshes = 0
        self.last_mode = None
        self.last_xy = None
        self.recent_rim = self.quiet = self.watch = 0

    def _clear_stability(self):
        self.mark = self.stable_since = None
        self.stable_count = 0

    def sent(self, grip):
        """Remember actual published grip transitions. Never change their sign."""
        closed = grip >= 0
        if closed == self.closed:
            return
        self.closed = closed
        self.empty_votes = self.lift_votes = 0
        self.movement_votes = 0
        self._clear_stability()
        if closed:
            self.phase = "closing"
            self.low_z = self.xyz[2]
            self.release_pos = None
        elif self.phase == "carrying":
            self.phase = "released"
            self.release_pos = self.xyz.copy()
            self.log("[feedback] Policy opened after a likely lift. Checking for stable placement.")
        else:
            self.phase = "approach"
            self.ref = None

    def _refresh(self, reason):
        self.refreshes += 1
        self.log(f"[feedback] REPLAN {reason}. Requesting new camera and joint observations.")
        return "refresh"

    def observe(self, stamp, desk, wrist, state):
        """Evaluate each distinct, time-aligned desk frame at most once."""
        if self.last_stamp is not None:
            if stamp <= self.last_stamp:
                return
            if stamp - self.last_stamp > 0.45:
                self.movement_votes = self.empty_votes = self.lift_votes = 0
            # The GPU can take longer than a five-action release chunk.
            # Preserve visual evidence across a short inference pause, but
            # never count an unseen frame or bridge a sustained camera outage.
            if stamp - self.last_stamp > 1.2:
                self._clear_stability()
        self.last_stamp = stamp
        self.xyz = state[:3].copy()
        z, gap = state[2], abs(state[6] - state[7])
        yellow, gray, warm = _colors(desk)
        holder = find_holder(gray)
        if self.phase == "approach" and self.holder_votes < 3 and holder is not None:
            if self.holder is None or np.max(abs(holder - self.holder)) > 4:
                self.holder, self.holder_votes = holder, 0
            if opening_mark(warm, self.holder) is None:
                self.holder_votes += 1
                if self.holder_votes == 3:
                    self.log("[feedback] Holder located from desk camera.")
        visible = (
            self.holder_votes >= 3 and holder is not None and np.max(abs(holder - self.holder)) <= 5
        )
        self.near_holder = False
        if visible:
            x0, y0, x1, y1 = self.holder
            band = yellow[max(0, y0 - (y1 - y0)) : y0 + (y1 - y0) // 2, x0:x1]
            self.near_holder = np.count_nonzero(band) >= 18

        if self.phase == "approach":
            mask = pencil_mask(yellow)
            if self.ref is None and mask.sum() >= 70:
                self.ref = mask
                self.log("[feedback] Pencil located from desk camera.")
            # Do not use the moving wrist camera to judge motion in the world.
            # A raised arm cannot push a pencil resting on the desk. Restrict
            # interrupts to an open hand near the work surface to avoid reacting
            # to the pencil being carried, falling, or swinging after release.
            moved = z < 0.18 and gap > 0.035 and shifted(self.ref, mask)
            self.movement_votes = self.movement_votes + 1 if moved else 0
            if self.movement_votes >= 2:
                self.ref = mask
                self.movement_votes = 0
                return self._refresh("pencil shifted before grasp")
        elif self.phase in ("closing", "carrying"):
            self.low_z = min(self.low_z, z)
            self.empty_votes = self.empty_votes + 1 if gap < 0.012 else 0
            if self.empty_votes >= 2:
                reason = "possible slip" if self.phase == "carrying" else "likely empty grasp"
                self.log(
                    f"[trace] {reason} at t={stamp:.2f}s jaw={gap * 1000:.1f}mm "
                    f"z={100 * z:.1f}cm last_grip=close near_holder={self.near_holder}"
                )
                self.phase = "empty"
                return self._refresh(reason)
            if self.phase == "closing" and z - self.low_z > 0.045 and 0.016 < gap < 0.049:
                # Require visual evidence as well as joint-derived lift and width.
                moved = shifted(self.ref, pencil_mask(yellow))
                in_wrist = np.count_nonzero(_colors(wrist)[0]) >= 35
                self.lift_votes = self.lift_votes + 1 if moved or in_wrist else 0
                if self.lift_votes >= 2:
                    self.phase = "carrying"
                    self.log(f"[feedback] Likely lift, finger gap {gap * 1000:.0f} mm.")
            else:
                self.lift_votes = 0
        elif self.phase == "released":
            clear = gap > 0.055 and np.linalg.norm(self.xyz - self.release_pos) > 0.035
            mark = opening_mark(warm, self.holder) if visible and clear else None
            if mark is None:
                self._clear_stability()
            else:
                if self.mark is None or np.linalg.norm(mark - self.mark) > 2.5:
                    self.mark, self.stable_since, self.stable_count = mark, stamp, 0
                self.stable_count += 1
                if self.stable_count >= 6 and stamp - self.stable_since >= 0.65:
                    self.log(
                        "[feedback] Stable placement estimate. Returning for official scoring."
                    )
                    return "finish"

    def horizon(self, actions):
        """Use only a prefix of this policy output, with no action editing."""
        z = self.xyz[2]
        if self.phase != "carrying":
            self.last_xy = None
            self.recent_rim = self.quiet = self.watch = 0
        else:
            prefix = actions[:5]
            xy = prefix[:, :2].clip(-1, 1).sum(axis=0) * 5.0
            distance = np.linalg.norm(xy)
            self.recent_rim = 8 if self.near_holder else max(0, self.recent_rim - 1)
            pos = self.xyz[:2]
            slow = self.last_xy is not None and np.linalg.norm(pos - self.last_xy) < 0.016
            self.last_xy = pos.copy()
            self.quiet = self.quiet + 1 if slow else 0
            jump = distance >= 5.0 and np.all(prefix[:, 6] >= 0)
            if self.watch:
                self.watch -= 1
                if jump:
                    self.log(f"[guard] persistent lateral request {distance:.1f} cm, chunk <= 1")
                    return 1
            elif self.recent_rim and self.quiet >= 2 and jump:
                self.watch = 5
                self.quiet = 0
                self._refresh(f"lateral restart near holder ({distance:.1f} cm)")
                return 0
        if self.phase == "approach":
            if z < 0.10:
                label, size = "low approach", 3
            elif z < 0.18 or np.max(np.abs(actions[:, 5])) > 0.08:
                label, size = "alignment", 5
            else:
                label, size = "approach", 10
        elif self.phase == "carrying":
            if self.near_holder and (np.min(actions[:, 2]) < -0.02 or z < 0.29):
                label, size = "near opening", 3
            elif z < 0.17 or self.near_holder or np.max(np.abs(actions[:, 3:6])) > 0.08:
                label, size = "lift or orientation", 5
            else:
                label, size = "transport", 5
        elif self.phase in ("closing", "empty"):
            label, size = self.phase, 3
        else:
            label, size = "after release", 5
        if label != self.last_mode:
            self.log(f"[feedback] {label}, chunk <= {size}")
            self.last_mode = label
        return min(size, len(actions))
