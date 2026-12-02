"""Gait: WHEN each foot is on the ground or swinging.

The robot stands for STAND_TIME, then steps every STEP_TIME, right foot first.
Each step starts with DOUBLE_SUPPORT on both feet; then the swing foot lifts and
lands on `Gait.target`, which the MPC chooses.
"""
import numpy as np

STAND_TIME = 1.0          # s, standing before the first step
STEP_TIME = 0.28          # s, one step
DOUBLE_SUPPORT = 0.04     # s, both feet down at the start of each step
ZMP_INSET = 0.02          # m, ZMP reference offset from the foot centre toward the body
SOLE_X = (-0.038, 0.065)  # m, sole extent along x from the foot site
SOLE_Y = 0.020            # m, half sole width
SIDE = {"left": 1, "right": -1}
OTHER = {"left": "right", "right": "left"}


class Gait:
    """Step timing, advanced one tick (dt) at a time.

    Args:
        left, right: standing foot (x, y) positions in m.
        dt: tick length (s).

    Attributes:
        tick: ticks since the start (time = tick * dt).
        feet: {"left", "right"} -> (x, y) of each foot on the ground.
        support: foot carrying the robot, or None while standing on both.
        swing: the foot that moves next.
        target: (x, y) where the swing foot lands; set by the MPC every tick.
        lift: commanded swing height (m); higher steps make the real robot walk faster.
    """

    def __init__(self, left, right, dt):
        self.dt = dt
        self.step_ticks = round(STEP_TIME / dt)
        self.double_ticks = round(DOUBLE_SUPPORT / dt)
        self.feet = {"left": np.array(left, float), "right": np.array(right, float)}
        self.width = self.feet["left"][1] - self.feet["right"][1]
        self.tick = 0
        self.support = None
        self.swing = "right"
        self.step_start = round(STAND_TIME / dt)   # tick at which the current step started
        self.swing_from = self.feet["right"].copy()
        self.target = self.swing_from.copy()
        self.lift = 0.0                            # m, swing height, set by the MPC every tick

    @property
    def time(self):
        return self.tick * self.dt

    def update(self):
        """Call at the start of every tick: start the first step, or land the swing foot and swap."""
        if self.support is None and self.tick == self.step_start:
            self.support = OTHER[self.swing]
        elif self.support is not None and self.tick == self.step_start + self.step_ticks:
            self.feet[self.swing] = self.target.copy()
            self.swing, self.support = self.support, self.swing
            self.step_start = self.tick
            self.swing_from = self.feet[self.swing].copy()

    def support_horizon(self, n):
        """Return the known ZMPs, support durations, future insets, and swing sides.

        Known ZMPs and future insets have one column per horizontal axis.
        Each duration counts prediction ticks for the corresponding support.
        """
        ticks = self.tick + 1 + np.arange(n)
        steps_ahead = (ticks - self.step_start) // self.step_ticks
        first = self.support or OTHER[self.swing]
        stance_zmp = self.feet[first] + [0.0, -ZMP_INSET * SIDE[first]]
        if self.support is None:   # standing: midpoint of both feet, then the first support foot
            midpoint = np.mean([self.feet["left"], self.feet["right"]], axis=0)
            known = np.vstack((midpoint, stance_zmp))
            support_index = np.where(ticks < self.step_start, 0, steps_ahead + 1)
        else:
            known = stance_zmp[None, :]
            support_index = steps_ahead

        nf = max(0, int(support_index.max()) - len(known) + 1)
        sides = SIDE[self.swing] * (-1) ** np.arange(nf)
        support_ticks = np.bincount(support_index, minlength=len(known) + nf)
        footstep_insets = np.column_stack((np.zeros(nf), -ZMP_INSET * sides))
        return known, support_ticks, footstep_insets, sides

    def support_indices(self, n):
        """Index both contact feet per tick, repeating the stance foot in single support.

        Index 0 is the previous stance foot, 1 is the current stance foot, and
        indices 2 onward are the planned landings in chronological order.
        """
        ticks = self.tick + 1 + np.arange(n)
        steps, phase = np.divmod(ticks - self.step_start, self.step_ticks)
        current = np.maximum(steps + 1, 1)
        double_support = (steps < 0) | (phase < self.double_ticks)
        return current, current - double_support

    def _swing_phase(self):
        """Swing progress at the end of this tick: 0 = lift-off, 1 = landing."""
        return (self.tick + 1 - self.step_start - self.double_ticks) / (self.step_ticks - self.double_ticks)

    def single_support(self):
        """True while one foot is in the air (end of this tick)."""
        return self.support is not None and 0 < self._swing_phase() < 1

    def foot_targets(self):
        """Feet for the end of this tick: ({foot: (x, y)}, {foot: lift height m})."""
        feet = {p: self.feet[p].copy() for p in self.feet}
        lift = {"left": 0.0, "right": 0.0}
        if self.support is not None:
            phase = self._swing_phase()
            if 0 <= phase <= 1:
                progress = phase - np.sin(2 * np.pi * phase) / (2 * np.pi)   # smooth 0 -> 1
                feet[self.swing] = self.swing_from + (self.target - self.swing_from) * progress
                lift[self.swing] = self.lift * 0.5 * (1 - np.cos(2 * np.pi * phase))
            elif phase > 1:
                feet[self.swing] = self.target.copy()
        return feet, lift

    def zmp_outside_support(self, zmp_xy):
        """Distance (m) of the ZMP (x, y) outside the support foot's sole; 0 if inside."""
        dx, dy = np.asarray(zmp_xy) - self.feet[self.support]
        return float(np.hypot(max(SOLE_X[0] - dx, dx - SOLE_X[1], 0.0), max(abs(dy) - SOLE_Y, 0.0)))
