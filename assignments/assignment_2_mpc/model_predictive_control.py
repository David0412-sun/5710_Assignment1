"""Constrained walking MPC for Open Duck Mini V2, implementing assignment parts 1-4.

Every 20 ms the MPC plans CoM accelerations, footstep landings and the swing height, and
applies only the first step of the plan. Once per gait cycle the measured real speed enters
the forward plan. Gait (gait.py) supplies the step timing; WalkingRobot (walking_robot.py)
follows the planned CoM and feet in MuJoCo.

File layout:
    WalkingMPC                 Part 1 prediction, Part 2 costs, Part 3 constraints and solve,
                               Part 4 receding horizon
    check_prediction_matrices  test of Part 1
    run, main                  simulation loop, scoring and command line

Launch from the repository root with mjpython for the viewer or python with
--no-viewer for a headless run. Up and Down adjust the target speed in the viewer.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from assignments.assignment_2_mpc.gait import OTHER, SIDE, SOLE_X, SOLE_Y, STAND_TIME, STEP_TIME, Gait
from assignments.assignment_2_mpc.walking_robot import WalkingRobot


FOOT_LIFT_RANGE = (0.030, 0.042)  # m, commanded swing-foot height


class WalkingMPC:
    """Walking MPC on the LIPM, planned separately along x (forward) and y (sideways).

    Every DT, each axis solves one constrained least-squares problem over its decision vector

        forward  (x):  z = [u (N CoM accelerations), F (nf landing positions), h (swing height)]
        sideways (y):  z = [u (N CoM accelerations), F (nf landing positions)]

        minimise    sum of  weight * ||M @ z - r||^2        costs, Part 2
        subject to  lower <= A @ z <= upper                  constraints, Part 3

    and only the first acceleration is applied (Part 4). Predictions come from Part 1.

    Args:
        com_xy: starting CoM (x, y) in m; the plan starts at rest there.

    Attributes:
        state_x, state_y: planned LIPM state per axis, [position m, velocity m/s].
        acceleration: first planned acceleration (x, y), in m/s^2.
        lift: commanded swing height (m), updated once per gait cycle.
    """

    # ---- Settings ----
    DT = 0.02                       # s, time step
    HORIZON = 42                    # N, predicted steps (0.84 s)

    W_VEL_X = 1e3                   # cost weight: velocity tracking, forward
    W_VEL_Y = 1e3                   # cost weight: velocity tracking, sideways
    W_ZMP = 1e3                     # cost weight: ZMP on the support foot

    MAX_VELOCITY = 0.33             # m/s per axis
    MAX_ACCELERATION = 2.70         # m/s^2 per axis
    ZMP_MARGIN = 0.002              # m, ZMP kept this far inside the sole
    MAX_STEP_LENGTH = 0.04          # m, forward or backward between adjacent landings
    STEP_WIDTH_TOLERANCE = 0.010    # m around the standing step width

    B_LIFT = 10.0                   # (m/s)/m, real speed change per metre of extra swing height
    W_REAL = 1.0                    # cost weight: measured real speed reaches the target
    W_LIFT = 20.0                   # cost weight: change of swing height
    LIFT_START = 0.034              # m, swing height before the first speed measurement

    # ---- LIPM ----
    # A point mass at constant height ZC. Along one axis, with c the CoM position, the ground
    # pushes at the ZMP z = c - (ZC / G) * c_ddot; the robot keeps its balance while the ZMP
    # is inside the foot on the ground. State s = [c, c_dot]; input u = CoM acceleration:
    #     s[k+1] = A @ s[k] + B * u[k],        ZMP[k+1] = c[k+1] - (ZC / G) * u[k]
    G = 9.81                        # m/s^2
    ZC = 0.205                      # m, CoM height
    A = np.array([[1.0, DT], [0.0, 1.0]])
    B = np.array([DT**2 / 2, DT])

    def __init__(self, com_xy):
        self.state_x = np.array([com_xy[0], 0.0])
        self.state_y = np.array([com_xy[1], 0.0])
        self.acceleration = np.zeros(2)
        self.lift = self.LIFT_START
        self.lift_sample = None     # (measured speed, lift that produced it, target speed)
        self.Ps_state, self.Pu_state = self.state_prediction_matrices(self.HORIZON)
        self.Ps_zmp, self.Pu_zmp = self.zmp_prediction_matrices(self.Ps_state, self.Pu_state, n=self.HORIZON)

    def columns(self, nf, with_lift, u=None, F=None, h=None):
        """Build a matrix over z = [u (N), F (nf), h (only if with_lift)] from column blocks.

        u: (rows, N), F: (rows, nf), h: (rows,) values for the h column. Missing blocks are zero.
        Example: columns(nf, True, h=[1.0]) is the row that selects h from z.
        """
        n = self.HORIZON
        rows = np.shape(u)[0] if u is not None else np.shape(F)[0] if F is not None else len(np.ravel(h))
        M = np.zeros((rows, n + nf + int(with_lift)))
        if u is not None:
            M[:, :n] = u
        if F is not None:
            M[:, n:n + nf] = F
        if h is not None:
            M[:, n + nf] = np.ravel(h)
        return M

    # ==========================================================================
    # Part 1  Prediction: future states and ZMPs are linear in s0 and u.
    # ==========================================================================
    def state_prediction_matrices(self, n=HORIZON):
        """Predict S = [c1, v1, c2, v2, ..., cn, vn] from s0 and accelerations u.

        Returns:
            Ps (2n, 2) and Pu (2n, n) with S = Ps @ s0 + Pu @ u.
            Rows 0::2 predict positions; rows 1::2 predict velocities.
        """
        Ps = np.zeros((2 * n, 2))
        Pu = np.zeros((2 * n, n))
        state_map = np.eye(2)
        input_map = np.zeros((2, n))
        for k in range(n):
            # Advance the maps from s[k] to s[k+1], including the new input u[k].
            state_map = self.A @ state_map
            input_map = self.A @ input_map
            input_map[:, k] += self.B
            Ps[2 * k:2 * k + 2] = state_map
            Pu[2 * k:2 * k + 2] = input_map
        return Ps, Pu

    def zmp_prediction_matrices(self, Ps_state, Pu_state, n):
        """Predict Z = [ZMP_1, ..., ZMP_n] = positions - (ZC/G) * u.

        Returns:
            Ps (n, 2) and Pu (n, n) with Z = Ps @ s0 + Pu @ u.
        """
        return Ps_state[0::2], Pu_state[0::2] - (self.ZC / self.G) * np.eye(n)

    # ==========================================================================
    # Part 2  Costs. Each returns (M, r): its error is M @ z - r (use self.columns).
    # ==========================================================================
    def zmp_reference(self, start_zmp, support_ticks, footstep_insets):
        """ZMP reference over the horizon, split as  zmp_reference + U @ F  (provided).

        The reference is a staircase: support_ticks[j] ticks on support j. Known supports sit
        at start_zmp; future support i sits at landing F[i] plus footstep_insets[i].
        Example: start_zmp 0.1, support_ticks [2, 2, 2], insets 0, F = [F1, F2]:
            [0.1, 0.1, F1, F1, F2, F2] = [0.1, 0.1, 0, 0, 0, 0] + U @ [F1, F2]

        Returns:
            zmp_reference (N,) and U (N, nf), U[k, i] = 1 if landing i carries the robot at tick k.
        """
        known = np.atleast_1d(start_zmp)
        nf = len(footstep_insets)
        ticks = np.asarray(support_ticks, dtype=int)
        zmp_reference = np.repeat(np.r_[known, footstep_insets], ticks, axis=0)
        supports = np.vstack([np.zeros((len(known), nf)), np.eye(nf)])
        return zmp_reference, np.repeat(supports, ticks, axis=0)

    def velocity_cost(self, state, v_ref, nf, with_lift, measured_speed=None):
        """Velocity tracking: error = predicted velocity - v_ref (N rows).

        Predicted velocity = Ps_v @ state + Pu_v @ u, with Ps_v, Pu_v the velocity rows (1::2) of
        the state prediction. When a real speed measurement arrives, measured_speed replaces the
        free response Ps_v @ state.
        """
        # Feedback changes only this cost's free response, never the planned state.
        state_vel = np.array(state, dtype=float, copy=True)
        if measured_speed is not None:
            state_vel[1] = measured_speed
        M = self.columns(nf, with_lift, u=self.Pu_state[1::2])
        r = v_ref - self.Ps_state[1::2] @ state_vel
        return M, r

    def zmp_cost(self, state, zmp_reference, U, with_lift):
        """ZMP tracking: error = predicted ZMP - (zmp_reference + U @ F)  (N rows)."""
        M = self.columns(U.shape[1], with_lift, u=self.Pu_zmp, F=-U)
        r = zmp_reference - self.Ps_zmp @ state
        return M, r

    def lift_speed_cost(self, measured_speed, measured_lift, target_speed, nf):
        """Real speed: error = measured_speed + B_LIFT * (h - measured_lift) - target_speed (1 row)."""
        M = self.columns(nf, True, h=[self.B_LIFT])
        r = np.array([target_speed - measured_speed + self.B_LIFT * measured_lift])
        return M, r

    def lift_change_cost(self, previous_lift, nf):
        """Swing-height change: error = h - previous_lift (1 row)."""
        return self.columns(nf, True, h=[1.0]), np.array([previous_lift])

    def lift_costs(self, nf):
        """Weighted lift terms of the forward plan (provided)."""
        if self.lift_sample is None:   # no measurement yet: hold the starting swing height
            return [(1.0, self.lift_change_cost(self.LIFT_START, nf))]
        measured_speed, measured_lift, target_speed = self.lift_sample
        return [(self.W_REAL, self.lift_speed_cost(measured_speed, measured_lift, target_speed, nf)),
                (self.W_LIFT, self.lift_change_cost(measured_lift, nf))]

    # ==========================================================================
    # Part 3  Constraints. Each returns LinearConstraint(A, lower, upper) on z.
    # ==========================================================================
    def support_contacts(self, gait):
        """Which feet are on the ground at each predicted tick (provided).

        Feet are numbered 0 = the foot that swings next, 1 = the current stance foot,
        2, 3, ... = the future landings F_1, F_2, ... Feet alternate between left and right.

        Returns:
            stance, other (N,): the two feet on the ground (other == stance in single support);
            left, right (N,): the left and the right foot of that pair.
        """
        stance, other = gait.support_indices(self.HORIZON)
        stance_is_left = SIDE[OTHER[gait.swing]] * (-1) ** (stance - 1) > 0
        left = np.where(stance_is_left, stance, other)
        right = np.where(stance_is_left, other, stance)
        return stance, other, left, right

    def zmp_constraint(self, state, rows, lower_feet, upper_feet, sole_min, sole_max,
                       known_feet, nf, with_lift):
        """Keep the predicted ZMP on the sole, relative to the feet on the ground.

        For each i:  sole_min + ZMP_MARGIN <= ZMP[rows[i]] - foot[lower_feet[i]]
                     ZMP[rows[i]] - foot[upper_feet[i]] <= sole_max - ZMP_MARGIN
        Feet 0 and 1 are known_feet (fixed positions); feet 2, 3, ... are the landings F (variables).
        """
        nk = len(known_feet)
        selectors = np.eye(nk + nf)
        free_zmp = self.Ps_zmp[rows] @ state

        def relative_to(feet):
            S = selectors[feet]
            C = self.columns(nf, with_lift, u=self.Pu_zmp[rows], F=-S[:, nk:])
            offset = free_zmp - S[:, :nk] @ known_feet
            return C, offset

        # In lateral double support, the lower and upper edges belong to different feet.
        C_lower, offset_lower = relative_to(lower_feet)
        C_upper, offset_upper = relative_to(upper_feet)
        unbounded = np.full(len(rows), np.inf)
        return LinearConstraint(
            np.vstack([C_lower, C_upper]),
            np.r_[sole_min + self.ZMP_MARGIN - offset_lower, -unbounded],
            np.r_[unbounded, sole_max - self.ZMP_MARGIN - offset_upper],
        )

    def footstep_constraint(self, stance_position, directions, nominal, tolerance, with_lift):
        """Step limits: nominal - tolerance <= directions[i] * (F_i - F_{i-1}) <= nominal + tolerance.

        F_0 = stance_position, the foot on the ground now. directions gives the sign of each step.
        """
        directions = np.asarray(directions)
        nf = len(directions)
        difference = directions[:, None] * (np.eye(nf) - np.eye(nf, k=-1))
        offset = np.zeros(nf)
        if nf:
            # The first difference contains the known current stance foot F_0.
            offset[0] = directions[0] * stance_position
        return LinearConstraint(
            self.columns(nf, with_lift, F=difference),
            nominal - tolerance + offset,
            nominal + tolerance + offset,
        )

    # ==========================================================================
    # Planning one axis (provided): costs + constraints, then solve.
    # ==========================================================================
    def plan_axis(self, axis, state, v_ref, gait, timing, contacts, measured_speed=None):
        """Build and solve the problem of one axis (0 = x, 1 = y); return its decision vector z."""
        n = self.HORIZON
        start_zmp, support_ticks, insets, sides = timing
        zmp_reference, U = self.zmp_reference(start_zmp[:, axis], support_ticks, insets[:, axis])
        nf = U.shape[1]
        forward = axis == 0
        with_lift = forward                     # the swing height belongs to the forward plan

        # Costs: (weight, (M, r)).
        velocity_weight = self.W_VEL_X if forward else self.W_VEL_Y
        costs = [(velocity_weight, self.velocity_cost(state, v_ref, nf, with_lift, measured_speed)),
                 (self.W_ZMP, self.zmp_cost(state, zmp_reference, U, with_lift))]
        if with_lift:
            costs += self.lift_costs(nf)

        # Constraints. Feet 0 and 1 are on the ground now.
        known_feet = np.array([gait.feet[gait.swing][axis], gait.feet[OTHER[gait.swing]][axis]])
        stance, other, left, right = contacts
        rows = np.arange(n)
        if forward:   # ZMP within the front-back extent of every foot on the ground
            double = stance != other
            rows, feet = np.r_[rows, rows[double]], np.r_[stance, other[double]]
            constraints = [self.zmp_constraint(state, rows, feet, feet, *SOLE_X, known_feet, nf, with_lift)]
        else:         # ZMP between the outer edges of the right and the left foot on the ground
            constraints = [self.zmp_constraint(state, rows, right, left, -SOLE_Y, SOLE_Y,
                                               known_feet, nf, with_lift)]
        if nf:
            if forward:   # any direction, at most MAX_STEP_LENGTH
                limits = (np.ones(nf), 0.0, self.MAX_STEP_LENGTH)
            else:         # alternate sides at the standing width
                limits = (sides, gait.width, self.STEP_WIDTH_TOLERANCE)
            constraints.append(self.footstep_constraint(known_feet[1], *limits, with_lift))
        if with_lift:
            constraints.append(LinearConstraint(self.columns(nf, True, h=[1.0]), *FOOT_LIFT_RANGE))

        return self.solve_axis(state, costs, constraints, nf, with_lift)

    def solve_axis(self, state, costs, constraints, nf, with_lift):
        """Stack the weighted costs into one least-squares problem and solve it (Part 3c).

        sum of w * ||M @ z - r||^2 = ||[sqrt(w) M; ...] @ z - [sqrt(w) r; ...]||^2
        """
        M = np.vstack([np.sqrt(weight) * Mi for weight, (Mi, ri) in costs])
        r = np.concatenate([np.sqrt(weight) * ri for weight, (Mi, ri) in costs])
        return self.solve_constrained(M, r, state, constraints, nf, with_lift)

    def solve_constrained(self, M, r, state, constraints, nf, with_lift):
        """Minimise ||M @ z - r||^2 subject to the constraints and the CoM limits (provided).

        The unconstrained least-squares solution is used when it already satisfies every limit;
        otherwise SLSQP solves the constrained problem. A trust-region fallback handles
        numerical degeneracy at active support and acceleration limits.
        """
        n = self.HORIZON
        # CoM limits: |u| <= MAX_ACCELERATION (bounds), |predicted velocity| <= MAX_VELOCITY.
        upper = np.r_[np.full(n, self.MAX_ACCELERATION), np.full(M.shape[1] - n, np.inf)]
        lower = -upper
        free_velocity = self.Ps_state[1::2] @ state
        velocity = self.columns(nf, with_lift, u=self.Pu_state[1::2])
        constraints = [*constraints, LinearConstraint(velocity, -self.MAX_VELOCITY - free_velocity,
                                                      self.MAX_VELOCITY - free_velocity)]
        tolerance = 1e-8   # accept floating-point error at an active limit

        def feasible(z):
            if not np.all((lower - tolerance <= z) & (z <= upper + tolerance)):
                return False
            return all(np.all((c.lb - tolerance <= c.A @ z) & (c.A @ z <= c.ub + tolerance))
                       for c in constraints)

        z = np.linalg.lstsq(M, r, rcond=None)[0]
        if feasible(z):
            return z

        # Scale each variable by its column norm so SLSQP sees similar sensitivities.
        scale = np.maximum(np.linalg.norm(M, axis=0), 1.0)
        scaled = M / scale

        def objective(x):
            residual = scaled @ x - r
            return 0.5 * (residual @ residual), scaled.T @ residual

        scaled_bounds = Bounds(lower * scale, upper * scale)
        scaled_constraints = [LinearConstraint(c.A / scale, c.lb, c.ub) for c in constraints]
        result = minimize(objective, z * scale, jac=True, method="SLSQP",
                          bounds=scaled_bounds, constraints=scaled_constraints,
                          options={"ftol": tolerance})
        z = result.x / scale
        if not result.success or not feasible(z):
            # SciPy 1.14 SLSQP can stall when successive active constraints differ
            # only by roundoff. Solve the SAME quadratic problem with its exact
            # Hessian; retain every bound and the original-unit feasibility check.
            hessian = scaled.T @ scaled
            result = minimize(objective, result.x, jac=True, hess=lambda x: hessian,
                              method="trust-constr", bounds=scaled_bounds,
                              constraints=scaled_constraints,
                              options={"gtol": 1e-10, "xtol": 1e-12,
                                       "barrier_tol": 1e-10, "maxiter": 500})
            z = result.x / scale
            if result.optimality > 1e-7:
                raise RuntimeError(f"Bounded MPC fallback did not converge: {result.message}")
        if not result.success or not feasible(z):
            raise RuntimeError(f"Bounded MPC solve failed: {result.message}")
        return z

    # ==========================================================================
    # Part 4  Receding horizon: plan both axes, apply only the first acceleration.
    # ==========================================================================
    def step(self, gait, speed_at, measured_speed=None):
        """One MPC step (DT seconds).

        Args:
            gait: Gait, for the current time and the support timing.
            speed_at: function t (s) -> target forward speed (m/s).
            measured_speed: last gait cycle's real forward speed (m/s), only on the tick it arrives.

        Returns:
            (x, y) where the swing foot should land, or None if no landing is planned yet.
        """
        n = self.HORIZON
        v_ref_x = np.array([speed_at(gait.time + self.DT * k) for k in range(1, n + 1)])
        if measured_speed is not None:   # pair the measurement with the lift that produced it
            self.lift_sample = (measured_speed, self.lift, speed_at(gait.time))

        timing = gait.support_horizon(n)
        contacts = self.support_contacts(gait)
        z_x = self.plan_axis(0, self.state_x, v_ref_x, gait, timing, contacts, measured_speed)
        z_y = self.plan_axis(1, self.state_y, np.zeros(n), gait, timing, contacts)

        self.acceleration = np.array([z_x[0], z_y[0]])
        self.state_x = self.A @ self.state_x + self.B * self.acceleration[0]
        self.state_y = self.A @ self.state_y + self.B * self.acceleration[1]
        if measured_speed is not None:
            self.lift = float(z_x[-1])
        if len(z_y) == n:
            return None
        return z_x[n], z_y[n]

    # ---- Plan outputs, read by the simulation ----
    def com(self):
        """Planned CoM (x, y) in m."""
        return np.array([self.state_x[0], self.state_y[0]])

    def zmp(self):
        """Planned ZMP (x, y) in m."""
        return self.com() - (self.ZC / self.G) * self.acceleration


def check_prediction_matrices():
    """Compare state and ZMP predictions with stepping the LIPM 10 times."""
    mpc = WalkingMPC((0.0, 0.0))
    zmp_reference, U = mpc.zmp_reference(0.1, [2, 2, 2], np.zeros(2))
    assert np.allclose(zmp_reference + U @ [0.2, 0.3], [0.1, 0.1, 0.2, 0.2, 0.3, 0.3]), "ZMP reference is wrong"
    rng = np.random.default_rng(0)
    s0, u = rng.normal(size=2), rng.normal(size=10)
    Ps_state, Pu_state = mpc.state_prediction_matrices(10)
    Ps_zmp, Pu_zmp = mpc.zmp_prediction_matrices(Ps_state, Pu_state, n=10)
    s, states, zmps = s0.copy(), [], []
    for acceleration in u:
        s = mpc.A @ s + mpc.B * acceleration
        states.extend(s)
        zmps.append(s[0] - (mpc.ZC / mpc.G) * acceleration)
    assert np.allclose(Ps_state @ s0 + Pu_state @ u, states), "State prediction matrices are wrong"
    assert np.allclose(Ps_zmp @ s0 + Pu_zmp @ u, zmps), "ZMP prediction matrices are wrong"
    print("PASS: state and ZMP prediction matrices match the LIPM")


SPEED_KEYS = {265: +0.01, 264: -0.01, 32: None}      # Up, Down, Space (None = slowest)
SPEED_RANGE = (0.01, 0.08)                          # m/s, viewer command range
TRAJECTORY_COLUMNS = (
    "time", "target_speed", "plan_speed", "plan_com_x", "plan_com_y",
    "plan_zmp_x", "plan_zmp_y", "real_com_x", "real_com_y", "foot_lift",
    "plan_speed_y", "plan_acc_x", "plan_acc_y", "real_cycle_speed",
)


def run(name, speed=0.05, profile=None, seconds=12.0, viewer=True):
    """Walk and save outputs/<name>/trajectory.csv and result.json.

    Args:
        name: output folder.
        speed: target speed (m/s), or profile: list of (start time s, speed m/s).
        seconds: duration without the viewer; with the viewer, walk until it is closed.
        viewer: open the MuJoCo viewer; the arrow keys change the speed.

    Returns:
        The result dictionary (also printed).
    """
    dt = WalkingMPC.DT
    robot = WalkingRobot()
    gait = Gait(robot.feet_xy["left"], robot.feet_xy["right"], dt)
    mpc = WalkingMPC(robot.com0[:2])
    keyboard_speed = None

    def speed_at(t):
        if t < STAND_TIME:
            return 0.0
        if keyboard_speed is not None:
            return keyboard_speed
        if profile is None:
            return speed
        return next((s for t0, s in reversed(profile) if t0 <= t + 1e-9), speed)

    def on_key(key):
        nonlocal keyboard_speed
        if key in SPEED_KEYS:
            change = SPEED_KEYS[key]
            current = speed_at(max(gait.time, STAND_TIME))
            new = SPEED_RANGE[0] if change is None else current + change
            keyboard_speed = round(float(np.clip(new, *SPEED_RANGE)), 3)
            print(f"Target speed: {keyboard_speed:.2f} m/s")

    window = robot.open_viewer(on_key) if viewer else None
    total_ticks = round(seconds / dt)

    rows, fallen, zmp_outside = [], False, 0.0
    cycle_ticks = round(2 * STEP_TIME / dt)
    cycle_start = None
    measured_speed = None
    last_measured_speed = None
    while window.is_running() if window is not None else gait.tick < total_ticks:
        started = time.perf_counter()

        gait.update()
        footstep = mpc.step(gait, speed_at, measured_speed)
        if footstep is not None:
            gait.target = np.asarray(footstep, float)
        gait.lift = mpc.lift
        zmp = mpc.zmp()
        if gait.single_support():
            zmp_outside = max(zmp_outside, gait.zmp_outside_support(zmp))

        feet, lift = gait.foot_targets()
        real_com, upright = robot.follow(mpc.com(), feet, lift,
                                         min(gait.time / STAND_TIME, 1), dt)
        fallen = bool(upright < 0.7 or real_com[2] < 0.12)
        gait.tick += 1
        target = speed_at(gait.time)

        # Pass fresh cycle measurements to the next MPC solve.
        measured_speed = None
        walking_ticks = gait.tick - round(STAND_TIME / dt)
        if walking_ticks > 0 and walking_ticks % cycle_ticks == 0:
            if cycle_start is not None:
                start_time, start_x = cycle_start
                measured_speed = (real_com[0] - start_x) / (gait.time - start_time)
                last_measured_speed = measured_speed
            cycle_start = (gait.time, real_com[0])
        logged_speed = np.nan if measured_speed is None else measured_speed
        rows.append([gait.time, target, mpc.state_x[1], *mpc.com(), *zmp,
                     *real_com[:2], gait.lift, mpc.state_y[1], *mpc.acceleration, logged_speed])

        if window is not None:
            window.cam.lookat[:] = robot.data.xpos[robot.base] + [0, 0, 0.07]
            real = f"{last_measured_speed:.3f}" if last_measured_speed is not None else "-"
            if hasattr(window, "set_texts"):
                window.set_texts((None, None, "Target speed (Up/Down/Space)\nReal speed (last cycle)",
                                  f"{target:.3f} m/s\n{real} m/s"))
            elif measured_speed is not None:  # MuJoCo 3.2.x has no viewer text overlay API.
                print(f"Target speed: {target:.3f} m/s; real speed: {real} m/s")
            window.sync()
            time.sleep(max(0.0, dt - (time.perf_counter() - started)))
        if fallen:
            break
    if window is not None:
        window.close()

    log = np.array(rows).reshape(-1, len(TRAJECTORY_COLUMNS))
    full_run = viewer or len(log) == total_ticks
    return _save_results(name, log, mpc, cycle_ticks, robot.com0[0], zmp_outside, fallen, full_run)


def _save_results(name, log, mpc, cycle_ticks, initial_x, zmp_outside, fallen, full_run):
    """Score gait-cycle speeds after settling and save the trajectory and summary."""
    data = dict(zip(TRAJECTORY_COLUMNS, log.T))
    t, target = data["time"], data["target_speed"]
    target_changed = np.diff(target, prepend=np.nan) != 0
    last_change = np.maximum.accumulate(np.where(target_changed, t, -np.inf))

    # Compare planned cycle averages one second after a target change.
    plan_rmse = None
    if len(t):
        average = np.convolve(data["plan_speed"], np.ones(cycle_ticks) / cycle_ticks)[:len(t)]
        steady = (t - last_change >= 1.0 - 1e-9) & (np.arange(len(t)) >= cycle_ticks - 1)
        if steady.any():
            plan_rmse = float(np.sqrt(np.mean((average[steady] - target[steady]) ** 2)))

    # Compare measured cycle speeds two seconds after a target change.
    real_speed = data["real_cycle_speed"]
    settled = np.isfinite(real_speed) & (t >= last_change + 2.0)
    real_rmse = float(np.sqrt(np.mean((real_speed[settled] - target[settled]) ** 2))) if settled.any() else None
    result = {
        "seconds": round(float(t[-1]), 2) if len(t) else 0.0,
        "plan_peak_velocity_m_s": [float(np.max(np.abs(data[key]), initial=0))
                                   for key in ("plan_speed", "plan_speed_y")],
        "plan_peak_acceleration_m_s2": [float(np.max(np.abs(data[key]), initial=0))
                                       for key in ("plan_acc_x", "plan_acc_y")],
        "plan_speed_rmse_m_s": plan_rmse,
        "plan_zmp_outside_sole_mm": 1000 * zmp_outside,
        "robot_fallen": fallen,
        "real_speed_rmse_m_s": real_rmse,
        "robot_distance_m": float(data["real_com_x"][-1] - initial_x) if len(t) else 0.0,
        "passed": (full_run and not fallen and zmp_outside < 0.005
                   and plan_rmse is not None and plan_rmse < 0.005
                   and real_rmse is not None and real_rmse < 0.015),
    }
    output = Path(__file__).parent / "outputs" / name
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "trajectory.csv", log, delimiter=",", comments="", header=",".join(TRAJECTORY_COLUMNS))
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main(name):
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=0.05, help="target speed (m/s)")
    parser.add_argument("--profile", nargs="+", metavar="TIME:SPEED", help="e.g. 1:0.03 5:0.08")
    parser.add_argument("--seconds", type=float, default=12.0, help="duration without the viewer")
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--name", help="output folder name")
    args = parser.parse_args()
    profile = [tuple(map(float, p.split(":"))) for p in args.profile] if args.profile else None
    check_prediction_matrices()
    run(args.name or name, args.speed, profile, args.seconds, args.viewer)


if __name__ == "__main__":
    main("mpc")
