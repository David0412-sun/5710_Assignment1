"""MPC regression checks against direct motion and geometric constraints.

Run from the repository root:
    python -m unittest assignments.assignment_2_mpc.test_model_predictive_control -v
"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from assignments.assignment_2_mpc import model_predictive_control as mpc_module
from assignments.assignment_2_mpc.model_predictive_control import WalkingMPC


def rollout(state, accelerations, dt, height, gravity):
    """Integrate constant acceleration without using the prediction matrices."""
    position, velocity = state
    states, zmps = [], []
    for acceleration in accelerations:
        position += velocity * dt + 0.5 * acceleration * dt**2
        velocity += acceleration * dt
        states.append([position, velocity])
        zmps.append(position - height * acceleration / gravity)
    return np.asarray(states), np.asarray(zmps)


class WalkingMPCTest(unittest.TestCase):
    def setUp(self):
        self.mpc = WalkingMPC((0.03, -0.01))
        self.rng = np.random.default_rng(5710)

    def motion(self, state, accelerations):
        return rollout(state, accelerations, self.mpc.DT, self.mpc.ZC, self.mpc.G)

    def test_predictions_match_direct_motion_for_multiple_horizons(self):
        state = np.array([0.21, -0.07])
        for n in (1, 10, self.mpc.HORIZON):
            with self.subTest(n=n):
                acceleration = self.rng.uniform(-2, 2, n)
                expected_states, expected_zmp = self.motion(state, acceleration)
                Ps, Pu = self.mpc.state_prediction_matrices(n)
                Psz, Puz = self.mpc.zmp_prediction_matrices(Ps, Pu, n)
                self.assertEqual(Ps.shape, (2 * n, 2))
                self.assertEqual(Pu.shape, (2 * n, n))
                np.testing.assert_allclose(Ps @ state + Pu @ acceleration,
                                           expected_states.ravel(), atol=1e-12)
                np.testing.assert_allclose(Psz @ state + Puz @ acceleration,
                                           expected_zmp, atol=1e-12)

    def test_velocity_cost_uses_measurement_without_changing_planned_state(self):
        state = np.array([0.21, 0.07])
        original = state.copy()
        n = self.mpc.HORIZON
        acceleration = self.rng.uniform(-0.2, 0.2, n)
        target = np.linspace(0.02, 0.08, n)
        for nf, with_lift in ((0, False), (2, True)):
            decision = np.r_[acceleration, np.full(nf, 0.3), [0.04] if with_lift else []]
            for measurement in (None, 0.0, 0.031):
                with self.subTest(nf=nf, measured=measurement):
                    initial = [state[0], state[1] if measurement is None else measurement]
                    expected, _ = self.motion(initial, acceleration)
                    M, r = self.mpc.velocity_cost(state, target, nf, with_lift, measurement)
                    np.testing.assert_allclose(M @ decision - r, expected[:, 1] - target,
                                               atol=1e-12)
                    np.testing.assert_array_equal(state, original)

    def test_zmp_cost_matches_position_relative_to_reference_foot(self):
        state = np.array([0.12, 0.04])
        n = self.mpc.HORIZON
        acceleration = self.rng.uniform(-0.5, 0.5, n)
        _, zmps = self.motion(state, acceleration)
        for nf, with_lift in ((0, False), (2, True)):
            U = np.zeros((n, nf))
            reference = np.full(n, 0.11)
            landings = np.array([0.14, 0.17])[:nf]
            if nf:
                U[10:25, 0] = 1
                U[25:, 1] = 1
                reference[10:] = -0.02
            expected_reference = reference.copy()
            if nf:
                expected_reference[10:25] += landings[0]
                expected_reference[25:] += landings[1]
            decision = np.r_[acceleration, landings, [0.037] if with_lift else []]
            M, r = self.mpc.zmp_cost(state, reference, U, with_lift)
            np.testing.assert_allclose(M @ decision - r, zmps - expected_reference,
                                       atol=1e-12)

    def test_lift_residuals_have_physical_speed_and_height_units(self):
        nf = 2
        measured_speed, measured_lift, target, height = 0.025, 0.034, 0.06, 0.038
        decision = np.r_[self.rng.normal(size=self.mpc.HORIZON + nf), height]
        M, r = self.mpc.lift_speed_cost(measured_speed, measured_lift, target, nf)
        expected = measured_speed + self.mpc.B_LIFT * (height - measured_lift) - target
        self.assertEqual(r.shape, (1,))
        np.testing.assert_allclose(M @ decision - r, [expected], atol=1e-12)
        M, r = self.mpc.lift_change_cost(measured_lift, nf)
        self.assertEqual(r.shape, (1,))
        np.testing.assert_allclose(M @ decision - r, [height - measured_lift], atol=1e-12)

    def test_zmp_constraint_slacks_match_actual_sole_edges(self):
        state = np.array([0.12, -0.03])
        acceleration = self.rng.uniform(-0.5, 0.5, self.mpc.HORIZON)
        _, zmps = self.motion(state, acceleration)
        known_feet = np.array([0.04, 0.15])
        rows = np.array([0, 4, 4, 20, 41])  # Repeated rows occur in double support.
        for nf, with_lift in ((0, False), (2, True)):
            with self.subTest(nf=nf):
                future_feet = np.array([0.09, 0.20])[:nf]
                all_feet = np.r_[known_feet, future_feet]
                lower_feet = np.array([0, 1, 0, 2 if nf else 1, 2 if nf else 0])
                upper_feet = np.array([1, 1, 1, 3 if nf else 1, 3 if nf else 1])
                decision = np.r_[acceleration, future_feet, [0.04] if with_lift else []]
                constraint = self.mpc.zmp_constraint(
                    state, rows, lower_feet, upper_feet, -0.02, 0.02,
                    known_feet, nf, with_lift,
                )
                values = constraint.A @ decision
                count = len(rows)
                lower_slack = zmps[rows] - all_feet[lower_feet] + 0.02 - self.mpc.ZMP_MARGIN
                upper_slack = 0.02 - self.mpc.ZMP_MARGIN - (zmps[rows] - all_feet[upper_feet])
                np.testing.assert_allclose(values[:count] - constraint.lb[:count],
                                           lower_slack, atol=1e-12)
                np.testing.assert_allclose(constraint.ub[count:] - values[count:],
                                           upper_slack, atol=1e-12)
                self.assertTrue(np.isposinf(constraint.ub[:count]).all())
                self.assertTrue(np.isneginf(constraint.lb[count:]).all())

    def test_footstep_bounds_match_signed_displacements_from_stance(self):
        for directions, stance, landings, nominal, tolerance in (
            ([1], 0.37, [0.40], 0.0, 0.04),
            ([1, 1, 1], 0.37, [0.40, 0.35, 0.36], 0.0, 0.04),
            ([-1, 1, -1], 0.05, [-0.05, 0.05, -0.08], 0.10, 0.01),
        ):
            with self.subTest(directions=directions):
                nf = len(directions)
                decision = np.r_[self.rng.normal(size=self.mpc.HORIZON), landings, 0.04]
                constraint = self.mpc.footstep_constraint(
                    stance, directions, nominal, tolerance, True,
                )
                displacements = np.asarray(directions) * np.diff(np.r_[stance, landings])
                np.testing.assert_allclose(constraint.A @ decision - constraint.lb,
                                           displacements - (nominal - tolerance), atol=1e-12)
                np.testing.assert_allclose(constraint.ub - constraint.A @ decision,
                                           nominal + tolerance - displacements, atol=1e-12)

    def test_step_advances_only_first_control_without_future_landing(self):
        n = self.mpc.HORIZON
        x_plan, y_plan = np.zeros(n + 1), np.zeros(n)
        x_plan[0], y_plan[0], x_plan[-1] = 0.2, -0.1, 0.041
        gait = SimpleNamespace(time=0.0, support_horizon=lambda count: None)
        old_x, old_y, old_lift = self.mpc.state_x.copy(), self.mpc.state_y.copy(), self.mpc.lift
        with patch.object(self.mpc, "support_contacts", return_value=None), \
             patch.object(self.mpc, "plan_axis", side_effect=[x_plan, y_plan]):
            landing = self.mpc.step(gait, lambda t: 0.05)
        self.assertIsNone(landing)
        np.testing.assert_allclose(self.mpc.state_x, self.motion(old_x, [0.2])[0][0])
        np.testing.assert_allclose(self.mpc.state_y, self.motion(old_y, [-0.1])[0][0])
        np.testing.assert_array_equal(self.mpc.acceleration, [0.2, -0.1])
        self.assertEqual(self.mpc.lift, old_lift)

    def test_step_pairs_zero_measurement_with_old_lift_then_holds_new_lift(self):
        n = self.mpc.HORIZON
        x_plan, y_plan = np.zeros(n + 2), np.zeros(n + 1)
        x_plan[n], y_plan[n], x_plan[-1] = 0.12, -0.06, 0.038
        gait = SimpleNamespace(time=2.12, support_horizon=lambda count: None)
        self.mpc.state_x[1] = 0.07
        old_x = self.mpc.state_x.copy()
        old_lift = self.mpc.lift
        with patch.object(self.mpc, "support_contacts", return_value=None), \
             patch.object(self.mpc, "plan_axis", side_effect=[x_plan, y_plan]) as planner:
            landing = self.mpc.step(gait, lambda t: 0.05, measured_speed=0.0)
        np.testing.assert_allclose(landing, [0.12, -0.06])
        np.testing.assert_allclose(self.mpc.state_x, self.motion(old_x, [0.0])[0][0])
        self.assertEqual(self.mpc.lift_sample, (0.0, old_lift, 0.05))
        self.assertEqual(planner.call_args_list[0].args[-1], 0.0)
        self.assertEqual(self.mpc.lift, 0.038)
        x_plan[-1] = 0.041
        with patch.object(self.mpc, "support_contacts", return_value=None), \
             patch.object(self.mpc, "plan_axis", side_effect=[x_plan, y_plan]):
            self.mpc.step(gait, lambda t: 0.05)
        self.assertEqual(self.mpc.lift, 0.038)
        self.assertEqual(self.mpc.lift_sample, (0.0, old_lift, 0.05))

    def test_fallback_recovers_constrained_optimum_without_relaxing_bounds(self):
        n = self.mpc.HORIZON
        M = np.eye(n)
        target = np.zeros(n)
        target[:2] = [1.0, -5.0]
        # The unique optimum clips u0 to 0.05 and u1 to the acceleration limit.
        # All resulting planned velocities remain strictly within their bounds.
        limit = LinearConstraint(np.eye(n)[0:1], -np.inf, 0.05)
        methods = []

        def fail_slsqp_only(objective, initial, **kwargs):
            methods.append(kwargs["method"])
            if kwargs["method"] == "SLSQP":
                return SimpleNamespace(success=False, x=initial, message="forced SLSQP failure")
            return minimize(objective, initial, **kwargs)

        with patch.object(mpc_module, "minimize", side_effect=fail_slsqp_only):
            solution = self.mpc.solve_constrained(
                M, target, np.zeros(2), [limit], nf=0, with_lift=False,
            )
        expected = np.zeros(n)
        expected[:2] = [0.05, -self.mpc.MAX_ACCELERATION]
        self.assertEqual(methods, ["SLSQP", "trust-constr"])
        np.testing.assert_allclose(solution, expected, atol=2e-5)
        self.assertLessEqual(solution[0], 0.05 + 1e-8)
        self.assertLessEqual(np.max(np.abs(solution)), self.mpc.MAX_ACCELERATION + 1e-8)
        states, _ = self.motion(np.zeros(2), solution)
        self.assertLessEqual(np.max(np.abs(states[:, 1])), self.mpc.MAX_VELOCITY + 1e-8)

    def test_old_viewer_without_overlay_logs_cycle_speed_and_saves_results(self):
        class OldViewer:
            def __init__(self):
                self.frames = 0
                self.closed = False
                self.cam = SimpleNamespace(lookat=np.zeros(3))

            def is_running(self):
                return self.frames < 108  # 2.16 s: includes the first speed measurement.

            def sync(self):
                self.frames += 1

            def close(self):
                self.closed = True

        window = OldViewer()

        class TrackingRobot:
            def __init__(self):
                self.com0 = np.array([0.0, 0.0, 0.205])
                self.feet_xy = {"left": np.array([0.0, 0.05]),
                                "right": np.array([0.0, -0.05])}
                self.data = SimpleNamespace(xpos=np.zeros((1, 3)))
                self.base = 0

            def open_viewer(self, key_callback):
                return window

            def follow(self, com_xy, feet, lift, lean_fraction, duration):
                return np.r_[com_xy, 0.205], 1.0

        class FixedSpeedPlan:
            DT = 0.02

            def __init__(self, com_xy):
                self.state_x = np.array([com_xy[0], 0.0])
                self.state_y = np.array([com_xy[1], 0.0])
                self.acceleration = np.zeros(2)
                self.lift = 0.034

            def step(self, gait, speed_at, measured_speed):
                self.state_x[1] = speed_at(gait.time + self.DT)
                self.state_x[0] += self.state_x[1] * self.DT
                return None

            def com(self):
                return np.array([self.state_x[0], self.state_y[0]])

            def zmp(self):
                return self.com()

        output = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="mpc-viewer-test-") as temporary:
            destination = Path(temporary) / "legacy_viewer"
            with patch.object(mpc_module, "WalkingRobot", TrackingRobot), \
                 patch.object(mpc_module, "WalkingMPC", FixedSpeedPlan), \
                 patch.object(mpc_module.time, "sleep"), redirect_stdout(output):
                result = mpc_module.run(str(destination), viewer=True)
            saved = json.loads((destination / "result.json").read_text())
            trajectory = np.genfromtxt(destination / "trajectory.csv", delimiter=",", names=True)
            self.assertEqual(saved, result)
            self.assertEqual(len(trajectory), 108)
            samples = trajectory["real_cycle_speed"]
            np.testing.assert_allclose(samples[np.isfinite(samples)], [0.05], atol=1e-12)
        self.assertTrue(window.closed)
        self.assertFalse(hasattr(window, "set_texts"))
        self.assertIn("Target speed: 0.050 m/s; real speed: 0.050 m/s", output.getvalue())


if __name__ == "__main__":
    unittest.main()
