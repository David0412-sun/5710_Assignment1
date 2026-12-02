"""The MuJoCo robot: places its legs (inverse kinematics) so its body and feet follow a plan."""
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from playground.open_duck_mini_v2.constants import FLAT_TERRAIN_XML

LEAN = 0.01   # m, body held this far ahead of the planned CoM (keeps the real robot balanced)
LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")


class WalkingRobot:
    """The robot standing in MuJoCo.

    Attributes:
        com0: standing CoM position (3,) in m.
        feet_xy: {"left", "right"} -> standing foot (x, y) in m.
    """

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(FLAT_TERRAIN_XML))
        self.model.opt.iterations = self.model.opt.ls_iterations = 10   # accurate contacts
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.data.ctrl[:] = self.model.key("home").ctrl
        for _ in range(500):                                             # settle for 1 s
            mujoco.mj_step(self.model, self.data)

        self.joints, self.dofs, self.motors = {}, {}, {}   # leg indices in qpos, qvel, ctrl
        for p in ("left", "right"):
            names = [f"{p}_{j}" for j in LEG_JOINTS]
            ids = [self.model.joint(n).id for n in names]
            self.joints[p] = self.model.jnt_qposadr[ids]
            self.dofs[p] = self.model.jnt_dofadr[ids]
            self.motors[p] = [self.model.actuator(n).id for n in names]
        self.base = self.model.body("base").id
        self.kinematics = mujoco.MjData(self.model)        # scratch data for leg kinematics
        self.motor_targets = self.data.ctrl.copy()

        base0 = self.data.xpos[self.base].copy()
        self.feet_standing = {p: self._foot_pose(p, self.data.qpos[self.joints[p]])[0]
                              for p in ("left", "right")}   # foot poses relative to the base
        self.com0 = self.data.subtree_com[0].copy()
        self.com_offset = self.com0 - base0
        self.feet_xy = {p: base0[:2] + self.feet_standing[p][:2, 3] for p in ("left", "right")}

    def follow(self, com_xy, feet_xy, lift, lean_fraction, duration):
        """Move the legs so the CoM and feet match the plan, then simulate `duration` s.

        Args:
            com_xy: planned CoM (x, y) in m.
            feet_xy, lift: {foot: (x, y) in m}, {foot: lift height in m}.
            lean_fraction: 0..1, how much of LEAN to apply (faded in while standing).
            duration: simulated time (s).

        Returns:
            Measured CoM (3,) in m, and uprightness (1 = vertical, < 0.7 = fallen).
        """
        base_xy = np.array([com_xy[0] + LEAN * lean_fraction, com_xy[1]]) - self.com_offset[:2]
        # Turn the feet with the body's heading, so the hip-yaw joints turn the body back.
        R = self.data.xmat[self.base].reshape(3, 3)
        heading = Rotation.from_euler("z", np.arctan2(R[1, 0], R[0, 0])).as_matrix()
        for p in ("left", "right"):
            target = self.feet_standing[p].copy()
            target[:2, 3] = feet_xy[p] - base_xy
            target[2, 3] += lift[p]
            target[:3, :] = heading @ target[:3, :]
            leg = self.motors[p]
            self.motor_targets[leg] = self._inverse_kinematics(p, target, self.motor_targets[leg])

        self.data.ctrl[:] = self.motor_targets
        for _ in range(round(duration / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        return self.data.subtree_com[0].copy(), float(R[2, 2])

    def open_viewer(self, key_callback=None):
        """Open the MuJoCo viewer (macOS: run with mjpython); key_callback(key) gets key presses."""
        import mujoco.viewer
        window = mujoco.viewer.launch_passive(self.model, self.data, key_callback=key_callback,
                                              show_left_ui=False, show_right_ui=False)
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 0.9, 135, -15
        return window

    def _foot_pose(self, p, q_leg):
        """Foot pose (4x4, base frame) and Jacobian (6x5) for leg joint angles q_leg (5,)."""
        k = self.kinematics
        k.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]                  # base at the origin
        k.qpos[self.joints[p]] = q_leg
        mujoco.mj_kinematics(self.model, k)
        mujoco.mj_comPos(self.model, k)
        site = self.model.site(f"{p}_foot").id
        pose = np.eye(4)
        pose[:3, :3] = k.site_xmat[site].reshape(3, 3)
        pose[:3, 3] = k.site_xpos[site]
        jac_pos, jac_rot = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, k, jac_pos, jac_rot, site)
        return pose, np.vstack([jac_pos[:, self.dofs[p]], jac_rot[:, self.dofs[p]]])

    def _inverse_kinematics(self, p, target, q):
        """Leg joint angles (5,) for a target foot pose (4x4, base frame), starting from q.

        Damped least squares. A 5-joint leg cannot match all 6 pose values, so
        orientation errors are weighted 0.1.
        """
        weight = np.array([1, 1, 1, 0.1, 0.1, 0.1])
        for _ in range(20):
            pose, J = self._foot_pose(p, q)
            rotation_error = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
            error = weight * np.r_[target[:3, 3] - pose[:3, 3], rotation_error]
            if np.linalg.norm(error) < 1e-6:
                break
            J = weight[:, None] * J
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), error)
        return q
