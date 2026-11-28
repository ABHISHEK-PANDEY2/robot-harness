"""Inverse kinematics for the 5-DoF SO-101 arm.

The arm cannot reach arbitrary 6D poses, so a target is:
    position (x, y, z)   tool centre point (TCP) in the world frame, metres
    pitch                angle of the tool axis below horizontal, radians
                         (0 = pointing straight out, pi/2 = pointing straight down)
    roll                 wrist_roll joint angle, radians (spins the jaws about the tool axis)

The heading (yaw) of the tool axis is not free: it follows shoulder_pan.

Method: wrist_roll is set directly from `roll`. The remaining four joints
(pan, lift, elbow, wrist_flex) are solved numerically with damped least squares
on 4 residuals: 3 for position, 1 for pitch. The pitch residual is the rotation
error about the horizontal axis perpendicular to the arm's plane, which stays
well-conditioned even for a straight-down approach.
"""

from __future__ import annotations

import mujoco
import numpy as np

from server.scene import ARM_JOINTS, TCP_SITE

SOLVE_JOINTS = ARM_JOINTS[:4]   # pan, lift, elbow, wrist_flex
POS_TOL = 0.002                 # metres: worst error still accepted as "reached"
PITCH_TOL = np.deg2rad(1.5)     # radians
# Iterate to a much tighter error. Stopping at the loose tolerance would leave the
# joints frozen for a few samples and then jump: a staircase that the speed check
# rejects no matter how long the move takes.
CONVERGE_POS = 1e-4             # metres
CONVERGE_PITCH = np.deg2rad(0.05)
MAX_ITERS = 150
DAMPING = 1e-3


class IK:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)  # private scratch data: never touches the live sim
        self.site = model.site(TCP_SITE).id
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dofadr = np.array([model.joint(j).dofadr[0] for j in SOLVE_JOINTS])
        self.lo = np.array([model.joint(j).range[0] for j in ARM_JOINTS])
        self.hi = np.array([model.joint(j).range[1] for j in ARM_JOINTS])
        self.pan_origin = model.body("shoulder").pos[:2].copy()  # pan axis in the xy plane
        # Which way does positive shoulder_pan turn the arm? (+1 = towards +y.)
        # Probed from the model rather than assumed.
        probe = np.zeros(5)
        probe[0] = 0.3
        self.pan_sign = 1.0 if self.forward(probe)[0][1] > 0 else -1.0

    # ------------------------------------------------------------ kinematics
    def forward(self, q5: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Joint angles -> (tcp position, pitch, roll)."""
        self._set(q5)
        pos = self.data.site_xpos[self.site].copy()
        axis = self.data.site_xmat[self.site].reshape(3, 3)[:, 0]  # tool axis = site x
        # Signed pitch in the arm's vertical plane (same heading the solver uses).
        # Past vertical (tool tipped back toward the base) reads > 90 deg; arcsin
        # alone would fold that back below 90 and make the planner's first step jump.
        d = pos[:2] - self.pan_origin
        heading = np.array([np.cos(np.arctan2(d[1], d[0])), np.sin(np.arctan2(d[1], d[0]))])
        pitch = float(np.arctan2(-axis[2], axis[:2] @ heading))
        return pos, pitch, float(q5[4])

    def _set(self, q5: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    # ----------------------------------------------------------------- solve
    def solve(self, pos, pitch: float, roll: float, seed: np.ndarray) -> np.ndarray | None:
        """Return 5 joint angles reaching the target, or None if unreachable.

        Tries the seed first (keeps motion smooth), then a few generic starts.
        """
        if not (self.lo[4] <= roll <= self.hi[4]):
            return None
        pos = np.asarray(pos, float)
        q = self._solve_from(pos, pitch, roll, np.array(seed, float))
        if q is not None:
            return q  # the seed converged: prefer it for continuity
        pan = self.pan_sign * np.arctan2(pos[1], pos[0] - self.pan_origin[0])
        best = None
        for lift, elbow, wflex in [(0.0, 0.0, 1.0), (-0.8, 0.8, 1.2), (0.6, -0.6, 1.4), (-1.2, 1.2, 0.5)]:
            q = self._solve_from(pos, pitch, roll, np.array([pan, lift, elbow, wflex, roll]))
            if q is not None and (best is None or np.linalg.norm(q - seed) < np.linalg.norm(best - seed)):
                best = q
        return best

    def _solve_from(self, target, pitch, roll, q) -> np.ndarray | None:
        q = q.copy()
        q[4] = roll
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        for _ in range(MAX_ITERS):
            self._set(q)
            p = self.data.site_xpos[self.site]
            axis = self.data.site_xmat[self.site].reshape(3, 3)[:, 0]

            # Desired tool axis: same heading as the current TCP, requested pitch.
            d = p[:2] - self.pan_origin
            yaw = np.arctan2(d[1], d[0])
            target_axis = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
            n = np.array([-np.sin(yaw), np.cos(yaw), 0.0])  # rotating about n changes pitch

            err = np.concatenate([target - p, [n @ np.cross(axis, target_axis)]])
            if np.linalg.norm(err[:3]) < CONVERGE_POS and abs(err[3]) < CONVERGE_PITCH:
                return q

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dofadr], n @ jacr[:, self.dofadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(4), err)
            q[:4] = np.clip(q[:4] + np.clip(dq, -0.2, 0.2), self.lo[:4], self.hi[:4])
        # Not fully converged (e.g. pinned at a joint limit): accept if close enough.
        if np.linalg.norm(err[:3]) < POS_TOL and abs(err[3]) < PITCH_TOL:
            return q
        return None
