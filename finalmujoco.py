"""
Acrobot -- Stage 2: Multi-Hop Swing-Up Gait with Realistic Grippers
===================================================================
File: test_mujoco_visual_grippers.py

Key Features:
  1. ZOOMED CAMERA: distance=1.35m, smoothly tracks the active anchor peg.
  2. X-Z PLANE GRIPPER JAWS: golden claws scissor-animate in the plane of
     motion (open wide when swinging, clamp shut on peg approach).
  3. NO TELEPORT CATCH: compliant equality constraints (solref="0.03 1")
     settle smoothly without snapping qpos.
  4. ACCURATE INERTIA: density="0" on all visual-only geoms preserves exact
     rest-hang energy (3.676 J).
  5. MULTI-HOP CONTROL:
     - Hop 0: builds energy from dead-hang with >= MIN_PUMPS_HOP0 pumps.
     - Odd hops (Hand B anchored, e.g. Hop 2): applies a brief opposite-direction
       angular push (HOP2_PUSH_TORQUE) so Hand A swings cleanly to the next peg.
     - Even hops (Hand A anchored, e.g. Hop 3): coasts and pumps only if energy
       drops below target.
"""

import argparse
import csv
import math
import time
from collections import deque
import numpy as np
import mujoco

# ----------------------------------------------------------------------
# HARDWARE PARAMETERS
# ----------------------------------------------------------------------
RAIL_LENGTH = 6.0
RAIL_HEIGHT = 1.0
LINK_LENGTH = 0.125
LINK_RADIUS = 0.015
LINK_MASS = 0.25
HOLD_SPACING = 0.15

SHOULDER_DAMPING = 0.0075
SLIDE_DAMPING = 0.0
ELBOW_DAMPING = 0.003
ELBOW_MAX_TORQUE_NM = 2.94

# ----------------------------------------------------------------------
# CONTROLLER PARAMETERS
# ----------------------------------------------------------------------
PUMP_TORQUE_NORM = 0.055
ENERGY_TAPER_START = 0.20
ENERGY_TAPER_END = 0.04
HOP_ENERGY_REQUIRED = 0.55

CAPTURE_RADIUS = 0.095          # Tighter (matches jaw geometry)

TURN_VELOCITY_DEADBAND = 0.05
MIN_PEAK_SHOULDER_SPEED = 0.5
PEAK_CONFIRMATION_STEPS = 5
ENERGY_CAPTURE_TOLERANCE = 0.02
ELBOW_VELOCITY_DEADBAND = 0.005

CATCH_VELOCITY_RETENTION = 0.90
HOP_TARGET_MODE = "absolute"

MIN_PUMP_TORQUE_NORM = 0.018
MIN_PUMPS_HOP0 = 7              # Only Hop 0 (from dead-hang) needs build-up pumps
TARGET_NUM_HOPS = 3

KICKSTART_TORQUE = 0.05
KICKSTART_DURATION = 0.1
HOP2_PUSH_TORQUE = -0.085       # Slight opposite-direction angular push when Hand B is anchored
HOP2_PUSH_DURATION = 0.8        # Brief push window (seconds) before falling back to normal pump/coast

PRINT_INTERVAL = 0.5
READINGS_CSV_PATH = "acrobot_multi_hop_readings.csv"
REALTIME_SPEED = 0.25           # 0.25 = 4x slow-motion playback in live viewer

SHOW_TRAIL = True
SHOW_CAPTURE_BUBBLE = True

ARM = 2 * LINK_LENGTH
HALF_SPAN = HOLD_SPACING / 2
HIP_DROP = math.sqrt(max(ARM**2 - HALF_SPAN**2, 1e-6))
X0 = -RAIL_LENGTH / 2 + 0.5

# ----------------------------------------------------------------------
# DISCRETE PEGS
# ----------------------------------------------------------------------
_peg_xs = []
_x = X0
while _x >= -RAIL_LENGTH / 2 + HOLD_SPACING / 2:
    _peg_xs.append(round(_x, 4))
    _x -= HOLD_SPACING
_x = X0 + HOLD_SPACING
while _x <= RAIL_LENGTH / 2 - HOLD_SPACING / 2:
    _peg_xs.append(round(_x, 4))
    _x += HOLD_SPACING
_peg_xs.sort()

def _peg_index(x):
    return _peg_xs.index(round(x, 4))

START_PEG_IDX = _peg_index(X0)
PEG_HALF_LEN = 0.025
PEG_RADIUS = 0.008

_PEGS_XML = "\n".join(
    f'    <geom name="peg_{i}" type="cylinder" '
    f'fromto="{px:.4f} -{PEG_HALF_LEN} {RAIL_HEIGHT} '
    f'{px:.4f} {PEG_HALF_LEN} {RAIL_HEIGHT}" '
    f'size="{PEG_RADIUS}" rgba="0.75 0.78 0.82 1" '
    f'contype="0" conaffinity="0" density="0"/>'
    for i, px in enumerate(_peg_xs)
)

# ----------------------------------------------------------------------
# ACCURATE XML — zoomed camera, gold jaws in X-Z plane
# ----------------------------------------------------------------------
ACCURATE_XML = f"""
<mujoco model="acrobot_accurate_visual">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option gravity="0 0 -9.81" integrator="RK4" timestep="0.002"/>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.18 0.24" rgb2="0.04 0.05 0.07" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".18 .20 .22" rgb2=".12 .13 .15"/>
    <material name="grid_mat" texture="grid" texrepeat="8 8" texuniform="true" reflectance=".15"/>
    <material name="metal_rail" specular="0.7" shininess="0.9" rgba="0.85 0.88 0.92 1"/>
    <material name="link1_mat" specular="0.6" shininess="0.7" rgba="0.2 0.70 1.0 1"/>
    <material name="link2_mat" specular="0.6" shininess="0.7" rgba="1.0 0.55 0.1 1"/>
    <material name="servo_mat" specular="0.5" shininess="0.6" rgba="0.2 0.22 0.26 1"/>
    <material name="claw_bright" specular="0.8" shininess="0.9" rgba="1.0 0.82 0.15 1"/>
  </asset>

  <default>
    <joint damping="0.05" armature="0.01"/>
    <!-- ALL GEOMS HAVE ZERO DENSITY BY DEFAULT TO GUARANTEE EXACT INERTIA -->
    <geom size="{LINK_RADIUS}" contype="0" conaffinity="0" density="0"/>
  </default>

  <worldbody>
    <!-- ZOOMED camera: 1.35m distance -->
    <camera name="side_zoomed" pos="{X0 + 0.15} -1.35 {RAIL_HEIGHT - 0.10}" xyaxes="1 0 0 0 0 1"/>
    <light directional="true" diffuse="1.0 1.0 1.0" specular=".4 .4 .4" pos="0 -2 3" dir="0 2 -3" castshadow="true"/>
    <light diffuse=".35 .35 .4" pos="0 2 2" dir="0 -2 -2"/>

    <geom name="ground" size="12 6 0.01" pos="0 0 0" type="plane" material="grid_mat" density="0"/>
    <geom type="cylinder" fromto="{-RAIL_LENGTH/2} 0 {RAIL_HEIGHT}  {RAIL_LENGTH/2} 0 {RAIL_HEIGHT}"
          size="0.016" material="metal_rail" density="0"/>

{_PEGS_XML}

    <body name="hold_A" mocap="true" pos="{X0} 0 {RAIL_HEIGHT}">
      <geom name="hold_A_geom" type="sphere" size="0.020" rgba="0.1 0.95 0.3 1" density="0"/>
      <geom name="hold_A_halo" type="sphere" size="{CAPTURE_RADIUS}" rgba="0.1 0.95 0.3 0.15" density="0"/>
    </body>
    <body name="hold_B" mocap="true" pos="{X0 + HOLD_SPACING} 0 {RAIL_HEIGHT}">
      <geom name="hold_B_geom" type="sphere" size="0.020" rgba="0.1 0.85 1.0 1" density="0"/>
      <geom name="hold_B_halo" type="sphere" size="{CAPTURE_RADIUS}" rgba="0.1 0.85 1.0 0.15" density="0"/>
    </body>

    <!-- LINK 1 -->
    <body name="link1" pos="{X0} 0 {RAIL_HEIGHT}">
      <joint name="l1_slide_x" type="slide" axis="1 0 0" damping="{SLIDE_DAMPING}"/>
      <joint name="l1_slide_z" type="slide" axis="0 0 1" damping="{SLIDE_DAMPING}"/>
      <joint name="l1_hinge" type="hinge" axis="0 1 0" pos="0 0 0" damping="{SHOULDER_DAMPING}"/>

      <!-- Only the arm body has mass: exactly 0.25 kg -->
      <geom name="link1_arm" type="capsule" fromto="0 0 0  {HALF_SPAN} 0 {-HIP_DROP}"
            mass="{LINK_MASS}" material="link1_mat"/>

      <!-- Hand A — golden jaws in X-Z plane (direction of swing) -->
      <geom name="gripper_A_cuff" type="cylinder" size="0.020 0.016" pos="0 0 0"
            quat="0.7071 0.7071 0 0" rgba="0.1 0.95 0.3 1" density="0"/>
      <geom name="gripper_A_jaw1" type="capsule" fromto="0.014 0 0  0.014 0 0.038" size="0.007" material="claw_bright" density="0"/>
      <geom name="gripper_A_jaw2" type="capsule" fromto="-0.014 0 0  -0.014 0 0.038" size="0.007" material="claw_bright" density="0"/>
      <site name="handA_site" pos="0 0 0" size="0.012"/>

      <!-- LINK 2 -->
      <body name="link2" pos="{HALF_SPAN} 0 {-HIP_DROP}">
        <joint name="elbow" type="hinge" axis="0 1 0" pos="0 0 0" damping="{ELBOW_DAMPING}"/>

        <geom name="elbow_motor" type="cylinder" size="0.028 0.022" pos="0 0 0"
              quat="0.7071 0.7071 0 0" material="servo_mat" density="0"/>
        <geom name="elbow_accent" type="cylinder" size="0.016 0.024" pos="0 0 0"
              quat="0.7071 0.7071 0 0" rgba="1.0 0.55 0.1 1" density="0"/>

        <!-- Only the arm body has mass: exactly 0.25 kg -->
        <geom name="link2_arm" type="capsule" fromto="0 0 0  {HALF_SPAN} 0 {HIP_DROP}"
              mass="{LINK_MASS}" material="link2_mat"/>

        <!-- Hand B — golden jaws in X-Z plane (direction of swing) -->
        <geom name="gripper_B_cuff" type="cylinder" size="0.020 0.016" pos="{HALF_SPAN} 0 {HIP_DROP}"
              quat="0.7071 0.7071 0 0" rgba="1.0 0.55 0.1 1" density="0"/>
        <geom name="gripper_B_jaw1" type="capsule"
              fromto="{HALF_SPAN + 0.014} 0 {HIP_DROP}  {HALF_SPAN + 0.014} 0 {HIP_DROP + 0.038}"
              size="0.007" material="claw_bright" density="0"/>
        <geom name="gripper_B_jaw2" type="capsule"
              fromto="{HALF_SPAN - 0.014} 0 {HIP_DROP}  {HALF_SPAN - 0.014} 0 {HIP_DROP + 0.038}"
              size="0.007" material="claw_bright" density="0"/>
        <site name="handB_site" pos="{HALF_SPAN} 0 {HIP_DROP}" size="0.012"/>
      </body>
    </body>
  </worldbody>

  <equality>
    <!-- Compliant constraints: smooth physical settle, NO teleport jerk -->
    <connect name="grip_A" body1="link1" anchor="0 0 0" body2="hold_A" active="true" solref="0.03 1" solimp="0.9 0.95 0.001 0.5 2"/>
    <connect name="grip_B" body1="link2" anchor="{HALF_SPAN} 0 {HIP_DROP}" body2="hold_B" active="false" solref="0.03 1" solimp="0.9 0.95 0.001 0.5 2"/>
  </equality>

  <actuator>
    <motor name="elbow_motor" joint="elbow" gear="{ELBOW_MAX_TORQUE_NM}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


def total_mechanical_energy(model, data):
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    return float(data.energy[0] + data.energy[1])


def settle_to_rest_hang(model, data, settle_seconds=1.0, damping_boost=8.0):
    delta0 = math.atan2(HALF_SPAN, HIP_DROP)
    theta2_c = math.pi - 2 * delta0

    data.qpos[:] = 0.0
    data.qpos[2] = delta0
    data.qpos[3] = theta2_c
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0

    orig_damping = model.dof_damping.copy()
    model.dof_damping[:] = damping_boost
    mujoco.mj_forward(model, data)
    n_steps = int(settle_seconds / model.opt.timestep)
    for _ in range(n_steps):
        mujoco.mj_step(model, data)

    data.qvel[:] = 0.0
    model.dof_damping[:] = orig_damping
    mujoco.mj_forward(model, data)


# ----------------------------------------------------------------------
# CONTROLLER
# ----------------------------------------------------------------------
class MultiHopController:
    def __init__(self, model, data):
        self.model = model
        self.data = data

        self.anchor_hand = 'A'
        self.anchor_peg_idx = START_PEG_IDX
        self.target_peg_idx = START_PEG_IDX + 1
        self.hop_count = 0
        self.finished = False

        self.site_id_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "handA_site")
        self.site_id_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "handB_site")

        body_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hold_A")
        body_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hold_B")
        self.mocap_id_A = model.body_mocapid[body_A]
        self.mocap_id_B = model.body_mocapid[body_B]

        self.eq_id_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip_A")
        self.eq_id_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip_B")

        self.geom_hold_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hold_A_geom")
        self.geom_hold_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hold_B_geom")
        self.geom_halo_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hold_A_halo")
        self.geom_halo_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hold_B_halo")
        self.geom_cuff_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_A_cuff")
        self.geom_cuff_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_B_cuff")

        self.jaw_A1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_A_jaw1")
        self.jaw_A2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_A_jaw2")
        self.jaw_B1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_B_jaw1")
        self.jaw_B2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_B_jaw2")

        # Visual gripper opening: 0.0 = Clamped, 1.0 = Fully Open
        self.grip_A_open = 0.0
        self.grip_B_open = 1.0

        self.peg_geom_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"peg_{i}")
            for i in range(len(_peg_xs))
        ]

        mujoco.mj_forward(model, data)
        self.initial_energy = total_mechanical_energy(model, data)
        self.hop_start_energy = self.initial_energy
        self.last_E = self.initial_energy
        self.target_energy = self.hop_start_energy + HOP_ENERGY_REQUIRED

        self._set_target_marker()

        self.phase = "KICK"
        self.pump_active = False
        self.pump_start_t = None
        self.pump_direction = 0
        self.peak_shoulder_speed = 0.0
        self.peak_drop_counter = 0
        self.last_motion_sign = 0
        self.pumps_this_hop = 0
        self.free_hand_has_left_target = False
        self.hop_start_t = 0.0
        self.pause_until_t = None
        self.pending_release_eq = None

        self.pump_count = 0
        self.pump_motor_work_J = 0.0
        self.completed_pump_work_J = 0.0
        self.energy_at_pump_start = self.initial_energy
        self.energy_gain_last_pump = 0.0
        self.total_pump_energy_added = 0.0
        self.total_motor_work_J = 0.0

        self.trail_points = deque(maxlen=60)
        self.trail_sample_counter = 0

        self.readings = []
        self._next_print_t = 0.0
        self.last_u = 0.0
        self.last_pump_end_reason = "not started"
        self.last_distance = self._free_hand_dist()

        self._update_gripper_animation()
        self._update_visual_states()

    def _free_hand(self):
        return 'B' if self.anchor_hand == 'A' else 'A'

    def _pivot_velocity(self):
        if self.anchor_hand == 'A':
            return float(self.data.qvel[2])
        return float(self.data.qvel[2] + self.data.qvel[3])

    def _peg_world_pos(self, idx):
        return np.array([_peg_xs[idx], 0.0, RAIL_HEIGHT])

    def _set_target_marker(self):
        free_hand = self._free_hand()
        mocap_id = self.mocap_id_A if free_hand == 'A' else self.mocap_id_B
        self.data.mocap_pos[mocap_id] = self._peg_world_pos(self.target_peg_idx)
        mujoco.mj_forward(self.model, self.data)

    def _free_hand_pos(self):
        site_id = self.site_id_A if self._free_hand() == 'A' else self.site_id_B
        return self.data.site_xpos[site_id].copy()

    def _free_hand_dist(self):
        free_hand = self._free_hand()
        site_id = self.site_id_A if free_hand == 'A' else self.site_id_B
        mocap_id = self.mocap_id_A if free_hand == 'A' else self.mocap_id_B
        return float(np.linalg.norm(self.data.site_xpos[site_id] - self.data.mocap_pos[mocap_id]))

    def _update_gripper_animation(self):
        """
        Animates gripper jaws in the X-Z PLANE OF MOTION (direction of swing).
        Front jaw (+X) and back jaw (-X) scissor open into a wide 7cm V-mouth
        while swinging; visibly clamp together on peg approach.
        """
        if self.pause_until_t is not None:
            target_A = 0.0
            target_B = 0.0
        else:
            target_A = 0.0 if self.anchor_hand == 'A' else 1.0
            target_B = 0.0 if self.anchor_hand == 'B' else 1.0

        dist = self._free_hand_dist()
        if dist < CAPTURE_RADIUS * 1.5:
            fraction = max(0.0, min(1.0, (dist - 0.02) / (CAPTURE_RADIUS * 1.5 - 0.02)))
            if self.anchor_hand == 'A':
                target_B = fraction
            else:
                target_A = fraction

        self.grip_A_open += 0.20 * (target_A - self.grip_A_open)
        self.grip_B_open += 0.20 * (target_B - self.grip_B_open)

        # Scissor pitch about Y-axis (rotation in X-Z plane)
        angle_A = math.radians(24) * self.grip_A_open
        q_A_front = np.array([math.cos(angle_A / 2), 0, math.sin(angle_A / 2), 0])
        q_A_back  = np.array([math.cos(-angle_A / 2), 0, math.sin(-angle_A / 2), 0])

        offset_A = 0.014 + 0.022 * self.grip_A_open
        self.model.geom_pos[self.jaw_A1][0] = +offset_A
        self.model.geom_pos[self.jaw_A2][0] = -offset_A
        self.model.geom_quat[self.jaw_A1] = q_A_front
        self.model.geom_quat[self.jaw_A2] = q_A_back

        angle_B = math.radians(24) * self.grip_B_open
        q_B_front = np.array([math.cos(angle_B / 2), 0, math.sin(angle_B / 2), 0])
        q_B_back  = np.array([math.cos(-angle_B / 2), 0, math.sin(-angle_B / 2), 0])

        offset_B = 0.014 + 0.022 * self.grip_B_open
        self.model.geom_pos[self.jaw_B1][0] = HALF_SPAN + offset_B
        self.model.geom_pos[self.jaw_B2][0] = HALF_SPAN - offset_B
        self.model.geom_quat[self.jaw_B1] = q_B_front
        self.model.geom_quat[self.jaw_B2] = q_B_back

    def _update_visual_states(self):
        """Update colors of pegs, hold markers, and gripper cuffs."""
        for i, gid in enumerate(self.peg_geom_ids):
            if i == self.anchor_peg_idx:
                self.model.geom_rgba[gid] = [0.1, 0.95, 0.3, 1.0]    # Emerald: Anchor
            elif i == self.target_peg_idx:
                self.model.geom_rgba[gid] = [0.1, 0.85, 1.0, 1.0]    # Cyan: Target
            elif i < self.anchor_peg_idx:
                self.model.geom_rgba[gid] = [0.35, 0.38, 0.42, 0.4]  # Muted: Past
            else:
                self.model.geom_rgba[gid] = [0.75, 0.78, 0.82, 1.0]  # Metal: Future

        dist = self._free_hand_dist()
        in_capture_zone = dist <= CAPTURE_RADIUS

        anchor_mocap_geom = self.geom_hold_A if self.anchor_hand == 'A' else self.geom_hold_B
        target_mocap_geom = self.geom_hold_B if self.anchor_hand == 'A' else self.geom_hold_A
        anchor_halo = self.geom_halo_A if self.anchor_hand == 'A' else self.geom_halo_B
        target_halo = self.geom_halo_B if self.anchor_hand == 'A' else self.geom_halo_A

        self.model.geom_rgba[anchor_mocap_geom] = [0.1, 0.95, 0.3, 1.0]
        self.model.geom_rgba[anchor_halo] = [0.1, 0.95, 0.3, 0.0]

        if SHOW_CAPTURE_BUBBLE:
            if in_capture_zone:
                self.model.geom_rgba[target_mocap_geom] = [1.0, 0.9, 0.1, 1.0]
                self.model.geom_rgba[target_halo] = [1.0, 0.9, 0.1, 0.25]
            else:
                self.model.geom_rgba[target_mocap_geom] = [0.1, 0.85, 1.0, 1.0]
                self.model.geom_rgba[target_halo] = [0.1, 0.85, 1.0, 0.12]
        else:
            self.model.geom_rgba[target_halo] = [0, 0, 0, 0]

        anchor_cuff = self.geom_cuff_A if self.anchor_hand == 'A' else self.geom_cuff_B
        free_cuff = self.geom_cuff_B if self.anchor_hand == 'A' else self.geom_cuff_A

        self.model.geom_rgba[anchor_cuff] = [0.1, 0.95, 0.3, 1.0]
        if in_capture_zone:
            self.model.geom_rgba[free_cuff] = [1.0, 0.9, 0.1, 1.0]
        else:
            self.model.geom_rgba[free_cuff] = [1.0, 0.55, 0.1, 1.0]

    # ------------------------------------------------------------------
    # Pump machinery
    # ------------------------------------------------------------------
    def _start_pump(self, t, direction, E):
        if self.finished or self.pump_active:
            return
        direction = int(np.sign(direction))
        if direction == 0:
            return

        self.pump_active = True
        self.phase = "PUMP"
        self.pump_start_t = t
        self.pump_direction = direction
        self.peak_shoulder_speed = abs(self._pivot_velocity())
        self.peak_drop_counter = 0
        self.pump_motor_work_J = 0.0
        self.energy_at_pump_start = E
        self.pump_count += 1
        self.pumps_this_hop += 1

        print(f"[t={t:6.3f}s] PUMP #{self.pump_count} START | E={E:.3f} J | Target={self.target_energy:.3f} J")

    def _stop_pump(self, t, reason, E):
        if not self.pump_active:
            return

        self.pump_active = False
        self.phase = "COAST"
        self.last_pump_end_reason = reason
        self.completed_pump_work_J = self.pump_motor_work_J
        self.energy_gain_last_pump = E - self.energy_at_pump_start
        self.total_pump_energy_added += max(self.energy_gain_last_pump, 0.0)

        print(f"[t={t:6.3f}s] PUMP #{self.pump_count} STOP | {reason} | E={E:.3f} J | gain={self.energy_gain_last_pump:+.3f} J")

        self.pump_start_t = None
        self.pump_direction = 0
        self.peak_drop_counter = 0

    def _detect_turning_point(self, dq_shoulder):
        current_sign = 0
        if abs(dq_shoulder) >= TURN_VELOCITY_DEADBAND:
            current_sign = int(np.sign(dq_shoulder))

        reversed_now = (
            current_sign != 0
            and self.last_motion_sign != 0
            and current_sign != self.last_motion_sign
        )
        if current_sign != 0:
            self.last_motion_sign = current_sign
        return reversed_now, current_sign

    def _update_pump_window(self, t, E, dq_shoulder):
        if not self.pump_active:
            return

        speed = abs(dq_shoulder)
        if speed > self.peak_shoulder_speed:
            self.peak_shoulder_speed = speed
            self.peak_drop_counter = 0
            return

        if self.peak_shoulder_speed >= MIN_PEAK_SHOULDER_SPEED and speed < self.peak_shoulder_speed:
            self.peak_drop_counter += 1
        else:
            self.peak_drop_counter = 0

        if self.peak_drop_counter >= PEAK_CONFIRMATION_STEPS:
            self._stop_pump(t, "maximum shoulder velocity / bottom", E)
            return

        if abs(dq_shoulder) >= TURN_VELOCITY_DEADBAND:
            sign_now = int(np.sign(dq_shoulder))
            if sign_now != self.pump_direction:
                self._stop_pump(t, "shoulder reversed", E)

    def _pump_torque(self, E):
        qdot_elbow = self.data.qvel[3]
        if abs(qdot_elbow) < ELBOW_VELOCITY_DEADBAND:
            return 0.0

        gap = max(0.0, self.target_energy - E)
        if gap >= ENERGY_TAPER_START:
            magnitude = PUMP_TORQUE_NORM
        elif gap <= ENERGY_TAPER_END:
            magnitude = MIN_PUMP_TORQUE_NORM
        else:
            fraction = (gap - ENERGY_TAPER_END) / (ENERGY_TAPER_START - ENERGY_TAPER_END)
            magnitude = MIN_PUMP_TORQUE_NORM + fraction * (PUMP_TORQUE_NORM - MIN_PUMP_TORQUE_NORM)

        return float(magnitude * np.sign(qdot_elbow))

    # ------------------------------------------------------------------
    # Main torque decision
    # ------------------------------------------------------------------
    def elbow_swingup_torque(self, t):
        E = total_mechanical_energy(self.model, self.data)
        dq_shoulder = self._pivot_velocity()

        if t < KICKSTART_DURATION:
            self.phase = "KICK"
            return float(KICKSTART_TORQUE), E

        if self.phase == "KICK":
            self.phase = "COAST"

        # Track when free hand leaves the target vicinity
        if self._free_hand_dist() > CAPTURE_RADIUS * 1.5:
            self.free_hand_has_left_target = True

        # Motion 2 (all peg-to-peg hops: Hop 2, Hop 3, ...):
        # Apply a brief hand-symmetric angular push (-0.085 when Hand B anchored,
        # +0.085 when Hand A anchored) so the free hand swings to the next peg in ~0.5 s
        if self.hop_count >= 1 and (t - self.hop_start_t) < HOP2_PUSH_DURATION:
            if self._free_hand_dist() > CAPTURE_RADIUS:
                self.phase = "PUSH2"
                u_push = HOP2_PUSH_TORQUE if self.anchor_hand == 'B' else -HOP2_PUSH_TORQUE
                return float(u_push), E
            self.phase = "COAST"
            return 0.0, E

        # For even hops (Hop 0, Hop 3...), pump whenever energy is below target
        reversed_now, current_sign = self._detect_turning_point(dq_shoulder)

        if reversed_now and not self.pump_active:
            # Only start a pump if energy is below target (avoid perturbing orbit when E >= target)
            if self._free_hand_dist() > CAPTURE_RADIUS and E < self.target_energy:
                self._start_pump(t, current_sign, E)
            else:
                self.phase = "COAST"

        self._update_pump_window(t, E, dq_shoulder)

        if not self.pump_active:
            return 0.0, E

        u = self._pump_torque(E)
        return float(np.clip(u, -1.0, 1.0)), E

    # ------------------------------------------------------------------
    # Catch
    # ------------------------------------------------------------------
    def _do_catch(self, E, t):
        new_anchor_hand = self._free_hand()
        eq_activate = self.eq_id_B if new_anchor_hand == 'B' else self.eq_id_A
        eq_deactivate = self.eq_id_A if new_anchor_hand == 'B' else self.eq_id_B

        # Physical catch — constraint engages smoothly, NO qpos teleport snap
        self.data.eq_active[eq_activate] = 1
        # After Hop 1 & Hop 2 catches, hold both hands on the pegs for 1.0 s before releasing
        if self.hop_count + 1 in (1, 2) and (TARGET_NUM_HOPS is None or self.hop_count + 1 < TARGET_NUM_HOPS):
            self.pause_until_t = t + 1.0
            self.pending_release_eq = eq_deactivate
        else:
            self.data.eq_active[eq_deactivate] = 0

        self.data.qvel[:] *= CATCH_VELOCITY_RETENTION
        mujoco.mj_forward(self.model, self.data)

        self.hop_count += 1
        self.pumps_this_hop = 0
        caught_peg_idx = self.target_peg_idx

        print("=" * 70)
        print(f"*** HOP {self.hop_count}: HAND {new_anchor_hand} CLAMPED PEG #{caught_peg_idx} (NO TELEPORT) ***")
        print(f"    mechanical energy at catch: {E:.3f} J")
        print("=" * 70)

        if self.pump_active:
            self._stop_pump(t, "peg catch", E)

        self.anchor_hand = new_anchor_hand
        self.anchor_peg_idx = caught_peg_idx
        self.trail_points.clear()

        next_idx = self.anchor_peg_idx + 1
        reached_hop_limit = (TARGET_NUM_HOPS is not None and self.hop_count >= TARGET_NUM_HOPS)
        ran_off_rail = next_idx >= len(_peg_xs)

        if reached_hop_limit or ran_off_rail:
            self.finished = True
            self.phase = "HOLD"
            self.data.ctrl[0] = 0.0
            print("Gait complete. Holding final position.")
        else:
            self.target_peg_idx = next_idx
            # If pausing on both pegs, keep old hold marker in place until release!
            if self.pause_until_t is None:
                self._set_target_marker()
            E_after_grip = total_mechanical_energy(self.model, self.data)
            self.hop_start_energy = E_after_grip

            if HOP_TARGET_MODE == "relative":
                self.target_energy = E_after_grip + HOP_ENERGY_REQUIRED
            else:
                self.target_energy = self.initial_energy + HOP_ENERGY_REQUIRED

            self.free_hand_has_left_target = False
            self.hop_start_t = t
            self.phase = "COAST"

        self._update_gripper_animation()
        self._update_visual_states()

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------
    def step(self, t):
        if self.finished:
            self.data.ctrl[0] = 0.0
            self.last_u = 0.0
            self.last_E = total_mechanical_energy(self.model, self.data)
            self._update_gripper_animation()
            self._record_and_print_reading(t, 0.0)
            return

        # If holding both pegs during post-Hop-2 pause, wait until pause_until_t then release
        if self.pause_until_t is not None:
            if t < self.pause_until_t:
                self.phase = "WAIT"
                self.data.ctrl[0] = 0.0
                self.last_u = 0.0
                self.last_E = total_mechanical_energy(self.model, self.data)
                self._update_gripper_animation()
                self._update_visual_states()
                self._record_and_print_reading(t, 0.0)
                return
            self.data.eq_active[self.pending_release_eq] = 0
            self.pause_until_t = None
            self.pending_release_eq = None
            self._set_target_marker()
            self.hop_start_t = t
            self.free_hand_has_left_target = False
            self.phase = "COAST"
            print(f"[t={t:6.3f}s] WAIT DONE — releasing old hand for Hop {self.hop_count + 1}")

        u, E = self.elbow_swingup_torque(t)

        if self.pump_active:
            tau = u * ELBOW_MAX_TORQUE_NM
            qdot_elbow = self.data.qvel[3]
            work = tau * qdot_elbow * self.model.opt.timestep
            self.pump_motor_work_J += work
            self.total_motor_work_J += work

        self.data.ctrl[0] = u
        self.last_u = u
        self.last_E = E

        dist = self._free_hand_dist()
        enough_energy = E >= self.target_energy - ENERGY_CAPTURE_TOLERANCE
        close_enough = dist <= CAPTURE_RADIUS

        # Hop 0 needs MIN_PUMPS_HOP0 pumps from dead-hang; Hop 1+ catch immediately
        pumps_condition = (self.pumps_this_hop >= MIN_PUMPS_HOP0) if self.hop_count == 0 else True

        if (
            self.free_hand_has_left_target
            and pumps_condition
            and enough_energy
            and close_enough
        ):
            self._do_catch(E, t)
            if self.finished:
                u = 0.0
                self.data.ctrl[0] = 0.0
                self.last_u = 0.0

        # Motion trail sampled at 50 Hz
        self.trail_sample_counter += 1
        if self.trail_sample_counter % 10 == 0:
            self.trail_points.append(self._free_hand_pos())

        self.last_distance = dist
        self._update_gripper_animation()
        self._update_visual_states()
        self._record_and_print_reading(t, u)

    def inject_visual_overlay_geoms(self, scene):
        """Smooth fading cyan breadcrumb trail along the swing arc."""
        if not SHOW_TRAIL:
            return
        pts = list(self.trail_points)
        n_pts = len(pts)
        if n_pts >= 2:
            for i, p in enumerate(pts):
                if scene.ngeom >= scene.maxgeom:
                    break
                alpha = float(i + 1) / n_pts
                geom = scene.geoms[scene.ngeom]
                rgba = np.array([0.2, 0.8, 1.0, alpha * 0.6], dtype=np.float32)
                size = np.array([0.005 * (0.4 + 0.6 * alpha), 0, 0], dtype=np.float64)
                mat = np.eye(3).flatten()
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, size, p, mat, rgba)
                scene.ngeom += 1

    def _record_and_print_reading(self, t, u):
        E = self.last_E
        shoulder_deg = math.degrees(self.data.qpos[2])
        shoulder_dps = math.degrees(self.data.qvel[2])
        elbow_deg = math.degrees(self.data.qpos[3])
        elbow_dps = math.degrees(self.data.qvel[3])
        torque_nm = u * ELBOW_MAX_TORQUE_NM
        dist = 0.0 if self.finished else self._free_hand_dist()

        self.readings.append((
            round(t, 4), self.hop_count, self.finished, self.anchor_hand, self.phase,
            self.pump_count, round(E, 5), round(self.target_energy, 5),
            round(self.energy_gain_last_pump, 5), round(self.total_pump_energy_added, 5),
            round(shoulder_deg, 3), round(shoulder_dps, 3), round(elbow_deg, 3),
            round(elbow_dps, 3), round(u, 4), round(torque_nm, 4), round(dist, 5),
            round(self.completed_pump_work_J, 5),
        ))

        if t >= self._next_print_t:
            jaw_a = "OPEN" if self.grip_A_open > 0.4 else "CLAMPED"
            jaw_b = "OPEN" if self.grip_B_open > 0.4 else "CLAMPED"
            print(
                f"[t={t:6.2f}s] {self.phase:6s} | Hop {self.hop_count} | "
                f"E: {E:6.3f}/{self.target_energy:6.3f} J | "
                f"Dist: {dist:.3f}m | Jaws [A:{jaw_a} B:{jaw_b}]"
            )
            self._next_print_t += PRINT_INTERVAL

    def save_readings_csv(self, path=READINGS_CSV_PATH):
        if not self.readings:
            return
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "t_s", "hop_count", "finished", "anchor_hand", "phase",
                "pump_count", "energy_J", "target_energy_J",
                "last_pump_energy_gain_J", "total_pump_energy_added_J",
                "shoulder_deg", "shoulder_deg_s", "elbow_deg", "elbow_deg_s",
                "ctrl_norm", "elbow_torque_Nm", "free_hand_dist_m",
                "completed_pump_work_J",
            ])
            writer.writerows(self.readings)
        print(f"Saved {len(self.readings)} readings to {path}")


# ----------------------------------------------------------------------
# GUI OVERLAY
# ----------------------------------------------------------------------
def _build_overlay_text(controller, t):
    d = controller.data
    E = controller.last_E
    gap = max(controller.target_energy - E, 0.0)
    dist = 0.0 if controller.finished else controller._free_hand_dist()
    torque_nm = controller.last_u * ELBOW_MAX_TORQUE_NM

    jaw_a = "CLAMPED [HOLDING]" if controller.anchor_hand == 'A' else \
            ("WIDE OPEN" if controller.grip_A_open > 0.4 else "CLAMPING...")
    jaw_b = "CLAMPED [HOLDING]" if controller.anchor_hand == 'B' else \
            ("WIDE OPEN" if controller.grip_B_open > 0.4 else "CLAMPING...")

    rows = [
        ("ACROBOT MULTI-HOP MONITOR", ""),
        ("Sim Time", f"{t:6.2f} s"),
        ("Gait Phase", controller.phase),
        ("Completed Hops", f"{controller.hop_count} / {TARGET_NUM_HOPS}"),
        ("", ""),
        ("Hand A Claws", jaw_a),
        ("Hand B Claws", jaw_b),
        ("Peg Distance", f"{dist:6.3f} m (Bubble: {CAPTURE_RADIUS:.3f} m)"),
        ("", ""),
        ("Mechanical Energy", f"{E:7.3f} J"),
        ("Target Energy", f"{controller.target_energy:7.3f} J"),
        ("Energy Gap", f"{gap:7.3f} J"),
        ("", ""),
        ("Shoulder Angle", f"{math.degrees(d.qpos[2]):7.1f} deg"),
        ("Shoulder Speed", f"{abs(d.qvel[2]):7.2f} rad/s"),
        ("Elbow Angle", f"{math.degrees(d.qpos[3]):7.1f} deg"),
        ("Elbow Torque", f"{torque_nm:+6.2f} N*m"),
    ]
    labels = "\n".join(r[0] for r in rows)
    values = "\n".join(r[1] for r in rows)
    return labels, values


# ----------------------------------------------------------------------
# MAIN LOOP
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None, help="Render offscreen video mp4")
    parser.add_argument("--seconds", type=float, default=25.0, help="Simulation duration")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(ACCURATE_XML)
    data = mujoco.MjData(model)
    settle_to_rest_hang(model, data)
    controller = MultiHopController(model, data)

    if args.video:
        import mediapy as media
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, camera)
        camera.distance = 1.35
        camera.elevation = -10
        camera.azimuth = 90
        camera.lookat[:] = [X0 + 0.15, 0.0, RAIL_HEIGHT - 0.10]

        frames = []
        fps = 30
        n_steps = int(args.seconds * fps)
        steps_per_frame = max(1, int((1.0 / fps) / model.opt.timestep))

        t = 0.0
        for _ in range(n_steps):
            for _ in range(steps_per_frame):
                controller.step(t)
                mujoco.mj_step(model, data)
                t += model.opt.timestep

            target_cam_x = controller._peg_world_pos(controller.anchor_peg_idx)[0] + 0.08
            camera.lookat[0] += 0.04 * (target_cam_x - camera.lookat[0])

            renderer.update_scene(data, camera=camera)
            controller.inject_visual_overlay_geoms(renderer.scene)
            frames.append(renderer.render())

        media.write_video(args.video, frames, fps=fps)
        print(f"Saved video to {args.video}")
        controller.save_readings_csv()

    else:
        import glfw

        if not glfw.init():
            raise RuntimeError("GLFW failed to initialize.")

        window = glfw.create_window(1280, 720, "Acrobot - Stage 2: Multi-Hop Brachiation", None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("Could not create GLFW window.")

        glfw.make_context_current(window)
        glfw.swap_interval(1)

        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        scene = mujoco.MjvScene(model, maxgeom=10000)
        camera = mujoco.MjvCamera()
        option = mujoco.MjvOption()

        mujoco.mjv_defaultFreeCamera(model, camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth = 90
        camera.elevation = -10
        camera.distance = 1.35      # ZOOMED IN from 2.5m
        camera.lookat[:] = [X0 + 0.15, 0.0, RAIL_HEIGHT - 0.12]

        mujoco.mj_forward(model, data)
        t = 0.0
        dt = model.opt.timestep
        sim_start_wall = time.perf_counter()

        try:
            while not glfw.window_should_close(window):
                frame_start = time.perf_counter()
                target_sim_t = (frame_start - sim_start_wall) * REALTIME_SPEED
                if target_sim_t - t > 0.05:
                    sim_start_wall += (target_sim_t - t - 0.05) / REALTIME_SPEED
                    target_sim_t = t + 0.05

                while t < target_sim_t:
                    controller.step(t)
                    mujoco.mj_step(model, data)
                    t += dt

                # Smoothly track the active anchor peg
                target_cam_x = controller._peg_world_pos(controller.anchor_peg_idx)[0] + 0.08
                camera.lookat[0] += 0.08 * (target_cam_x - camera.lookat[0])

                width, height = glfw.get_framebuffer_size(window)
                viewport = mujoco.MjrRect(0, 0, width, height)

                mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
                controller.inject_visual_overlay_geoms(scene)

                mujoco.mjr_rectangle(viewport, 0.05, 0.05, 0.07, 1.0)
                mujoco.mjr_render(viewport, scene, context)

                labels, values = _build_overlay_text(controller, t)
                mujoco.mjr_overlay(
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    viewport,
                    labels,
                    values,
                    context,
                )

                glfw.swap_buffers(window)
                glfw.poll_events()

                frame_elapsed = time.perf_counter() - frame_start
                remaining = (1.0 / 60.0) - frame_elapsed
                if remaining > 0:
                    time.sleep(remaining)

        finally:
            glfw.destroy_window(window)
            glfw.terminate()
            controller.save_readings_csv()


if __name__ == "__main__":
    main()
