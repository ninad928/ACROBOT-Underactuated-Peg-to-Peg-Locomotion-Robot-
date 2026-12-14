"""
Acrobot -- Stage 1d: continuous multi-hop gait with anti-stall (MuJoCo)
=======================================================================
The arm swings along the peg rail forever, like monkey bars:

    1. Starts at a genuine rest hang from ONE gripper (hold_A).
    2. A brief bootstrap pulse from the elbow breaks the dead-hang
       equilibrium once, at t=0.
    3. The energy-shaping law pumps the swing. When the free hand gets
       within CAPTURE_RADIUS of the next peg it grabs, the old grip
       releases, and the roles of hand A / hand B swap.
    4. This repeats with NO hop limit (TARGET_NUM_HOPS = None). At
       either end of the rail the travel direction reverses, so the
       arm never stops.

WHAT CHANGED vs 1c (fixes "can't hook the target / losing energy"):
    - Energy headroom raised (ENERGY_GAIN_ABOVE_INITIAL 1.0 -> 2.0).
      At 1.0 J the free hand never got closer than ~0.3 m to the peg.
    - Extra energy when travelling in -x (REVERSE_EXTRA_ENERGY).
    - Anti-stall: if no catch happens for STALL_GRACE seconds the energy
      target ramps up until one does, then resets. The arm cannot get stuck.
    - Pump phase never defaults to 0, so a stalled swing is always nudged.
    - The energy target is still FIXED between stalls (it does not climb
      after every catch), so the gait does not speed up hop after hop.
    - PLAYBACK_SLOWDOWN = 2.5 plays the simulation in slow motion.

Install:
    pip install mujoco glfw

Run:
    python test_mujoco.py                  # interactive viewer
    python test_mujoco.py --video out.mp4  # headless render
                                             # (pip install mediapy)
"""

import argparse
import csv
import math
import time
import numpy as np
import mujoco

# ----------------------------------------------------------------------
# 1. HARDWARE PARAMETERS -- keep in sync with simulation.py
# ----------------------------------------------------------------------
RAIL_LENGTH = 6.0          # meters, total length of the overhead bar
RAIL_HEIGHT = 1.0          # meters, height of the rail above the ground

LINK_LENGTH = 0.125        # meters, HALF-length of each arm segment (arm = 2*LINK_LENGTH)
LINK_RADIUS = 0.015        # meters, visual thickness of each arm
LINK_MASS = 0.25           # kg, mass of each arm

HOLD_SPACING = 0.15        # meters, distance between discrete pegs

SHOULDER_DAMPING = 0.02    # passive-joint friction (the anchored hand's hinge)

# ST3215 stall torque: 30 kg*cm @ 12V = 2.94 N*m
ELBOW_MAX_TORQUE_NM = 2.94

# --- energy-shaping swing-up controller gains ---
ENERGY_GAIN_ABOVE_INITIAL = 2.0   # fixed target = rest-hang energy + this (Joules).
                                   # 1.0 J was NOT enough headroom: the swing topped out
                                   # just short of the next peg (min distance ~0.3 m) and
                                   # damping then bled the energy away.
REVERSE_EXTRA_ENERGY = 1.0        # extra J while travelling in -x: the hand must swing
                                   # around from the "wrong" side of the anchor, which
                                   # needs a bit more energy than travelling in +x.
# Anti-stall: if no catch happens for STALL_GRACE seconds, the energy target
# ramps up at STALL_BOOST_RATE J/s (up to STALL_BOOST_MAX) until the next
# catch, then resets. This is what guarantees the arm can never get stuck.
STALL_GRACE = 4.0
STALL_BOOST_RATE = 0.5
STALL_BOOST_MAX = 3.0
ENERGY_FEEDBACK_GAIN = 0.3        # moderate (was 0.45 originally)
MAX_CTRL = 0.6                    # cap elbow effort at 60% of max torque
CAPTURE_RADIUS = 0.10             # meters -- effective "reach" of a hand

# --- playback speed ---
PLAYBACK_SLOWDOWN = 2.5           # >1 = slower than real time, 1 = real time

# --- multi-hop gait ---
# None = hop forever (reverses direction at the rail ends).
TARGET_NUM_HOPS = None

# --- bootstrap kick ---
KICKSTART_TORQUE = 0.05
KICKSTART_DURATION = 0.1    # seconds

# --- telemetry ---
PRINT_INTERVAL = 0.5
READINGS_CSV_PATH = "acrobot_multi_hop_readings.csv"

# derived geometry
ARM = 2 * LINK_LENGTH
HALF_SPAN = HOLD_SPACING / 2
HIP_DROP = math.sqrt(max(ARM**2 - HALF_SPAN**2, 1e-6))

X0 = -RAIL_LENGTH / 2 + 0.5   # starting x position of hand A on the rail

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
    """Index of the peg at world-x position x (rounded to the build grid)."""
    return _peg_xs.index(round(x, 4))


START_PEG_IDX = _peg_index(X0)

PEG_HALF_LEN = 0.025
PEG_RADIUS = 0.008

_PEGS_XML = "\n".join(
    f'    <geom name="peg_{i}" type="cylinder" '
    f'fromto="{px:.4f} -{PEG_HALF_LEN} {RAIL_HEIGHT} '
    f'{px:.4f} {PEG_HALF_LEN} {RAIL_HEIGHT}" '
    f'size="{PEG_RADIUS}" rgba="0.7 0.25 0.15 1" '
    f'contype="0" conaffinity="0"/>'
    for i, px in enumerate(_peg_xs)
)

MODEL_XML = f"""
<mujoco model="acrobot_multi_hop">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option gravity="0 0 -9.81" integrator="RK4" timestep="0.002"/>

  <default>
    <joint damping="0.05" armature="0.01"/>
    <geom size="{LINK_RADIUS}" rgba="0.2 0.6 0.9 1" density="0"/>
  </default>

  <worldbody>
    <light diffuse=".6 .6 .6" pos="0 0 4" dir="0 0 -1"/>
    <camera name="side" pos="{X0 + 0.3} -1.5 {RAIL_HEIGHT}" xyaxes="1 0 0 0 0 1"/>

    <geom type="cylinder" fromto="{-RAIL_LENGTH/2} 0 {RAIL_HEIGHT}  {RAIL_LENGTH/2} 0 {RAIL_HEIGHT}"
          size="0.015" rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>

{_PEGS_XML}

    <body name="hold_A" mocap="true" pos="{X0} 0 {RAIL_HEIGHT}">
      <geom name="hold_A_geom" type="sphere" size="0.03" rgba="0.1 0.9 0.2 1" contype="0" conaffinity="0"/>
    </body>
    <body name="hold_B" mocap="true" pos="{X0 + HOLD_SPACING} 0 {RAIL_HEIGHT}">
      <geom name="hold_B_geom" type="sphere" size="0.03" rgba="0.9 0.6 0.1 1" contype="0" conaffinity="0"/>
    </body>

    <body name="link1" pos="{X0} 0 {RAIL_HEIGHT}">
      <joint name="l1_slide_x" type="slide" axis="1 0 0"/>
      <joint name="l1_slide_z" type="slide" axis="0 0 1"/>
      <joint name="l1_hinge" type="hinge" axis="0 1 0" pos="0 0 0" damping="{SHOULDER_DAMPING}"/>
      <geom type="capsule" fromto="0 0 0  {HALF_SPAN} 0 {-HIP_DROP}" mass="{LINK_MASS}"/>
      <site name="handA_site" pos="0 0 0" size="0.02"/>

      <body name="link2" pos="{HALF_SPAN} 0 {-HIP_DROP}">
        <joint name="elbow" type="hinge" axis="0 1 0" pos="0 0 0"/>
        <geom type="capsule" fromto="0 0 0  {HALF_SPAN} 0 {HIP_DROP}" mass="{LINK_MASS}" rgba="0.9 0.5 0.1 1"/>
        <site name="handB_site" pos="{HALF_SPAN} 0 {HIP_DROP}" size="0.02"/>
      </body>
    </body>
  </worldbody>

  <equality>
    <connect name="grip_A" body1="link1" anchor="0 0 0" body2="hold_A" active="true"/>
    <connect name="grip_B" body1="link2" anchor="{HALF_SPAN} 0 {HIP_DROP}" body2="hold_B" active="false"/>
  </equality>

  <actuator>
    <motor name="elbow_motor" joint="elbow" gear="{ELBOW_MAX_TORQUE_NM}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


def total_mechanical_energy(model, data):
    """Potential + kinetic energy via MuJoCo's own computation."""
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    return float(data.energy[0] + data.energy[1])


def settle_to_rest_hang(model, data, settle_seconds=1.0, damping_boost=8.0):
    """Seed the arm at its analytic rest-hang pose (both links collinear,
    straight down from the anchored gripper), then run a brief heavily
    damped settle to remove floating-point residue."""
    delta0 = math.atan2(HALF_SPAN, HIP_DROP)
    theta2_c = math.pi - 2 * delta0

    data.qpos[:] = 0.0
    data.qpos[2] = delta0
    data.qpos[3] = theta2_c
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0

    original_damping = model.dof_damping.copy()
    model.dof_damping[:] = damping_boost
    mujoco.mj_forward(model, data)
    n_steps = int(settle_seconds / model.opt.timestep)
    for _ in range(n_steps):
        mujoco.mj_step(model, data)

    data.qvel[:] = 0.0
    model.dof_damping[:] = original_damping
    mujoco.mj_forward(model, data)


# ----------------------------------------------------------------------
# 2. CONTROLLER
# ----------------------------------------------------------------------
class MultiHopController:
    """
    Energy-shaping law on whichever hand is currently free:
        u = kE * (Ed - E) * sign(shoulder_qvel) * cos(elbow_angle)

    Hands A (link1 root) and B (link2 tip) alternate being the anchor.
    On every catch the grips swap and the freed hand is aimed at the
    next peg in the current travel direction. At either end of the
    rail the direction flips, so the gait continues indefinitely.
    The energy target stays fixed so the swing never speeds up.
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data

        self.anchor_hand = 'A'
        self.anchor_peg_idx = START_PEG_IDX
        self.direction = +1                      # +1 toward +x, -1 toward -x
        self.target_peg_idx = START_PEG_IDX + 1
        self.hop_count = 0
        self.last_catch_t = 0.0
        self.finished = False

        self.site_id_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "handA_site")
        self.site_id_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "handB_site")
        self.mocap_id_A = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hold_A")]
        self.mocap_id_B = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hold_B")]
        self.eq_id_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip_A")
        self.eq_id_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip_B")
        self.geom_id_A = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hold_A_geom")
        self.geom_id_B = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hold_B_geom")

        mujoco.mj_forward(model, data)
        self.target_energy = total_mechanical_energy(model, data) + ENERGY_GAIN_ABOVE_INITIAL

        self._set_target_marker()
        self._update_marker_colors()

        self.readings = []
        self._next_print_t = 0.0
        self.last_u = 0.0
        self.last_E = self.target_energy - ENERGY_GAIN_ABOVE_INITIAL

    # -- helpers -----------------------------------------------------
    def _free_hand(self):
        return 'B' if self.anchor_hand == 'A' else 'A'

    def _peg_world_pos(self, idx):
        return np.array([_peg_xs[idx], 0.0, RAIL_HEIGHT])

    def _set_target_marker(self):
        free_hand = self._free_hand()
        mocap_id = self.mocap_id_A if free_hand == 'A' else self.mocap_id_B
        self.data.mocap_pos[mocap_id] = self._peg_world_pos(self.target_peg_idx)

    def _update_marker_colors(self):
        anchor_geom = self.geom_id_A if self.anchor_hand == 'A' else self.geom_id_B
        free_geom = self.geom_id_B if self.anchor_hand == 'A' else self.geom_id_A
        self.model.geom_rgba[anchor_geom] = [0.1, 0.9, 0.2, 1.0]
        self.model.geom_rgba[free_geom] = [0.9, 0.6, 0.1, 1.0]

    def _free_hand_dist(self):
        free_hand = self._free_hand()
        site_id = self.site_id_A if free_hand == 'A' else self.site_id_B
        mocap_id = self.mocap_id_A if free_hand == 'A' else self.mocap_id_B
        hand_pos = self.data.site_xpos[site_id]
        target_pos = self.data.mocap_pos[mocap_id]
        return float(np.linalg.norm(hand_pos - target_pos))

    def elbow_swingup_torque(self, t):
        E = total_mechanical_energy(self.model, self.data)
        dq_swing = self.data.qvel[2]
        q_elbow = self.data.qpos[3]

        # Fixed per-direction energy target (see REVERSE_EXTRA_ENERGY).
        e_target = self.target_energy + (REVERSE_EXTRA_ENERGY if self.direction < 0 else 0.0)
        stalled_for = t - self.last_catch_t - STALL_GRACE
        if stalled_for > 0:
            e_target += min(STALL_BOOST_RATE * stalled_for, STALL_BOOST_MAX)

        if t < KICKSTART_DURATION:
            u = KICKSTART_TORQUE
        else:
            err = np.clip(e_target - E, -3.0, 3.0)
            # If the swing ever stalls (velocity ~0), phase defaults to +1
            # instead of 0, so the controller always nudges it back into motion.
            phase = np.sign(dq_swing) if abs(dq_swing) > 1e-3 else 1.0
            u = ENERGY_FEEDBACK_GAIN * err * phase * np.cos(q_elbow)

        return float(np.clip(u, -MAX_CTRL, MAX_CTRL)), E

    def _do_catch(self, E, t=0.0):
        self.last_catch_t = t
        new_anchor_hand = self._free_hand()
        eq_activate = self.eq_id_B if new_anchor_hand == 'B' else self.eq_id_A
        eq_deactivate = self.eq_id_A if new_anchor_hand == 'B' else self.eq_id_B
        self.data.eq_active[eq_activate] = 1
        self.data.eq_active[eq_deactivate] = 0

        self.hop_count += 1
        caught_peg_idx = self.target_peg_idx

        print("=" * 64)
        print(f"*** HOP {self.hop_count}: caught peg #{caught_peg_idx} "
              f"(x={_peg_xs[caught_peg_idx]:+.3f} m) with hand {new_anchor_hand} ***")
        print(f"    energy at catch:  {E:.2f} J  (target {self.target_energy:.2f} J)")
        print(f"    shoulder angle:   {math.degrees(self.data.qpos[2]):.1f} deg  "
              f"({math.degrees(self.data.qvel[2]):+.1f} deg/s)")
        print(f"    elbow angle:      {math.degrees(self.data.qpos[3]):.1f} deg  "
              f"({math.degrees(self.data.qvel[3]):+.1f} deg/s)")

        self.anchor_hand = new_anchor_hand
        self.anchor_peg_idx = caught_peg_idx

        # Reverse at either end of the rail so the gait never stops.
        next_idx = self.anchor_peg_idx + self.direction
        if next_idx < 0 or next_idx >= len(_peg_xs):
            self.direction *= -1
            next_idx = self.anchor_peg_idx + self.direction
            print("    Reached end of rail -- reversing direction.")

        if TARGET_NUM_HOPS is not None and self.hop_count >= TARGET_NUM_HOPS:
            self.finished = True
            self.data.ctrl[0] = 0.0
            print("    Hop limit reached -- holding final catch.")
        else:
            self.target_peg_idx = next_idx
            # Target energy intentionally NOT raised: keeps speed constant.
            self._set_target_marker()
            print(f"    Next target: peg #{next_idx} (x={_peg_xs[next_idx]:+.3f} m), "
                  f"free hand is now {self._free_hand()}")
        print("=" * 64)

        self._update_marker_colors()

    def _record_and_print_reading(self, t, u):
        shoulder_deg = math.degrees(self.data.qpos[2])
        shoulder_dps = math.degrees(self.data.qvel[2])
        elbow_deg = math.degrees(self.data.qpos[3])
        elbow_dps = math.degrees(self.data.qvel[3])
        torque_nm = u * ELBOW_MAX_TORQUE_NM
        dist = self._free_hand_dist() if not self.finished else 0.0

        self.readings.append((
            round(t, 4), self.hop_count, self.finished, self.anchor_hand,
            round(self.last_E, 4), round(self.target_energy, 4),
            round(shoulder_deg, 3), round(shoulder_dps, 3),
            round(elbow_deg, 3), round(elbow_dps, 3),
            round(u, 4), round(torque_nm, 4), round(dist, 4),
        ))

        if t >= self._next_print_t:
            saturated = " (SATURATED)" if abs(u) >= MAX_CTRL * 0.98 else ""
            phase_label = "HOLDING" if self.finished else f"HOP {self.hop_count + 1} SWINGING"
            print(f"[t={t:6.2f}s] {phase_label:16s} E={self.last_E:6.2f}/{self.target_energy:5.2f} J  "
                  f"shoulder={shoulder_deg:7.1f} deg ({shoulder_dps:+7.1f} deg/s)  "
                  f"elbow={elbow_deg:7.1f} deg ({elbow_dps:+7.1f} deg/s)  "
                  f"ctrl={u:+.2f}{saturated}  tau={torque_nm:+.2f} Nm  free-hand dist={dist:.3f} m")
            self._next_print_t += PRINT_INTERVAL

    def save_readings_csv(self, path=READINGS_CSV_PATH):
        if not self.readings:
            return
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "t_s", "hop_count", "finished", "anchor_hand",
                "energy_J", "target_energy_J",
                "shoulder_deg", "shoulder_deg_s",
                "elbow_deg", "elbow_deg_s",
                "ctrl_norm", "elbow_torque_Nm", "free_hand_dist_m",
            ])
            writer.writerows(self.readings)
        print(f"Saved {len(self.readings)} readings to {path}")

    def step(self, t):
        if self.finished:
            self.data.ctrl[0] = 0.0
            self.last_u = 0.0
            self.last_E = total_mechanical_energy(self.model, self.data)
            self._record_and_print_reading(t, 0.0)
            return

        u, E = self.elbow_swingup_torque(t)
        self.data.ctrl[0] = u
        self.last_u = u
        self.last_E = E

        if self._free_hand_dist() < CAPTURE_RADIUS:
            self._do_catch(E, t)
            u = 0.0 if self.finished else u

        self._record_and_print_reading(t, u)


# ----------------------------------------------------------------------
# 3. MAIN
# ----------------------------------------------------------------------
def _build_overlay_text(controller, t):
    """Text for the on-screen telemetry panel (top-left corner)."""
    hop_total = "inf" if TARGET_NUM_HOPS is None else TARGET_NUM_HOPS
    phase = ("HOLDING (gait complete)" if controller.finished
             else f"HOP {controller.hop_count + 1} of {hop_total}")
    shoulder_deg = math.degrees(controller.data.qpos[2])
    shoulder_dps = math.degrees(controller.data.qvel[2])
    elbow_deg = math.degrees(controller.data.qpos[3])
    elbow_dps = math.degrees(controller.data.qvel[3])
    torque_nm = controller.last_u * ELBOW_MAX_TORQUE_NM
    dist = controller._free_hand_dist() if not controller.finished else 0.0
    heading = "+x" if controller.direction > 0 else "-x"

    labels = (
        "Time\n"
        "Phase\n"
        "Hops completed\n"
        "Anchor hand / heading\n"
        "Energy / target\n"
        "Shoulder angle / vel\n"
        "Elbow angle / vel\n"
        "Elbow ctrl / torque\n"
        "Free-hand distance"
    )
    values = (
        f"{t:6.2f} s\n"
        f"{phase}\n"
        f"{controller.hop_count}\n"
        f"{controller.anchor_hand} / {heading}\n"
        f"{controller.last_E:5.2f} / {controller.target_energy:5.2f} J\n"
        f"{shoulder_deg:7.1f} deg  /  {shoulder_dps:+7.1f} deg/s\n"
        f"{elbow_deg:7.1f} deg  /  {elbow_dps:+7.1f} deg/s\n"
        f"{controller.last_u:+.2f}  /  {torque_nm:+.2f} Nm\n"
        f"{dist:.3f} m"
    )
    return labels, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None,
                        help="Render offscreen and save an mp4 to this path.")
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="Simulated duration for --video mode.")
    args = parser.parse_args()

    print("=" * 64)
    print("Stage 1d: continuous multi-hop gait with anti-stall (discrete pegs)")
    print(f"  Arm length (hand -> hip), each link: {ARM:.3f} m")
    print(f"  Link mass (each):                    {LINK_MASS:.3f} kg")
    print(f"  Elbow max torque (ST3215):           {ELBOW_MAX_TORQUE_NM:.2f} N*m")
    print(f"  Elbow effort cap:                    {MAX_CTRL * 100:.0f}%")
    print(f"  Hold/peg spacing:                    {HOLD_SPACING:.3f} m")
    print(f"  Number of pegs on rail:              {len(_peg_xs)}")
    print(f"  Capture radius:                      {CAPTURE_RADIUS:.3f} m")
    print(f"  Target number of hops:               {'unlimited' if TARGET_NUM_HOPS is None else TARGET_NUM_HOPS}")
    print(f"  Playback slowdown:                   {PLAYBACK_SLOWDOWN:.2f}x")
    print(f"  Readings will be saved to:           {READINGS_CSV_PATH}")
    print("=" * 64)

    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    data = mujoco.MjData(model)

    settle_to_rest_hang(model, data)

    controller = MultiHopController(model, data)
    print(f"Initial energy (at rest hang): {controller.target_energy - ENERGY_GAIN_ABOVE_INITIAL:.2f} J, "
          f"fixed target energy: {controller.target_energy:.2f} J")

    if args.video:
        import mediapy as media  # pip install mediapy
        renderer = mujoco.Renderer(model, height=480, width=640)
        frames = []
        base_fps = 30
        # Sim time per frame stays 1/30 s; a lower output fps stretches
        # playback, which gives the slow-motion effect.
        fps = max(1, int(base_fps / PLAYBACK_SLOWDOWN))
        n_steps = int(args.seconds * base_fps)
        steps_per_frame = max(1, int((1.0 / base_fps) / model.opt.timestep))

        t = 0.0
        for _ in range(n_steps):
            for _ in range(steps_per_frame):
                controller.step(t)
                mujoco.mj_step(model, data)
                t += model.opt.timestep
            renderer.update_scene(data, camera="side")
            frames.append(renderer.render())

        media.write_video(args.video, frames, fps=fps)
        print(f"Saved video to {args.video}")
        controller.save_readings_csv()

    else:
        # Direct GLFW + MuJoCo renderer (avoids launch_passive on Windows/AMD).
        import glfw

        if not glfw.init():
            raise RuntimeError("GLFW failed to initialize.")

        window = glfw.create_window(
            1200, 700, "Acrobot - Stage 1d: Continuous Multi-Hop Gait", None, None
        )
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
        camera.elevation = -12
        camera.distance = 3.0
        camera.lookat[:] = [X0 + 0.3, 0.0, RAIL_HEIGHT - 0.15]

        mujoco.mj_forward(model, data)

        t = 0.0

        try:
            while not glfw.window_should_close(window):
                step_start = time.time()

                controller.step(t)
                mujoco.mj_step(model, data)
                t += model.opt.timestep

                # Make the camera follow the current anchor hand along the rail.
                anchor_x = _peg_xs[controller.anchor_peg_idx]
                camera.lookat[0] += 0.02 * (anchor_x + 0.1 - camera.lookat[0])

                width, height = glfw.get_framebuffer_size(window)
                viewport = mujoco.MjrRect(0, 0, width, height)

                mujoco.mjv_updateScene(
                    model, data, option, None, camera,
                    mujoco.mjtCatBit.mjCAT_ALL, scene,
                )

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

                elapsed = time.time() - step_start
                remaining = model.opt.timestep * PLAYBACK_SLOWDOWN - elapsed
                if remaining > 0:
                    time.sleep(remaining)

        finally:
            glfw.destroy_window(window)
            glfw.terminate()
            controller.save_readings_csv()


if __name__ == "__main__":
    main()