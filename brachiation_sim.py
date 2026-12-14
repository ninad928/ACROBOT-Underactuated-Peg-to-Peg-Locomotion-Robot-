import time
import numpy as np
import mujoco
import mujoco.viewer

# 1. Complete MJCF XML Model Definition
MJCF_MODEL = """
<mujoco model="brachiation_v_robot">
  <compiler angle="degree" coordinate="local"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>

  <default>
    <joint limited="true" damping="0.1"/>
    <geom friction="1.2 0.005 0.0001"/>
  </default>

  <worldbody>
    <!-- Overhead Support Bar -->
    <geom name="rail" type="cylinder" size="0.015" fromto="-2 0 1.2 2 0 1.2" rgba="0.5 0.5 0.5 1"/>

    <!-- Robot Central Hub (2D Planar Motion) -->
    <body name="hub" pos="0 0 0.8">
      <joint name="root_x" type="slide" axis="1 0 0" limited="false"/>
      <joint name="root_z" type="slide" axis="0 0 1" limited="false"/>
      <joint name="root_pitch" type="hinge" axis="0 1 0" limited="false"/>
      <geom type="sphere" size="0.03" rgba="0.2 0.2 0.2 1"/>

      <!-- Left Arm -->
      <body name="left_arm" pos="0 0 0">
        <joint name="left_shoulder" type="hinge" axis="0 1 0" range="-120 120"/>
        <geom type="capsule" size="0.015" fromto="0 0 0 -0.2 0 0.4" rgba="0.8 0.8 0.8 1"/>
        <site name="left_gyro_site" pos="-0.1 0 0.2"/>

        <!-- Left Active Gripper -->
        <body name="left_gripper" pos="-0.2 0 0.4">
          <geom type="sphere" size="0.02" rgba="0.1 0.1 0.1 1"/>
          <body name="left_finger_1" pos="0 0 0">
            <joint name="left_clamp_1" type="hinge" axis="0 1 0" range="-60 60"/>
            <geom type="capsule" size="0.008" fromto="0 0 0 0.03 0 0.04" rgba="0.9 0.2 0.2 1"/>
          </body>
          <body name="left_finger_2" pos="0 0 0">
            <joint name="left_clamp_2" type="hinge" axis="0 1 0" range="-60 60"/>
            <geom type="capsule" size="0.008" fromto="0 0 0 -0.03 0 0.04" rgba="0.9 0.2 0.2 1"/>
          </body>
        </body>
      </body>

      <!-- Right Arm -->
      <body name="right_arm" pos="0 0 0">
        <joint name="right_shoulder" type="hinge" axis="0 1 0" range="-120 120"/>
        <geom type="capsule" size="0.015" fromto="0 0 0 0.2 0 0.4" rgba="0.8 0.8 0.8 1"/>
        <site name="right_gyro_site" pos="0.1 0 0.2"/>

        <!-- Right Active Gripper -->
        <body name="right_gripper" pos="0.2 0 0.4">
          <geom type="sphere" size="0.02" rgba="0.1 0.1 0.1 1"/>
          <body name="right_finger_1" pos="0 0 0">
            <joint name="right_clamp_1" type="hinge" axis="0 1 0" range="-60 60"/>
            <geom type="capsule" size="0.008" fromto="0 0 0 0.03 0 0.04" rgba="0.2 0.9 0.2 1"/>
          </body>
          <body name="right_finger_2" pos="0 0 0">
            <joint name="right_clamp_2" type="hinge" axis="0 1 0" range="-60 60"/>
            <geom type="capsule" size="0.008" fromto="0 0 0 -0.03 0 0.04" rgba="0.2 0.9 0.2 1"/>
          </body>
        </body>
      </body>

    </body>
  </worldbody>

  <actuator>
    <position joint="left_shoulder" kp="10" kv="1"/>
    <position joint="right_shoulder" kp="10" kv="1"/>
    <position joint="left_clamp_1" kp="5" kv="0.5"/>
    <position joint="left_clamp_2" kp="5" kv="0.5"/>
    <position joint="right_clamp_1" kp="5" kv="0.5"/>
    <position joint="right_clamp_2" kp="5" kv="0.5"/>
  </actuator>

  <sensor>
    <gyro name="left_arm_gyro" site="left_gyro_site"/>
    <gyro name="right_arm_gyro" site="right_gyro_site"/>
    <jointpos name="left_shoulder_pos" joint="left_shoulder"/>
    <jointpos name="right_shoulder_pos" joint="right_shoulder"/>
  </sensor>
</mujoco>
"""

# 2. Simulation Execution
def run_simulation():
    model = mujoco.MjModel.from_xml_string(MJCF_MODEL)
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            
            # Oscillate shoulder angles
            t = data.time
            data.ctrl[0] = 30 * np.sin(2 * t)   # Left shoulder
            data.ctrl[1] = -30 * np.sin(2 * t)  # Right shoulder
            
            # Clamp grippers
            data.ctrl[2] = -40
            data.ctrl[3] = 40
            data.ctrl[4] = -40
            data.ctrl[5] = 40

            mujoco.mj_step(model, data)
            viewer.sync()
            
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    run_simulation()