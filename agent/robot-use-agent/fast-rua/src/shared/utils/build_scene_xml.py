from shared.constants.world import (
    CUBE_COLORS,
    CUBE_HALF_SIZE_M,
    HAND_JOINT_RANGES,
    IMAGE_SIZE,
    MAX_FINGER_OPENING_M,
    PHYSICS_STEP_S,
    PLATE_HALF_HEIGHT_M,
    PLATE_RADIUS_M,
    SHOULDER,
    TABLE_CENTER_XY,
    TABLE_HALF_SIZE_XY,
)

SCENE_XML = """
<mujoco model="tabletop">
    <compiler angle="radian"/>
    <option timestep="{timestep}" cone="elliptic" impratio="10" integrator="implicitfast"/>
    <visual>
        <global offwidth="{image_size}" offheight="{image_size}"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
    </visual>
    <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.82 0.9" rgb2="0.95 0.95 0.95" width="64" height="64"/>
        <texture name="floor" type="2d" builtin="checker" rgb1="0.55 0.55 0.58" rgb2="0.65 0.65 0.68" width="256" height="256"/>
        <material name="floor" texture="floor" texrepeat="6 6"/>
    </asset>
    <worldbody>
        <light pos="0.8 0.3 1.6" dir="-0.2 -0.1 -1" diffuse="0.6 0.6 0.6"/>
        <geom name="floor" type="plane" pos="0 0 -0.75" size="4 4 0.1" material="floor"/>
        <body name="table" pos="{table_x} {table_y} -0.02">
            <geom name="table" type="box" size="{table_half_x} {table_half_y} 0.02" rgba="0.78 0.62 0.44 1"
                    friction="1 0.005 0.0001"/>
        </body>
        <!-- The arm's pedestal, for the pictures only: the hand floats, so nothing collides with it. -->
        <geom name="pedestal" type="cylinder" pos="0 0 -0.2" size="0.09 0.55" rgba="0.35 0.35 0.38 1"
                contype="0" conaffinity="0"/>
        <geom name="shoulder" type="sphere" pos="{shoulder_x} {shoulder_y} {shoulder_z}" size="0.07"
                rgba="0.9 0.9 0.92 1" contype="0" conaffinity="0"/>
        <camera name="agentview" pos="1.45 0 0.78" xyaxes="0 1 0 -0.676 0 0.737" fovy="45"/>

        <body name="hand" gravcomp="1">
            <joint name="hand_x" type="slide" axis="1 0 0" damping="200" range="{x_min} {x_max}"/>
            <joint name="hand_y" type="slide" axis="0 1 0" damping="200" range="{y_min} {y_max}"/>
            <joint name="hand_z" type="slide" axis="0 0 1" damping="200" range="{z_min} {z_max}"/>
            <joint name="hand_yaw" type="hinge" axis="0 0 1" damping="3" armature="0.01" range="-3.3 3.3"/>
            <site name="grasp" pos="0 0 0" size="0.004" rgba="1 0 0 0"/>
            <geom name="palm" type="box" pos="0 0 0.062" size="0.022 0.055 0.012" rgba="0.92 0.92 0.94 1" mass="0.3"/>
            <geom name="wrist" type="cylinder" pos="0 0 0.13" size="0.03 0.056" rgba="0.92 0.92 0.94 1" mass="0.2"/>
            <!-- Pointing down at yaw 0, up in the wrist picture is -x and right is +y (Fast-RUA's prompt). -->
            <camera name="wrist" pos="0.055 0 0.07" xyaxes="0 1 0 -1 0 0" fovy="75"/>
            <body name="finger_left" gravcomp="1">
                <joint name="finger_left" type="slide" axis="0 1 0" range="0 {finger_max}" damping="4" armature="0.002"/>
                <geom name="finger_left" type="box" pos="0 0.007 0.022" size="0.012 0.007 0.03" rgba="0.25 0.25 0.28 1"
                        friction="2 0.05 0.001" condim="4" mass="0.05"/>
            </body>
            <body name="finger_right" gravcomp="1">
                <joint name="finger_right" type="slide" axis="0 -1 0" range="0 {finger_max}" damping="4" armature="0.002"/>
                <geom name="finger_right" type="box" pos="0 -0.007 0.022" size="0.012 0.007 0.03" rgba="0.25 0.25 0.28 1"
                        friction="2 0.05 0.001" condim="4" mass="0.05"/>
            </body>
        </body>

        <body name="plate" pos="0.6 0 {plate_half_height}">
            <geom name="plate" type="cylinder" size="{plate_radius} {plate_half_height}" rgba="0.96 0.96 0.96 1"/>
        </body>
{cubes}
    </worldbody>
    <contact>
        <exclude body1="finger_left" body2="finger_right"/>
    </contact>
    <actuator>
        <position name="hand_x" joint="hand_x" kp="3000" forcerange="-80 80"/>
        <position name="hand_y" joint="hand_y" kp="3000" forcerange="-80 80"/>
        <position name="hand_z" joint="hand_z" kp="3000" forcerange="-80 80"/>
        <position name="hand_yaw" joint="hand_yaw" kp="30" forcerange="-5 5"/>
        <position name="finger_left" joint="finger_left" kp="400" forcerange="-12 12" ctrlrange="0 {finger_max}"/>
        <position name="finger_right" joint="finger_right" kp="400" forcerange="-12 12" ctrlrange="0 {finger_max}"/>
    </actuator>
</mujoco>
"""

CUBE_XML = """        <body name="{name}" pos="0.6 0 {half_size}">
            <freejoint name="{name}"/>
            <geom name="{name}" type="box" size="{half_size} {half_size} {half_size}" rgba="{r} {g} {b} 1"
                    mass="0.05" friction="1.5 0.02 0.001" condim="4"/>
        </body>"""


def build_scene_xml() -> str:
    cubes = "\n".join(
        CUBE_XML.format(
            name=f"{color}_cube",
            half_size=CUBE_HALF_SIZE_M,
            r=rgb[0],
            g=rgb[1],
            b=rgb[2],
        )
        for color, rgb in CUBE_COLORS.items()
    )
    return SCENE_XML.format(
        timestep=PHYSICS_STEP_S,
        image_size=IMAGE_SIZE,
        table_x=TABLE_CENTER_XY[0],
        table_y=TABLE_CENTER_XY[1],
        table_half_x=TABLE_HALF_SIZE_XY[0],
        table_half_y=TABLE_HALF_SIZE_XY[1],
        shoulder_x=SHOULDER[0],
        shoulder_y=SHOULDER[1],
        shoulder_z=SHOULDER[2],
        x_min=HAND_JOINT_RANGES["x"][0],
        x_max=HAND_JOINT_RANGES["x"][1],
        y_min=HAND_JOINT_RANGES["y"][0],
        y_max=HAND_JOINT_RANGES["y"][1],
        z_min=HAND_JOINT_RANGES["z"][0],
        z_max=HAND_JOINT_RANGES["z"][1],
        finger_max=MAX_FINGER_OPENING_M,
        plate_radius=PLATE_RADIUS_M,
        plate_half_height=PLATE_HALF_HEIGHT_M,
        cubes=cubes,
    )
