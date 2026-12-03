"""Run Pico teleoperation for one Flexiv Rizon4 arm."""

import math

import tyro

from xrobotoolkit_teleop.hardware.flexiv_rizon4_teleop_controller import (
    DEFAULT_RIZON4_URDF_PATH,
    FlexivRizon4TeleopController,
)


def _require_joint_limits(values: list[float], name: str) -> list[float]:
    limits = [float(value) for value in values]
    if len(limits) != 7 or any(not math.isfinite(value) or value <= 0.0 for value in limits):
        raise ValueError(f"{name} requires seven finite positive numbers.")
    return limits


def main(
    robot_sn: str,
    network_interface: str,
    max_joint_velocity: list[float],
    max_joint_acceleration: list[float],
    robot_urdf_path: str = DEFAULT_RIZON4_URDF_PATH,
    scale_factor: float = 1.0,
    visualize_placo: bool = False,
    control_rate_hz: int = 50,
    auto_enable: bool = False,
    gripper_device_name: str = "",
    gripper_tool_name: str = "",
):
    """
    Main function to run Flexiv Rizon4 hardware teleoperation.
    """
    if not robot_sn.strip():
        raise ValueError("Pass the robot serial number with --robot-sn, for example Rizon4-XXXXXX.")
    if not network_interface.strip():
        raise ValueError("Pass the host address on the robot LAN with --network-interface.")

    controller = FlexivRizon4TeleopController(
        robot_sn=robot_sn.strip(),
        network_interface_whitelist=[network_interface.strip()],
        max_joint_velocity=_require_joint_limits(max_joint_velocity, "--max-joint-velocity"),
        max_joint_acceleration=_require_joint_limits(
            max_joint_acceleration,
            "--max-joint-acceleration",
        ),
        robot_urdf_path=robot_urdf_path,
        scale_factor=scale_factor,
        visualize_placo=visualize_placo,
        control_rate_hz=control_rate_hz,
        auto_enable=auto_enable,
        gripper_device_name=gripper_device_name or None,
        gripper_tool_name=gripper_tool_name or None,
    )
    controller.run()


if __name__ == "__main__":
    tyro.cli(main)
