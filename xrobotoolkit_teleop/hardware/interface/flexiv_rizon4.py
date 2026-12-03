"""Flexiv RDK joint-position interface for one Rizon4 arm."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Sequence

try:
    import flexivrdk
except ImportError:  # pragma: no cover - exercised only on a machine with RDK installed
    flexivrdk = None


class FlexivRizon4Error(RuntimeError):
    """Base error for a Rizon4 command that cannot continue safely."""


class FlexivRizon4FaultError(FlexivRizon4Error):
    """Raised when the robot reports a fault. This module never clears faults."""


class FlexivRizon4NotReadyError(FlexivRizon4Error):
    """Raised when the robot is not enabled, the e-stop is engaged, or it is not operational."""


class FlexivRizon4Interface:
    """Non-real-time seven-joint position control through Flexiv RDK."""

    DOF = 7

    def __init__(
        self,
        robot_sn: str,
        network_interface_whitelist: Sequence[str],
        max_joint_velocity: Sequence[float],
        max_joint_acceleration: Sequence[float],
        robot_factory: Callable[..., Any] | None = None,
        gripper_factory: Callable[[Any], Any] | None = None,
        tool_factory: Callable[[Any], Any] | None = None,
        operational_timeout_s: float = 15.0,
    ):
        """Connect to the robot without enabling it, homing it, or sending motion."""
        self.robot_sn = robot_sn
        self.network_interface_whitelist = _clean_whitelist(network_interface_whitelist)
        self.max_joint_velocity = self._as_positive_joint_vector(
            max_joint_velocity,
            "max_joint_velocity",
        )
        self.max_joint_acceleration = self._as_positive_joint_vector(
            max_joint_acceleration,
            "max_joint_acceleration",
        )
        self.operational_timeout_s = operational_timeout_s
        self._rdk_command_lock = threading.Lock()
        self._gripper_command_lock = threading.Lock()
        self.gripper = None
        self.gripper_params = None
        self.gripper_velocity: float | None = None
        self.gripper_force_limit: float | None = None

        if robot_factory is None:
            if flexivrdk is None:
                raise ImportError(
                    "flexivrdk is not installed. Install the Flexiv RDK build that matches the connected Rizon robot."
                )
            if not self.network_interface_whitelist:
                raise ValueError(
                    "Pass the host address on the robot LAN through network_interface_whitelist."
                )
            whitelist = self.network_interface_whitelist
            print(f"RDK network interface: {', '.join(whitelist)}", flush=True)

            def robot_factory(serial_number: str, whitelist=whitelist):
                last_error: RuntimeError | None = None
                for attempt in range(3):
                    try:
                        return flexivrdk.Robot(serial_number, whitelist)
                    except RuntimeError as exc:
                        last_error = exc
                        if "Failed to sync DDK server version" not in str(exc) or attempt == 2:
                            raise
                        print(
                            f"RDK DDK handshake did not finish. Retrying ({attempt + 2}/3).",
                            flush=True,
                        )
                        time.sleep(1.0)
                raise last_error

        self.robot = robot_factory(robot_sn, self.network_interface_whitelist)

        if gripper_factory is None and flexivrdk is not None:
            gripper_factory = flexivrdk.Gripper
        if tool_factory is None and flexivrdk is not None:
            tool_factory = flexivrdk.Tool
        self._gripper_factory = gripper_factory
        self._tool_factory = tool_factory

    @classmethod
    def _as_joint_vector(cls, values: Sequence[float], name: str) -> list[float]:
        """Return a float list with exactly seven joint values."""
        vector = [float(value) for value in values]
        if len(vector) != cls.DOF:
            raise ValueError(f"{name} must contain {cls.DOF} joint values, got {len(vector)}.")
        return vector

    @classmethod
    def _as_positive_joint_vector(cls, values: Sequence[float], name: str) -> list[float]:
        """Return seven finite positive joint limits."""
        vector = cls._as_joint_vector(values, name)
        if any(not math.isfinite(value) or value <= 0.0 for value in vector):
            raise ValueError(f"{name} must contain {cls.DOF} finite positive values.")
        return vector

    def _raise_if_fault_or_not_ready(self) -> None:
        """Reject motion while the robot is faulted, e-stopped, or not operational."""
        if self.robot.fault():
            raise FlexivRizon4FaultError(
                "The robot is in a fault state. Clear the fault manually after checking the cause."
            )
        if not self.robot.estop_released():
            raise FlexivRizon4NotReadyError("The e-stop is engaged. Joint motion is disabled.")
        if not self.robot.operational():
            raise FlexivRizon4NotReadyError("The robot is not operational. Joint motion is disabled.")

    def prepare_joint_position_control(
        self,
        auto_enable: bool,
        gripper_device_name: str | None = None,
        gripper_tool_name: str | None = None,
        gripper_manual_init: bool = False,
        gripper_velocity: float | None = None,
        gripper_force_limit: float | None = None,
    ) -> None:
        """Optionally prepare a gripper, then switch to NRT_JOINT_POSITION."""
        if self.robot.fault():
            raise FlexivRizon4FaultError(
                "The robot is in a fault state. This program does not call ClearFault."
            )
        if not self.robot.estop_released():
            raise FlexivRizon4NotReadyError("The e-stop is engaged. Joint-position control was not started.")

        if not self.robot.operational():
            if not auto_enable:
                raise FlexivRizon4NotReadyError(
                    "The robot is not operational. Enable it in Flexiv Elements, or pass --auto-enable."
                )
            self.robot.Enable()
            deadline = time.monotonic() + self.operational_timeout_s
            while not self.robot.operational():
                if self.robot.fault():
                    raise FlexivRizon4FaultError(
                        "A fault occurred while enabling. This program does not clear faults."
                    )
                if time.monotonic() >= deadline:
                    raise FlexivRizon4NotReadyError("Timed out waiting for the robot to become operational.")
                time.sleep(0.1)

        if gripper_device_name:
            if not gripper_tool_name:
                raise ValueError("gripper_tool_name is required when a gripper device is set.")
            self._prepare_gripper(
                device_name=gripper_device_name,
                tool_name=gripper_tool_name,
                manual_init=gripper_manual_init,
                velocity=gripper_velocity,
                force_limit=gripper_force_limit,
            )

        if flexivrdk is None:
            raise ImportError("flexivrdk is not installed, so NRT_JOINT_POSITION cannot be selected.")
        self.robot.SwitchMode(flexivrdk.Mode.NRT_JOINT_POSITION)

    @staticmethod
    def _resolve_gripper_setting(
        requested: float | None,
        minimum: float,
        maximum: float,
    ) -> float:
        """Use one quarter of the device range when the caller does not pass a value."""
        value = minimum + 0.25 * (maximum - minimum) if requested is None else float(requested)
        return min(max(value, minimum), maximum)

    def _prepare_gripper(
        self,
        device_name: str,
        tool_name: str,
        manual_init: bool,
        velocity: float | None,
        force_limit: float | None,
    ) -> None:
        """Enable the gripper while the robot is still idle, then switch its tool."""
        if self._gripper_factory is None or self._tool_factory is None:
            raise ImportError("flexivrdk gripper or tool support is not available.")

        self.gripper = self._gripper_factory(self.robot)
        tool = self._tool_factory(self.robot)
        self.gripper.Enable(device_name)
        tool.Switch(tool_name)
        if manual_init:
            self.gripper.Init()

        self.gripper_params = self.gripper.params()
        self.gripper_velocity = self._resolve_gripper_setting(
            velocity,
            self.gripper_params.min_vel,
            self.gripper_params.max_vel,
        )
        self.gripper_force_limit = self._resolve_gripper_setting(
            force_limit,
            self.gripper_params.min_force,
            self.gripper_params.max_force,
        )
        print(
            f"Gripper {self.gripper_params.name} | "
            f"width [{self.gripper_params.min_width:.4f}, {self.gripper_params.max_width:.4f}] m | "
            f"velocity {self.gripper_velocity:.4f} m/s | "
            f"force {self.gripper_force_limit:.2f} N",
            flush=True,
        )

    @property
    def gripper_enabled(self) -> bool:
        """Whether a gripper device was enabled."""
        return self.gripper is not None and self.gripper_params is not None

    def get_gripper_width_limits(self) -> tuple[float, float]:
        """Return the gripper width limits in meters."""
        if not self.gripper_enabled:
            raise FlexivRizon4NotReadyError("The gripper is not enabled.")
        return float(self.gripper_params.min_width), float(self.gripper_params.max_width)

    def move_gripper(self, target_width: float) -> None:
        """Move the gripper in position mode, clamped to its width range."""
        min_width, max_width = self.get_gripper_width_limits()
        width = min(max(float(target_width), min_width), max_width)
        with self._gripper_command_lock:
            self.gripper.Move(width, self.gripper_velocity, self.gripper_force_limit)

    def get_gripper_state(self) -> dict[str, float | bool]:
        """Read gripper width, force, and motion state."""
        if not self.gripper_enabled:
            return {}
        with self._gripper_command_lock:
            state = self.gripper.states()
        return {
            "width": float(state.width),
            "force": float(state.force),
            "is_moving": bool(state.is_moving),
        }

    def stop_gripper(self) -> None:
        """Stop the gripper at its current width."""
        if self.gripper_enabled:
            with self._gripper_command_lock:
                self.gripper.Stop()

    def get_joint_positions(self) -> list[float]:
        """Read the measured joint positions in radians."""
        return self._as_joint_vector(self.robot.states().q, "robot.states().q")

    def get_joint_velocities(self) -> list[float]:
        """Read the measured joint velocities."""
        return self._as_joint_vector(self.robot.states().dq, "robot.states().dq")

    def send_joint_position(self, target_joint_position: Sequence[float]) -> None:
        """Send one joint-position target using the caller-supplied motion limits."""
        with self._rdk_command_lock:
            self._raise_if_fault_or_not_ready()
            target = self._as_joint_vector(target_joint_position, "target_joint_position")
            self.robot.SendJointPosition(
                target,
                [0.0] * self.DOF,
                self.max_joint_velocity,
                self.max_joint_acceleration,
            )

    def start_home(self) -> None:
        """Switch to primitive execution and start the RDK Home primitive."""
        if flexivrdk is None:
            raise ImportError("flexivrdk is not installed, so the Home primitive cannot run.")

        with self._gripper_command_lock:
            with self._rdk_command_lock:
                self._raise_if_fault_or_not_ready()
                self.robot.SwitchMode(flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION)
                self.robot.ExecutePrimitive("Home", {})

    def home_reached(self) -> bool:
        """Return the Home primitive reachedTarget flag."""
        primitive_states = self.robot.primitive_states()
        if "reachedTarget" not in primitive_states:
            raise FlexivRizon4Error("The Home primitive did not report reachedTarget.")
        return bool(primitive_states["reachedTarget"])

    def resume_joint_position_control(self) -> None:
        """Return to NRT_JOINT_POSITION after Home finishes."""
        if flexivrdk is None:
            raise ImportError("flexivrdk is not installed, so NRT_JOINT_POSITION cannot be restored.")

        with self._rdk_command_lock:
            self._raise_if_fault_or_not_ready()
            self.robot.SwitchMode(flexivrdk.Mode.NRT_JOINT_POSITION)

    def stop(self) -> None:
        """Stop the current RDK motion without homing."""
        with self._rdk_command_lock:
            self.robot.Stop()


def _clean_whitelist(values: Sequence[str]) -> list[str]:
    return [str(value).strip() for value in values if str(value).strip()]
