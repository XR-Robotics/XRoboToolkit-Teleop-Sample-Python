"""Pico teleoperation controller for one Flexiv Rizon4 arm."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Sequence

import numpy as np

from xrobotoolkit_teleop.common.base_hardware_teleop_controller import (
    HardwareTeleopController,
)
from xrobotoolkit_teleop.hardware.interface.flexiv_rizon4 import FlexivRizon4Interface
from xrobotoolkit_teleop.utils.geometry import R_HEADSET_TO_WORLD
from xrobotoolkit_teleop.utils.parallel_gripper_utils import (
    calc_parallel_gripper_position,
)
from xrobotoolkit_teleop.utils.path_utils import ASSET_PATH


DEFAULT_RIZON4_URDF_PATH = os.path.join(ASSET_PATH, "flexiv/rizon4/urdf/Rizon4.urdf")
GRIPPER_COMMAND_RATE_HZ = 50.0
GRIPPER_WIDTH_DEADBAND_M = 0.001
GRIPPER_TRIGGER_FILTER_ALPHA = 0.35
GRIPPER_TRIGGER_ENDPOINT_DEADBAND = 0.01
GRIPPER_OPENING_HYSTERESIS = 0.01
GRIPPER_SETTLE_DELAY_S = 0.15
JOINT_REFERENCE_WEIGHT = 1e-3


def build_rizon4_manipulator_config() -> dict[str, dict[str, Any]]:
    """Build the single-arm Pico mapping for the Rizon4 flange."""
    return {
        "right_hand": {
            "link_name": "flange",
            "pose_source": "right_controller",
            "control_trigger": "right_grip",
            "control_mode": "pose",
        }
    }


class FlexivRizon4TeleopController(HardwareTeleopController):
    """Send Placo joint targets to a Rizon4 through Flexiv RDK."""

    def __init__(
        self,
        robot_sn: str,
        network_interface_whitelist: Sequence[str],
        max_joint_velocity: Sequence[float],
        max_joint_acceleration: Sequence[float],
        robot_urdf_path: str = DEFAULT_RIZON4_URDF_PATH,
        scale_factor: float = 1.0,
        auto_enable: bool = False,
        operational_timeout_s: float = 15.0,
        home_timeout_s: float = 60.0,
        gripper_device_name: str | None = None,
        gripper_tool_name: str | None = None,
        gripper_manual_init: bool = False,
        gripper_velocity: float | None = None,
        gripper_force_limit: float | None = None,
        visualize_placo: bool = False,
        control_rate_hz: int = 50,
    ):
        """Connect RDK before the headset client. Startup does not enable, home, or clear faults."""
        self.robot_sn = robot_sn
        self.network_interface_whitelist = list(network_interface_whitelist)
        self.auto_enable = auto_enable
        self.max_joint_velocity = list(max_joint_velocity)
        self.max_joint_acceleration = list(max_joint_acceleration)
        self.operational_timeout_s = operational_timeout_s
        self.home_timeout_s = home_timeout_s
        self.gripper_device_name = gripper_device_name
        self.gripper_tool_name = gripper_tool_name
        self.gripper_manual_init = gripper_manual_init
        self.gripper_velocity = gripper_velocity
        self.gripper_force_limit = gripper_force_limit
        self.gripper_enabled = bool(gripper_device_name)
        self._gripper_target_lock = threading.Lock()
        self._gripper_stop_event = threading.Event()
        self._gripper_priority_event = threading.Event()
        self._gripper_thread: threading.Thread | None = None
        self._pending_gripper_width: float | None = None
        self._pending_gripper_target_time = 0.0
        self._last_gripper_target_change_time = 0.0
        self._gripper_final_target_pending = False
        self._gripper_endpoint_pending = False
        self._gripper_opening_pending = False
        self.last_gripper_target: float | None = None
        self._filtered_gripper_trigger: float | None = None
        self.last_gripper_trigger_raw: float | None = None
        self.last_gripper_trigger_filtered: float | None = None
        self.joint_reference_weight = JOINT_REFERENCE_WEIGHT
        self.joint_reference_task = None
        self.arm_name = "right_hand"
        self.robot_interface: FlexivRizon4Interface | None = None
        self.rizon4_joint_slice: slice | None = None
        self.current_joint_position: np.ndarray | None = None
        self.last_joint_target: np.ndarray | None = None
        self._robot_setup_finished = False
        self._home_state_lock = threading.Lock()
        self._home_in_progress = False
        self._home_cancel_event = threading.Event()
        self._home_thread: threading.Thread | None = None
        self._home_timeout_timer: threading.Timer | None = None
        self._home_timed_out = False
        self._home_completion_started = False
        self._prev_a_button_state = False
        self._state_lock = threading.Lock()

        # The shared base creates the XR client during super().__init__.
        # Open RDK first so that client does not overlap the DDK handshake.
        self._robot_setup()
        super().__init__(
            robot_urdf_path=robot_urdf_path,
            manipulator_config=build_rizon4_manipulator_config(),
            R_headset_world=R_HEADSET_TO_WORLD,
            floating_base=False,
            scale_factor=scale_factor,
            visualize_placo=visualize_placo,
            control_rate_hz=control_rate_hz,
            enable_log_data=False,
            log_dir="logs/flexiv_rizon4",
            log_freq=float(control_rate_hz),
            enable_camera=False,
            camera_fps=30,
        )

    def _robot_setup(self) -> None:
        """Connect RDK and enter joint-position control. Repeated calls do nothing."""
        if self._robot_setup_finished:
            return

        self.robot_interface = FlexivRizon4Interface(
            robot_sn=self.robot_sn,
            network_interface_whitelist=self.network_interface_whitelist,
            max_joint_velocity=self.max_joint_velocity,
            max_joint_acceleration=self.max_joint_acceleration,
            operational_timeout_s=self.operational_timeout_s,
        )
        self.robot_interface.prepare_joint_position_control(
            auto_enable=self.auto_enable,
            gripper_device_name=self.gripper_device_name,
            gripper_tool_name=self.gripper_tool_name,
            gripper_manual_init=self.gripper_manual_init,
            gripper_velocity=self.gripper_velocity,
            gripper_force_limit=self.gripper_force_limit,
        )
        self.gripper_enabled = self.robot_interface.gripper_enabled
        self._robot_setup_finished = True

    def _placo_setup(self) -> None:
        """Create the Placo solver and seed it with the measured arm joints."""
        super()._placo_setup()
        first_joint_offset = self.placo_robot.get_joint_offset("joint1")
        last_joint_offset = self.placo_robot.get_joint_offset("joint7")
        self.rizon4_joint_slice = slice(first_joint_offset, last_joint_offset + 1)
        self._update_robot_state()
        self.placo_robot.update_kinematics()
        self.sync_end_effector_poses_to_placo_tasks()
        self._initialize_joint_reference_task()

    def _initialize_joint_reference_task(self) -> None:
        """Add a soft joint reference at the measured posture."""
        if self.joint_reference_weight <= 0.0:
            return
        self.joint_reference_task = self.solver.add_joints_task()
        self._set_joint_reference_to_current_position()
        self.joint_reference_task.configure(
            "initial_joint_reference",
            "soft",
            self.joint_reference_weight,
        )

    def _set_joint_reference_to_current_position(self) -> None:
        """Point the soft joint reference at the latest measured joints."""
        if self.joint_reference_task is None or self.current_joint_position is None:
            return
        self.joint_reference_task.set_joints(
            {
                f"joint{joint_index}": float(joint_position)
                for joint_index, joint_position in enumerate(self.current_joint_position, start=1)
            }
        )

    def _initialize_camera(self) -> None:
        """This example does not open cameras."""
        self.camera_interface = None

    def _update_robot_state(self) -> None:
        """Copy measured RDK joints into the Placo arm slice."""
        if self.robot_interface is None or self.rizon4_joint_slice is None:
            return
        joint_position = np.asarray(self.robot_interface.get_joint_positions(), dtype=float)
        with self._state_lock:
            self.current_joint_position = joint_position
            self.placo_robot.state.q[self.rizon4_joint_slice] = joint_position

    def _send_command(self) -> None:
        """Send the IK target while the grip is held, otherwise hold the measured joints."""
        if self.robot_interface is None or self.rizon4_joint_slice is None:
            return
        with self._home_state_lock:
            if self._home_in_progress:
                return
            with self._state_lock:
                current_joint_position = (
                    None if self.current_joint_position is None else self.current_joint_position.copy()
                )
            if current_joint_position is None:
                self._update_robot_state()
                with self._state_lock:
                    current_joint_position = (
                        None
                        if self.current_joint_position is None
                        else self.current_joint_position.copy()
                    )
            if current_joint_position is None:
                return

            if self.active.get(self.arm_name, False):
                target_joint_position = self.placo_robot.state.q[self.rizon4_joint_slice].copy()
            else:
                target_joint_position = current_joint_position

            self.robot_interface.send_joint_position(target_joint_position)
            with self._state_lock:
                self.last_joint_target = target_joint_position.copy()

    def _reset_gripper_trigger_filter(self) -> None:
        """Clear the trigger filter so the next grip starts from the live trigger."""
        self._filtered_gripper_trigger = None
        with self._gripper_target_lock:
            self._pending_gripper_width = None
            self._pending_gripper_target_time = 0.0
            self._last_gripper_target_change_time = 0.0
            self._gripper_final_target_pending = False
            self._gripper_endpoint_pending = False
            self._gripper_opening_pending = False
        self._gripper_priority_event.clear()

    def _condition_gripper_trigger(self, raw_trigger: float) -> float:
        """Filter the trigger while keeping both travel endpoints reachable."""
        trigger_value = min(max(float(raw_trigger), 0.0), 1.0)
        endpoint_deadband = GRIPPER_TRIGGER_ENDPOINT_DEADBAND
        if trigger_value <= endpoint_deadband:
            self._filtered_gripper_trigger = 0.0
        elif trigger_value >= 1.0 - endpoint_deadband:
            self._filtered_gripper_trigger = 1.0
        elif self._filtered_gripper_trigger is None:
            self._filtered_gripper_trigger = trigger_value
        else:
            alpha = GRIPPER_TRIGGER_FILTER_ALPHA
            self._filtered_gripper_trigger += alpha * (trigger_value - self._filtered_gripper_trigger)
        return self._filtered_gripper_trigger

    def _update_gripper_target(self) -> None:
        """Map the right trigger to gripper width while the right grip is held."""
        if not self.gripper_enabled or self.robot_interface is None or self._is_home_in_progress():
            return
        if self.xr_client.get_key_value_by_name("right_grip") <= 0.9:
            self._reset_gripper_trigger_filter()
            return

        raw_trigger = min(max(float(self.xr_client.get_key_value_by_name("right_trigger")), 0.0), 1.0)
        opening_requested = (
            self._filtered_gripper_trigger is not None
            and raw_trigger <= self._filtered_gripper_trigger - GRIPPER_OPENING_HYSTERESIS
        )
        if opening_requested:
            self._filtered_gripper_trigger = raw_trigger
            trigger_value = raw_trigger
        else:
            trigger_value = self._condition_gripper_trigger(raw_trigger)
        self.last_gripper_trigger_raw = raw_trigger
        self.last_gripper_trigger_filtered = trigger_value
        min_width, max_width = self.robot_interface.get_gripper_width_limits()
        target_width = calc_parallel_gripper_position(
            open_pos=max_width,
            close_pos=min_width,
            percentage=trigger_value,
        )
        target_update_time = time.monotonic()
        priority_wakeup = False
        with self._gripper_target_lock:
            previous_target = self._pending_gripper_width
            target_changed = previous_target is None or not np.isclose(
                target_width,
                previous_target,
                rtol=0.0,
                atol=1e-9,
            )
            if target_changed:
                if (
                    previous_target is None
                    or abs(target_width - previous_target) >= GRIPPER_WIDTH_DEADBAND_M
                ):
                    self._last_gripper_target_change_time = target_update_time
                self._gripper_final_target_pending = True
                self._gripper_endpoint_pending = trigger_value in (0.0, 1.0)
                if opening_requested:
                    self._gripper_opening_pending = True
                priority_wakeup = (
                    previous_target is None or self._gripper_endpoint_pending or opening_requested
                )
            self._pending_gripper_width = target_width
            if target_changed:
                self._pending_gripper_target_time = target_update_time
        if priority_wakeup:
            self._gripper_priority_event.set()

    def _select_gripper_target_for_command(self, now: float | None = None) -> float | None:
        """Choose the latest gripper width that should be sent on this cycle."""
        current_time = time.monotonic() if now is None else now
        with self._gripper_target_lock:
            target_width = self._pending_gripper_width
            if target_width is None:
                return None
            exceeds_moving_deadband = (
                self.last_gripper_target is None
                or abs(target_width - self.last_gripper_target) >= GRIPPER_WIDTH_DEADBAND_M
            )
            final_correction_due = (
                self._gripper_final_target_pending
                and current_time - self._last_gripper_target_change_time >= GRIPPER_SETTLE_DELAY_S
            )
            if (
                exceeds_moving_deadband
                or self._gripper_endpoint_pending
                or self._gripper_opening_pending
                or final_correction_due
            ):
                return target_width
        return None

    def _mark_gripper_target_delivered(self, target_width: float) -> None:
        """Record a delivered gripper target without dropping a newer pending target."""
        with self._gripper_target_lock:
            self.last_gripper_target = target_width
            if self._pending_gripper_width is not None and np.isclose(
                self._pending_gripper_width,
                target_width,
                rtol=0.0,
                atol=1e-9,
            ):
                self._gripper_final_target_pending = False
                self._gripper_endpoint_pending = False
                self._gripper_opening_pending = False

    def _gripper_worker(self) -> None:
        """Send coalesced gripper widths on a separate thread."""
        period_s = 1.0 / GRIPPER_COMMAND_RATE_HZ
        while True:
            self._gripper_priority_event.wait(period_s)
            self._gripper_priority_event.clear()
            if self._gripper_stop_event.is_set():
                return
            target_width = self._select_gripper_target_for_command()
            if target_width is None or self._is_home_in_progress():
                continue
            try:
                self.robot_interface.move_gripper(target_width)
                self._mark_gripper_target_delivered(target_width)
            except Exception as exc:
                print(f"Gripper command failed. The gripper thread has stopped: {exc}")
                self._gripper_stop_event.set()
                return

    def _start_gripper_worker(self) -> None:
        """Start the gripper thread when a gripper was configured."""
        if not self.gripper_enabled or (
            self._gripper_thread is not None and self._gripper_thread.is_alive()
        ):
            return
        self._gripper_stop_event.clear()
        self._gripper_thread = threading.Thread(
            name="_rizon4_gripper_thread",
            target=self._gripper_worker,
            daemon=True,
        )
        self._gripper_thread.start()

    def _stop_gripper_worker(self) -> None:
        """Stop the gripper thread without changing the gripper width."""
        if not getattr(self, "gripper_enabled", False):
            return
        self._gripper_stop_event.set()
        self._gripper_priority_event.set()
        if self._gripper_thread is not None:
            self._gripper_thread.join(timeout=2.0)
            self._gripper_thread = None

    def _is_home_in_progress(self) -> bool:
        """Return whether Home currently owns the arm."""
        with self._home_state_lock:
            return self._home_in_progress

    def _pre_ik_update(self) -> None:
        """Start Home once on the rising edge of the A button."""
        a_button_state = self.xr_client.get_button_state_by_name("A")
        if a_button_state and not self._prev_a_button_state:
            self._start_home_if_idle()
        self._prev_a_button_state = a_button_state

    def _start_home_if_idle(self) -> None:
        """Start one background Home thread."""
        with self._home_state_lock:
            if self._home_in_progress:
                print("Home is already running. Ignoring the repeated A button.")
                return
            self._home_in_progress = True
            self._home_cancel_event.clear()
            self._home_timed_out = False
            self._home_completion_started = False
            self._home_timeout_timer = None
            self._home_thread = threading.Thread(
                name="_rizon4_home_thread",
                target=self._run_home,
                daemon=True,
            )
            self._home_thread.start()

    def _run_home(self) -> None:
        """Run the RDK Home primitive and resynchronize Pico control when it arrives."""
        home_succeeded = False
        try:
            if self.robot_interface is None:
                raise RuntimeError("The RDK interface is not ready, so Home cannot run.")
            self.robot_interface.start_home()
            print("A button received. Rizon4 is moving to the RDK Home pose.")
            self._home_timeout_timer = threading.Timer(self.home_timeout_s, self._stop_home_after_timeout)
            self._home_timeout_timer.daemon = True
            self._home_timeout_timer.start()
            while not self._home_cancel_event.is_set():
                if self._home_has_timed_out():
                    return
                if self.robot_interface.home_reached():
                    with self._home_state_lock:
                        if self._home_cancel_event.is_set() or self._home_timed_out:
                            return
                        self._home_completion_started = True
                        if self._home_timeout_timer is not None:
                            self._home_timeout_timer.cancel()
                        self.robot_interface.resume_joint_position_control()
                    self._synchronize_after_home()
                    home_succeeded = True
                    print("Rizon4 reached Home. Pico teleoperation has been resynchronized.")
                    return
                time.sleep(0.05)
        except Exception as exc:
            print(f"Rizon4 Home failed. The arm will remain stopped: {exc}")
            if self.robot_interface is not None:
                try:
                    self.robot_interface.stop()
                except Exception as stop_exc:
                    print(f"Stop after the Home failure also failed: {stop_exc}")
        finally:
            home_timeout_timer = self._home_timeout_timer
            if home_timeout_timer is not None:
                home_timeout_timer.cancel()
            with self._home_state_lock:
                if home_succeeded or self._home_cancel_event.is_set():
                    self._home_in_progress = False

    def _home_has_timed_out(self) -> bool:
        """Return whether the Home watchdog has fired."""
        with self._home_state_lock:
            return self._home_timed_out

    def _stop_home_after_timeout(self) -> None:
        """Stop the arm when Home does not finish, and keep Pico commands locked."""
        with self._home_state_lock:
            if (
                not self._home_in_progress
                or self._home_cancel_event.is_set()
                or self._home_completion_started
            ):
                return
            self._home_timed_out = True
            print(f"Rizon4 Home did not finish within {self.home_timeout_s:.0f} seconds. Stopping the arm.")
            if self.robot_interface is not None:
                try:
                    self.robot_interface.stop()
                except Exception as stop_exc:
                    print(f"Stop after the Home timeout failed: {stop_exc}")

    def _synchronize_after_home(self) -> None:
        """Reset Placo and the controller reference to the pose reached by Home."""
        self._update_robot_state()
        self.placo_robot.update_kinematics()
        self.sync_end_effector_poses_to_placo_tasks()
        self._set_joint_reference_to_current_position()
        self.active[self.arm_name] = False
        self.ref_ee_xyz[self.arm_name] = None
        self.ref_ee_quat[self.arm_name] = None
        self.ref_controller_xyz[self.arm_name] = None
        self.ref_controller_quat[self.arm_name] = None
        self.ref_tracker_xyz.pop(self.arm_name, None)
        self.ref_robot_xyz.pop(self.arm_name, None)

    def _update_ik(self) -> None:
        """Skip Pico IK while Home owns the arm."""
        if self._is_home_in_progress():
            return
        super()._update_ik()

    def _get_robot_state_for_logging(self) -> dict[str, Any]:
        """Return the current joint state. Logging is disabled for this example."""
        if self.robot_interface is None:
            return {}
        state = {
            "qpos": self.robot_interface.get_joint_positions(),
            "qvel": self.robot_interface.get_joint_velocities(),
            "qpos_des": None if self.last_joint_target is None else self.last_joint_target.copy(),
        }
        if self.gripper_enabled:
            state["gripper"] = self.robot_interface.get_gripper_state()
        return state

    def _get_camera_frame_for_logging(self) -> dict:
        """This example does not record images."""
        return {}

    def run(self) -> None:
        """Start the optional gripper thread, then the shared teleoperation loops."""
        self._start_gripper_worker()
        try:
            super().run()
        finally:
            self._stop_gripper_worker()

    def _shutdown_robot(self) -> None:
        """Stop the gripper and RDK motion without homing."""
        self._stop_gripper_worker()
        with self._home_state_lock:
            self._home_cancel_event.set()
            if self.robot_interface is not None:
                try:
                    self.robot_interface.stop_gripper()
                finally:
                    self.robot_interface.stop()
