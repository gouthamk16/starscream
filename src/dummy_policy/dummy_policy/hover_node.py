import os

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleStatus,
)

from dummy_policy.hover_policy import HoverPolicy, VehicleState
from dummy_policy.px4_topics import versioned_fmu_topic

# PX4 only honors force-arm 21196 when from_external is false (see Commander::handle_command).
_FORCE_ARM = 21196.0

_PX4_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class HoverNode(Node):
    def __init__(self) -> None:
        super().__init__('dummy_hover')
        self._offboard = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', _PX4_QOS)
        self._setpoint = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', _PX4_QOS)
        self._command = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', _PX4_QOS)
        status_topic = versioned_fmu_topic(
            '/fmu/out/vehicle_status', VehicleStatus.MESSAGE_VERSION)
        ack_topic = versioned_fmu_topic(
            '/fmu/out/vehicle_command_ack', VehicleCommandAck.MESSAGE_VERSION)
        self.create_subscription(VehicleStatus, status_topic, self._on_status, _PX4_QOS)
        self.create_subscription(VehicleCommandAck, ack_topic, self._on_ack, _PX4_QOS)
        self._policy = HoverPolicy(hover_z_ned=-2.0)
        self._vehicle = VehicleState()
        self._logged_heard = False
        self._logged_hovering = False
        self._switch_logs = 0
        self._wait_logs = 0
        self.create_timer(0.1, self._on_timer)
        self.get_logger().info(f'waiting for PX4 on {status_topic}')

    def _on_status(self, msg: VehicleStatus) -> None:
        self._vehicle = VehicleState(
            heard=True,
            armed=msg.arming_state == VehicleStatus.ARMING_STATE_ARMED,
            offboard=msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD,
        )
        if not self._logged_heard:
            self._logged_heard = True
            self.get_logger().info('PX4 telemetry received')

    def _on_ack(self, msg: VehicleCommandAck) -> None:
        if msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
            return
        self.get_logger().warn(
            f'command {msg.command} result={msg.result} param={msg.result_param1}')

    def _on_timer(self) -> None:
        if not self._vehicle.heard:
            self._wait_logs += 1
            if self._wait_logs % 50 == 0:
                self.get_logger().warn('still waiting for PX4 telemetry')
        result = self._policy.tick(self._vehicle)
        stamp = int(self.get_clock().now().nanoseconds / 1000)
        self._offboard.publish(_offboard_mode(stamp))
        self._setpoint.publish(_position_setpoint(stamp, result.position))
        if result.engage_offboard:
            self._command.publish(_vehicle_command(
                stamp, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0))
        if result.arm:
            self._command.publish(_vehicle_command(
                stamp,
                VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                1.0,
                _FORCE_ARM,
            ))
        if result.arm and self._switch_logs % 10 == 0:
            self.get_logger().info('offboard mode + arm')
        if result.arm:
            self._switch_logs += 1
        if self._vehicle.armed and self._vehicle.offboard and not self._logged_hovering:
            self._logged_hovering = True
            self.get_logger().info('armed in offboard, hovering')


def _offboard_mode(stamp: int) -> OffboardControlMode:
    msg = OffboardControlMode()
    msg.timestamp = stamp
    msg.position = True
    return msg


def _position_setpoint(stamp: int, position: tuple[float, float, float]) -> TrajectorySetpoint:
    nan = float('nan')
    msg = TrajectorySetpoint()
    msg.timestamp = stamp
    msg.position = list(position)
    msg.velocity = [nan, nan, nan]
    msg.acceleration = [nan, nan, nan]
    msg.jerk = [nan, nan, nan]
    msg.yaw = 0.0
    msg.yawspeed = nan
    return msg


def _vehicle_command(stamp: int, command: int, param1: float, param2: float) -> VehicleCommand:
    msg = VehicleCommand()
    msg.timestamp = stamp
    msg.command = command
    msg.param1 = param1
    msg.param2 = param2
    msg.target_system = 1
    # 0 = broadcast; component 1 can miss commands depending on PX4's MAV_COMP_ID
    msg.target_component = 0
    msg.source_system = 1
    msg.source_component = 1
    # from_external=True makes PX4 ignore force-arm 21196 and still run GCS checks.
    msg.from_external = False
    return msg


def _prepare_dds() -> None:
    # WSL: Fast DDS shared memory does not match the standalone MicroXRCEAgent.
    # ROS_LOCALHOST_ONLY also isolates rcl nodes from that agent.
    os.environ.pop('ROS_LOCALHOST_ONLY', None)
    os.environ.setdefault('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4')


def main() -> None:
    _prepare_dds()
    rclpy.init()
    node = HoverNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
