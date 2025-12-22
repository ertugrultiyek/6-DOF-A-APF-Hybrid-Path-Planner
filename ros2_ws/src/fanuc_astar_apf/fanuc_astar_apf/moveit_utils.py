import math
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node

from moveit_msgs.srv import GetStateValidity
from moveit_msgs.msg import RobotState, DisplayTrajectory, RobotTrajectory
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
GROUP_NAME = "manipulator"
DISPLAY_TOPIC = "/display_planned_path"


def l2(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class MoveItHelpers(Node):
    """
    Helper Node:
    - reads current joint state from /joint_states
    - calls /check_state_validity
    - publishes DisplayTrajectory to RViz
    """

    def __init__(self, node_name: str):
        self.hold_js_pub = None
        self._hold_timer = None
        self._hold_msg = None

        super().__init__(node_name)
        self._latest_js: Optional[JointState] = None
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)

        self.valid_cli = self.create_client(GetStateValidity, "/check_state_validity")
        self.get_logger().info("Waiting for /check_state_validity ...")
        self.valid_cli.wait_for_service()
        self.get_logger().info("Connected to /check_state_validity")

        self.display_pub = self.create_publisher(DisplayTrajectory, DISPLAY_TOPIC, 10)

    def _on_js(self, msg: JointState):
        self._latest_js = msg

    def get_current_q(self, timeout_sec: float = 2.0) -> Optional[List[float]]:
        t0 = self.get_clock().now()
        while rclpy.ok():
            if self._latest_js is not None:
                name_to_pos = {n: p for n, p in zip(self._latest_js.name, self._latest_js.position)}
                if all(j in name_to_pos for j in JOINT_NAMES):
                    return [float(name_to_pos[j]) for j in JOINT_NAMES]

            if (self.get_clock().now() - t0).nanoseconds * 1e-9 > timeout_sec:
                return None

            rclpy.spin_once(self, timeout_sec=0.1)
        return None

    def is_valid(self, q: List[float]) -> bool:
        req = GetStateValidity.Request()
        req.group_name = GROUP_NAME
        rs = RobotState()
        rs.joint_state = JointState()
        rs.joint_state.name = list(JOINT_NAMES)
        rs.joint_state.position = [float(x) for x in q]
        req.robot_state = rs

        fut = self.valid_cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        if not fut.done() or fut.result() is None:
            return False
        return bool(fut.result().valid)
    
    def hold_final_state(self, q_final, rate_hz: float = 10.0):
        # Lazily create publisher only when needed
        if self.hold_js_pub is None:
            self.hold_js_pub = self.create_publisher(JointState, "/joint_states", 10)

        msg = JointState()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(x) for x in q_final]
        msg.header.frame_id = "base_link"
        self._hold_msg = msg

        if self._hold_timer is not None:
            self._hold_timer.cancel()

        period = 1.0 / max(1.0, rate_hz)
        self._hold_timer = self.create_timer(period, self._publish_hold_js)
        self.get_logger().info("Holding final joint state on /joint_states (Ctrl+C to release).")

    def _publish_hold_js(self):
        if self._hold_msg is None or self.hold_js_pub is None:
            return
        self._hold_msg.header.stamp = self.get_clock().now().to_msg()
        self.hold_js_pub.publish(self._hold_msg)

    def publish_path(self, q_path: List[List[float]], label: str = "custom_path"):
        """
        Publishes path to RViz MotionPlanning display.
        """
        jt = JointTrajectory()
        jt.joint_names = list(JOINT_NAMES)

        # Simple timing: fixed dt between points for visualization
        dt = 0.2
        for i, q in enumerate(q_path):
            p = JointTrajectoryPoint()
            p.positions = [float(x) for x in q]
            p.time_from_start.sec = int(i * dt)
            p.time_from_start.nanosec = int((i * dt - int(i * dt)) * 1e9)
            jt.points.append(p)

        traj = RobotTrajectory()
        traj.joint_trajectory = jt

        msg = DisplayTrajectory()
        msg.trajectory.append(traj)
        # start_state left empty; RViz still displays trajectory fine

        self.display_pub.publish(msg)
        self.get_logger().info(f"Published {label}: {len(q_path)} waypoints to {DISPLAY_TOPIC}")
        self.hold_final_state(q_path[-1], rate_hz=10.0)

