import math
import random
from dataclasses import dataclass
from typing import List, Optional

import rclpy
from rclpy.node import Node

from moveit_msgs.srv import GetMotionPlan
from moveit_msgs.msg import (
    MotionPlanRequest,
    Constraints,
    JointConstraint,
    RobotState,
)
from sensor_msgs.msg import JointState


@dataclass
class RunResult:
    success: bool
    traj_length: float
    plan_time: float  # seconds (best-effort)


def joint_path_length(positions: List[List[float]]) -> float:
    if len(positions) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(positions[:-1], positions[1:]):
        s = 0.0
        for ai, bi in zip(a, b):
            d = bi - ai
            s += d * d
        total += math.sqrt(s)
    return total


class BaselineRunner(Node):
    """
    Baseline planner evaluation using MoveIt service /plan_kinematic_path.
    """

    def __init__(self):
        super().__init__("baseline_runner")

        self.cli = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.get_logger().info("Waiting for /plan_kinematic_path ...")
        self.cli.wait_for_service()
        self.get_logger().info("Connected to /plan_kinematic_path")

        # Fanuc demo we launched: planning frame is base_link, joints are joint_1..joint_6
        self.joint_names = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]

        # We still need correct group name. We'll set a default and detect failure.
        # After we confirm the SRDF group name, we lock it.
        self.group_name = "manipulator"

        self._latest_joint_state: Optional[JointState] = None
        self._js_sub = self.create_subscription(JointState, "/joint_states", self._on_js, 10)

    def _on_js(self, msg: JointState):
        self._latest_joint_state = msg

    def get_start_positions(self, timeout_sec: float = 2.0) -> Optional[List[float]]:
        """
        Waits for a JointState message and extracts positions in the required joint order.
        """
        t0 = self.get_clock().now()
        while rclpy.ok():
            if self._latest_joint_state is not None:
                js = self._latest_joint_state
                name_to_pos = {n: p for n, p in zip(js.name, js.position)}
                if all(j in name_to_pos for j in self.joint_names):
                    return [float(name_to_pos[j]) for j in self.joint_names]

            if (self.get_clock().now() - t0).nanoseconds * 1e-9 > timeout_sec:
                return None

            rclpy.spin_once(self, timeout_sec=0.1)

        return None

    def plan_to_joint_goal(
        self,
        start_positions: List[float],
        goal_positions: List[float],
        allowed_time: float = 2.0
    ) -> RunResult:

        req = GetMotionPlan.Request()

        mpr = MotionPlanRequest()
        mpr.group_name = self.group_name
        mpr.allowed_planning_time = float(allowed_time)
        mpr.num_planning_attempts = 1

        # start state
        rs = RobotState()
        rs.joint_state = JointState()
        rs.joint_state.name = list(self.joint_names)
        rs.joint_state.position = list(start_positions)
        mpr.start_state = rs

        # goal constraints
        gc = Constraints()
        for name, q in zip(self.joint_names, goal_positions):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = float(q)
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            gc.joint_constraints.append(jc)

        mpr.goal_constraints = [gc]
        req.motion_plan_request = mpr

        t0 = self.get_clock().now()
        future = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        t1 = self.get_clock().now()
        wall_time = (t1 - t0).nanoseconds * 1e-9

        if not future.done() or future.result() is None:
            self.get_logger().error("Motion plan call failed or timed out.")
            return RunResult(False, 0.0, wall_time)

        res = future.result()
        mp_res = res.motion_plan_response

        success = (mp_res.error_code.val == 1)
        if not success:
            return RunResult(False, 0.0, wall_time)

        points = mp_res.trajectory.joint_trajectory.points
        if not points:
            return RunResult(False, 0.0, wall_time)

        positions = [list(p.positions) for p in points]
        length = joint_path_length(positions)

        plan_time = float(mp_res.planning_time) if mp_res.planning_time > 0.0 else wall_time
        return RunResult(True, length, plan_time)

    def run_trials(self, n: int = 10, seed: int = 42):
        random.seed(seed)

        q_start = self.get_start_positions(timeout_sec=3.0)
        if q_start is None:
            self.get_logger().error("Could not get /joint_states in time.")
            return

        self.get_logger().info(f"Start positions: {['%.3f'%q for q in q_start]}")
        self.get_logger().info(f"Group name assumed: {self.group_name}")

        results: List[RunResult] = []
        for i in range(n):
            # Random goal bounds (conservative):
            # if too many fails, we widen later, but start safe.
            q_goal = [random.uniform(-0.6, 0.6) for _ in self.joint_names]

            rr = self.plan_to_joint_goal(q_start, q_goal, allowed_time=2.0)
            results.append(rr)

            self.get_logger().info(
                f"[{i+1:02d}/{n}] success={rr.success} "
                f"length={rr.traj_length:.3f} "
                f"plan_time={rr.plan_time:.3f}s"
            )

        succ = sum(1 for r in results if r.success)
        avg_len = sum(r.traj_length for r in results if r.success) / max(1, succ)
        avg_time = sum(r.plan_time for r in results if r.success) / max(1, succ)

        self.get_logger().info("========== Baseline Summary ==========")
        self.get_logger().info(f"Trials: {n}")
        self.get_logger().info(f"Success: {succ}/{n} = {succ/n:.2%}")
        self.get_logger().info(f"Avg length (success only): {avg_len:.3f}")
        self.get_logger().info(f"Avg plan time (success only): {avg_time:.3f}s")


def main():
    rclpy.init()
    node = BaselineRunner()
    node.run_trials(n=10, seed=42)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
