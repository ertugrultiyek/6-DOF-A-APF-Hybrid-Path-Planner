import rclpy
from rclpy.node import Node

from moveit_msgs.srv import GetStateValidity
from moveit_msgs.msg import RobotState
from sensor_msgs.msg import JointState


class ValidityOracle(Node):
    """
    Calls /check_state_validity and returns collision-free result for a given joint state.
    """

    def __init__(self):
        super().__init__("validity_oracle")
        self.cli = self.create_client(GetStateValidity, "/check_state_validity")
        self.get_logger().info("Waiting for /check_state_validity ...")
        self.cli.wait_for_service()
        self.get_logger().info("Connected to /check_state_validity")

    def is_valid(self, joint_names, joint_positions, group_name: str = "") -> bool:
        req = GetStateValidity.Request()
        req.group_name = group_name

        rs = RobotState()
        rs.joint_state = JointState()
        rs.joint_state.name = list(joint_names)
        rs.joint_state.position = list(joint_positions)
        req.robot_state = rs

        future = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

        if not future.done() or future.result() is None:
            self.get_logger().error("State validity call failed or timed out.")
            return False

        res = future.result()
        return bool(res.valid)


def main():
    rclpy.init()
    node = ValidityOracle()

    # Tiny self-test: calls with empty joints will likely be invalid, but service should respond.
    ok = node.is_valid([], [], group_name="")
    node.get_logger().info(f"Sanity call returned valid={ok} (response is what matters).")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
