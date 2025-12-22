import random
from typing import List

import rclpy

from .moveit_utils import MoveItHelpers, l2


class APFPlanner(MoveItHelpers):
    def __init__(self):
        super().__init__("apf_planner")

        self.declare_parameter("goal", [0.6, -0.6, 0.4, 0.2, -0.3, 0.1])
        self.declare_parameter("max_iter", 400)
        self.declare_parameter("alpha", 0.08)     # step size
        self.declare_parameter("k_att", 1.0)      # attractive weight
        self.declare_parameter("k_rep", 0.6)      # repulsive weight
        self.declare_parameter("eps", 0.05)       # finite diff step
        self.declare_parameter("tol", 0.12)       # goal tolerance
        self.declare_parameter("stall_limit", 50) # iterations without improvement

        self.goal = [float(x) for x in self.get_parameter("goal").value]
        self.max_iter = int(self.get_parameter("max_iter").value)
        self.alpha = float(self.get_parameter("alpha").value)
        self.k_att = float(self.get_parameter("k_att").value)
        self.k_rep = float(self.get_parameter("k_rep").value)
        self.eps = float(self.get_parameter("eps").value)
        self.tol = float(self.get_parameter("tol").value)
        self.stall_limit = int(self.get_parameter("stall_limit").value)

    def repulsive_grad(self, q: List[float]) -> List[float]:
        """
        Approx repulsive gradient from validity checks around q.
        Not a true distance gradient, but good enough to demonstrate APF behavior.
        """
        g = [0.0] * len(q)
        for i in range(len(q)):
            qp = q.copy()
            qm = q.copy()
            qp[i] += self.eps
            qm[i] -= self.eps
            vp = 1.0 if self.is_valid(qp) else 0.0
            vm = 1.0 if self.is_valid(qm) else 0.0
            # If + direction is "more invalid", push negative, and vice versa
            g[i] = (vm - vp) / (2.0 * self.eps)
        return g

    def run(self):
        q = self.get_current_q(timeout_sec=3.0)
        if q is None:
            self.get_logger().error("No /joint_states received.")
            return
        if not self.is_valid(q):
            self.get_logger().error("Start state invalid; cannot run APF-only safely.")
            return

        path = [q.copy()]
        best = l2(q, self.goal)
        stall = 0

        for it in range(self.max_iter):
            d = l2(q, self.goal)
            if d < self.tol and self.is_valid(q):
                self.publish_path(path, label="APF_only_path")
                self.get_logger().info(f"APF: reached goal region in {it} iters, waypoints={len(path)}")
                return

            # Attractive gradient: toward goal
            g_att = [self.goal[i] - q[i] for i in range(len(q))]
            # Repulsive gradient: away from invalid neighborhood
            g_rep = self.repulsive_grad(q)

            # Combine
            g = [self.k_att * g_att[i] + self.k_rep * g_rep[i] for i in range(len(q))]

            # Step
            q_next = [q[i] + self.alpha * g[i] for i in range(len(q))]

            # If step lands in invalid, try a few random jitters (escape / local minima hack)
            if not self.is_valid(q_next):
                ok = False
                for _ in range(10):
                    jitter = [random.uniform(-0.08, 0.08) for _ in q]
                    cand = [q[i] + jitter[i] for i in range(len(q))]
                    if self.is_valid(cand):
                        q_next = cand
                        ok = True
                        break
                if not ok:
                    stall += 1
                    if stall > self.stall_limit:
                        self.get_logger().warn("APF: stalled (likely local minimum).")
                        self.publish_path(path, label="APF_only_partial")
                        return
                    continue

            q = q_next
            path.append(q.copy())

            # stall detection (distance to goal not improving)
            if d + 1e-6 < best:
                best = d
                stall = 0
            else:
                stall += 1

        self.get_logger().warn("APF: max_iter reached without convergence.")
        self.publish_path(path, label="APF_only_partial")


def main():
    rclpy.init()
    node = APFPlanner()
    node.run()
    try:
        rclpy.spin(node)   # keep holding the final state
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
