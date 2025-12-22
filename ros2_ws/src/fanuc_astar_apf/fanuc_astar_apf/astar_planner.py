import heapq
from typing import Dict, List, Optional, Tuple

import rclpy

from .moveit_utils import MoveItHelpers, JOINT_NAMES, l2, clamp


def quantize(q: List[float], step: float) -> Tuple[int, ...]:
    return tuple(int(round(x / step)) for x in q)


def dequantize(k: Tuple[int, ...], step: float) -> List[float]:
    return [float(i) * step for i in k]


class AStarPlanner(MoveItHelpers):
    def __init__(self):
        super().__init__("astar_planner")

        # Parameters
        self.declare_parameter("step", 0.2)
        self.declare_parameter("bounds", 2.8)  # symmetric [-bounds, +bounds]
        self.declare_parameter("max_nodes", 20000)
        self.declare_parameter("goal", [0.6, -0.6, 0.4, 0.2, -0.3, 0.1])

        self.step = float(self.get_parameter("step").value)
        self.bounds = float(self.get_parameter("bounds").value)
        self.max_nodes = int(self.get_parameter("max_nodes").value)
        self.goal = [float(x) for x in self.get_parameter("goal").value]

    def neighbors(self, k: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        out = []
        for j in range(len(k)):
            for sgn in (-1, +1):
                kk = list(k)
                kk[j] += sgn
                out.append(tuple(kk))
        return out

    def in_bounds(self, q: List[float]) -> bool:
        b = self.bounds
        return all((-b <= x <= b) for x in q)

    def reconstruct(self, came_from: Dict[Tuple[int, ...], Tuple[int, ...]], cur: Tuple[int, ...]) -> List[List[float]]:
        path = [cur]
        while cur in came_from:
            cur = came_from[cur]
            path.append(cur)
        path.reverse()
        return [dequantize(k, self.step) for k in path]

    def run(self):
        q0 = self.get_current_q(timeout_sec=3.0)
        if q0 is None:
            self.get_logger().error("No /joint_states received.")
            return

        # Quantize start/goal
        k0 = quantize(q0, self.step)
        kg = quantize(self.goal, self.step)

        # Early validity checks
        q0q = dequantize(k0, self.step)
        qgq = dequantize(kg, self.step)
        if not self.is_valid(q0q):
            self.get_logger().error("Start state is invalid (collision/limits).")
            return
        if not self.is_valid(qgq):
            self.get_logger().warn("Goal state is invalid. A* may fail unless it finds nearby valid states.")

        # A*
        open_heap = []
        heapq.heappush(open_heap, (0.0, k0))
        came_from: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        gscore: Dict[Tuple[int, ...], float] = {k0: 0.0}
        closed = set()

        def h(k: Tuple[int, ...]) -> float:
            return l2(dequantize(k, self.step), dequantize(kg, self.step))

        expansions = 0

        while open_heap and expansions < self.max_nodes:
            _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)

            if cur == kg:
                path = self.reconstruct(came_from, cur)
                self.publish_path(path, label="A*_path")
                self.get_logger().info(f"A*: found path with {len(path)} waypoints, expanded={expansions}")
                return

            expansions += 1
            for nb in self.neighbors(cur):
                qnb = dequantize(nb, self.step)
                if not self.in_bounds(qnb):
                    continue
                if not self.is_valid(qnb):
                    continue

                tentative = gscore[cur] + self.step
                if tentative < gscore.get(nb, float("inf")):
                    came_from[nb] = cur
                    gscore[nb] = tentative
                    f = tentative + h(nb)
                    heapq.heappush(open_heap, (f, nb))

        self.get_logger().warn(f"A*: failed. expanded={expansions}, open={len(open_heap)}")


def main():
    rclpy.init()
    node = AStarPlanner()
    node.run()
    try:
        rclpy.spin(node)   # keep holding the final state
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
