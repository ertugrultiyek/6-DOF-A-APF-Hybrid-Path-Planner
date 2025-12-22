import heapq
from typing import Dict, List, Optional, Tuple

import rclpy

from .moveit_utils import MoveItHelpers, l2


def quantize(q: List[float], step: float) -> Tuple[int, ...]:
    return tuple(int(round(x / step)) for x in q)


def dequantize(k: Tuple[int, ...], step: float) -> List[float]:
    return [float(i) * step for i in k]


class HybridPlanner(MoveItHelpers):
    def __init__(self):
        super().__init__("hybrid_astar_apf")

        self.declare_parameter("goal", [0.6, -0.6, 0.4, 0.2, -0.3, 0.1])
        self.declare_parameter("astar_step", 0.2)
        self.declare_parameter("bounds", 2.8)
        self.declare_parameter("max_nodes", 20000)

        # APF refine params
        self.declare_parameter("refine_iters", 3)
        self.declare_parameter("alpha", 0.12)
        self.declare_parameter("k_att", 1.0)
        self.declare_parameter("k_rep", 0.7)
        self.declare_parameter("eps", 0.05)

        self.goal = [float(x) for x in self.get_parameter("goal").value]
        self.step = float(self.get_parameter("astar_step").value)
        self.bounds = float(self.get_parameter("bounds").value)
        self.max_nodes = int(self.get_parameter("max_nodes").value)

        self.refine_iters = int(self.get_parameter("refine_iters").value)
        self.alpha = float(self.get_parameter("alpha").value)
        self.k_att = float(self.get_parameter("k_att").value)
        self.k_rep = float(self.get_parameter("k_rep").value)
        self.eps = float(self.get_parameter("eps").value)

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

    def repulsive_grad(self, q: List[float]) -> List[float]:
        g = [0.0] * len(q)
        for i in range(len(q)):
            qp = q.copy()
            qm = q.copy()
            qp[i] += self.eps
            qm[i] -= self.eps
            vp = 1.0 if self.is_valid(qp) else 0.0
            vm = 1.0 if self.is_valid(qm) else 0.0
            g[i] = (vm - vp) / (2.0 * self.eps)
        return g

    def astar(self, q_start: List[float], q_goal: List[float]) -> Optional[List[List[float]]]:
        k0 = quantize(q_start, self.step)
        kg = quantize(q_goal, self.step)

        if not self.is_valid(dequantize(k0, self.step)):
            return None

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
                # reconstruct
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return [dequantize(k, self.step) for k in path]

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
                    heapq.heappush(open_heap, (tentative + h(nb), nb))

        return None

    def refine_apf(self, path: List[List[float]]) -> List[List[float]]:
        if len(path) < 3:
            return path

        refined = [path[0]]
        for i in range(1, len(path) - 1):
            q = path[i].copy()

            for _ in range(self.refine_iters):
                # attractive: toward goal
                g_att = [self.goal[j] - q[j] for j in range(len(q))]
                g_rep = self.repulsive_grad(q)
                g = [self.k_att * g_att[j] + self.k_rep * g_rep[j] for j in range(len(q))]
                cand = [q[j] + self.alpha * g[j] for j in range(len(q))]

                # accept only if valid
                if self.is_valid(cand):
                    q = cand

            refined.append(q)

        refined.append(path[-1])
        return refined

    def run(self):
        q0 = self.get_current_q(timeout_sec=3.0)
        if q0 is None:
            self.get_logger().error("No /joint_states received.")
            return

        coarse = self.astar(q0, self.goal)
        if coarse is None:
            self.get_logger().warn("Hybrid: A* failed, nothing to refine.")
            return

        refined = self.refine_apf(coarse)
        self.publish_path(coarse, label="Hybrid_A*_coarse")
        self.publish_path(refined, label="Hybrid_A*_APF_refined")
        self.get_logger().info(f"Hybrid: coarse={len(coarse)} refined={len(refined)} waypoints")


def main():
    rclpy.init()
    node = HybridPlanner()
    node.run()
    try:
        rclpy.spin(node)   # keep holding the final state
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
