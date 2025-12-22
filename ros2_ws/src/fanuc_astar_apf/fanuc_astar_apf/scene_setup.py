import rclpy
from rclpy.node import Node

from moveit_msgs.msg import CollisionObject, PlanningScene
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose
from std_msgs.msg import Header


class SceneSetup(Node):
    """
    Publishes a fixed PlanningScene with obstacles intentionally placed
    in front of the robot so planning must avoid them.

    Frame: world (matches SRDF virtual_joint parent_frame="world")
    """

    def __init__(self):
        super().__init__("scene_setup")
        self.pub = self.create_publisher(PlanningScene, "/planning_scene", 10)
        self.timer = self.create_timer(1.0, self.publish_scene)
        self.sent = False

    def make_box(self, object_id: str, frame_id: str, size_xyz, xyz):
        obj = CollisionObject()
        obj.id = object_id
        obj.header = Header()
        obj.header.frame_id = frame_id

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])]

        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = 1.0  # no rotation

        obj.primitives.append(primitive)
        obj.primitive_poses.append(pose)
        obj.operation = CollisionObject.ADD
        return obj

    def publish_scene(self):
        if self.sent:
            return

        frame_id = "world"

        scene = PlanningScene()
        scene.is_diff = True

        # 1) A "table" under the workspace (forces arm to stay above it)
        # Centered in front of the robot
        table = self.make_box(
            object_id="table",
            frame_id=frame_id,
            size_xyz=(0.8, 1.0, 0.05),       # wide and thin
            xyz=(0.6, 0.0, 1.5)             # around mid-height (adjust if needed)
        )

        # 2) A "wall" slab right in front (blocks straight reach)
        wall = self.make_box(
            object_id="wall",
            frame_id=frame_id,
            size_xyz=(0.8, 1.0, 0.05),       # wide and thin
            xyz=(-0.6, 0.0, 1.6)             # around mid-height (adjust if needed)
        )

        # 3) Two side pillars to create a narrow-ish corridor
        pillar_left = self.make_box(
            object_id="pillar_left",
            frame_id=frame_id,
            size_xyz=(0.4, 0.3, 0.05),       # wide and thin
            xyz=(0.0, 0.35, 1.6)             # around mid-height (adjust if needed)
        )
        
        # pillar_right = self.make_box(
        #     object_id="pillar_right",
        #     frame_id=frame_id,
        #     size_xyz=(0.18, 0.18, 0.8),
        #     xyz=(0.42, -0.32, 0.55)
        # )

        # # 4) A small "block" near the center to force a bend/clearance
        # center_block = self.make_box(
        #     object_id="center_block",
        #     frame_id=frame_id,
        #     size_xyz=(0.22, 0.22, 0.22),
        #     xyz=(0.35, 0.0, 0.55)
        # )

        scene.world.collision_objects.extend([
            table, wall, pillar_left#, pillar_right, center_block
        ])

        self.pub.publish(scene)
        self.get_logger().info(
            "Published obstacle course: table, front_wall, pillar_left/right, center_block"
        )
        self.sent = True


def main():
    rclpy.init()
    node = SceneSetup()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
