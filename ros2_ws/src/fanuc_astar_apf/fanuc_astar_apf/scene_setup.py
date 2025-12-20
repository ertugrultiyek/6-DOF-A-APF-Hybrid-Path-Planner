import rclpy
from rclpy.node import Node

from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose
from moveit_msgs.msg import PlanningScene
from std_msgs.msg import Header


class SceneSetup(Node):
    """
    Publishes a fixed PlanningScene with a couple of box obstacles.
    This makes your experiments repeatable.
    """

    def __init__(self):
        super().__init__('scene_setup')
        self.pub = self.create_publisher(PlanningScene, '/planning_scene', 10)
        self.timer = self.create_timer(1.0, self.publish_scene)
        self.sent = False

    def make_box(self, object_id: str, frame_id: str, size_xyz, pose_xyzrpy):
        obj = CollisionObject()
        obj.id = object_id
        obj.header = Header()
        obj.header.frame_id = frame_id

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = list(size_xyz)  # [x, y, z]

        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = pose_xyzrpy[0], pose_xyzrpy[1], pose_xyzrpy[2]

        # Keep orientation identity for simplicity (you can add quaternions later)
        pose.orientation.w = 1.0

        obj.primitives.append(primitive)
        obj.primitive_poses.append(pose)
        obj.operation = CollisionObject.ADD
        return obj

    def publish_scene(self):
        # publish once; you can remove this gating if you want continuous publishing
        if self.sent:
            return

        scene = PlanningScene()
        scene.is_diff = True

        frame_id = "world"

        # A "wall" box in front of the robot
        wall = self.make_box(
            object_id="wall",
            frame_id=frame_id,
            size_xyz=(0.05, 1.2, 0.8),
            pose_xyzrpy=(0.6, 0.0, 0.4, 0, 0, 0)
        )

        # A "pillar" slightly to the side
        pillar = self.make_box(
            object_id="pillar",
            frame_id=frame_id,
            size_xyz=(0.2, 0.2, 0.8),
            pose_xyzrpy=(0.35, 0.35, 0.4, 0, 0, 0)
        )

        # A "fusle" slightly to the side
        fusle = self.make_box(
            object_id="fusle",
            frame_id=frame_id,
            size_xyz=(0.3, 0.3, 0.8),
            pose_xyzrpy=(-0.35, -0.35, 0.4, 20, 20, 0)
        )

        scene.world.collision_objects.append(wall)
        scene.world.collision_objects.append(pillar)
        scene.world.collision_objects.append(fusle)

        self.pub.publish(scene)
        self.get_logger().info("Published PlanningScene obstacles: wall, pillar, fusle")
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
