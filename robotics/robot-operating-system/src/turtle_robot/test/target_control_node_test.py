import math
import pathlib
import sys
import time
import unittest

import pytest
import rclpy
from geometry_msgs.msg import Twist
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_testing.actions import ReadyToTest
from turtlesim_msgs.msg import Pose

TIMEOUT_S = 10.0


@pytest.mark.rostest
def generate_test_description() -> LaunchDescription:
    src_path = pathlib.Path(__file__).parent.parent

    target_control_node = Node(
        executable=sys.executable,
        arguments=[src_path.joinpath("turtle_robot/target_control_node.py").as_posix()],
        additional_env={"PYTHONUNBUFFERED": "1"},
    )

    return LaunchDescription([target_control_node, ReadyToTest()])


class TestTargetControlNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rclpy.init()

    @classmethod
    def tearDownClass(cls) -> None:
        rclpy.shutdown()

    def setUp(self) -> None:
        self.node = rclpy.create_node("target_control_test_node")

    def tearDown(self) -> None:
        self.node.destroy_node()

    def test_publishes_velocity_after_receiving_pose(self) -> None:
        velocities: list[Twist] = []
        self.node.create_subscription(
            Twist,
            "turtle1/cmd_vel",
            velocities.append,
            10,
        )
        pose_publisher = self.node.create_publisher(Pose, "turtle1/pose", 10)

        deadline = time.monotonic() + TIMEOUT_S
        while not velocities and time.monotonic() < deadline:
            # Every target is to the lower left, so the shortest turn crosses pi
            pose_publisher.publish(Pose(x=10.5, y=10.5, theta=3.0))
            rclpy.spin_once(self.node, timeout_sec=0.1)

        assert velocities, f"No velocity received within {TIMEOUT_S} seconds"
        assert velocities[0].linear.x > 0.0
        assert 0.0 < velocities[0].angular.z <= 2 * math.pi
