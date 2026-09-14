import os

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

_DDS = {'FASTDDS_BUILTIN_TRANSPORTS': 'UDPv4'}


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        ExecuteProcess(
            cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
            additional_env=_DDS,
            output='screen',
        ),
        Node(
            package='dummy_policy',
            executable='hover',
            name='dummy_hover',
            additional_env=_DDS,
            output='screen',
        ),
    ])
