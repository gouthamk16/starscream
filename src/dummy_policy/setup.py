from setuptools import find_packages, setup

package_name = 'dummy_policy'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/hover.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gouthamk16',
    maintainer_email='gouthamrakesh@icloud.com',
    description='Dummy ROS 2 policy: tell PX4 to offboard-arm and hover.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'hover = dummy_policy.hover_node:main',
        ],
    },
)
