from glob import glob

from setuptools import find_packages, setup

package_name = 'starscream_description'
share = 'share/' + package_name

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (share, ['package.xml']),
        (share + '/models/starscream', glob('models/starscream/model.*')),
        (share + '/models/starscream/meshes', glob('models/starscream/meshes/*.stl')),
        (share + '/urdf', glob('urdf/*.urdf')),
        (share + '/mjcf', glob('mjcf/*.xml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gouthamk16',
    maintainer_email='gouthamrakesh@icloud.com',
    description='The Starscream drone for Gazebo, PX4, URDF tools and MuJoCo.',
    license='MIT',
)
