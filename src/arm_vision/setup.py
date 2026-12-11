from glob import glob

from setuptools import find_packages, setup

package_name = 'arm_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Jaw calibration plus optional gripper_seg.pt and FastSAM-s.pt model weights.
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='TODO',
    maintainer_email='you@example.com',
    description='Wrist camera grasping: gripper jaw segmentation (OpenCV), open-vocabulary '
                'object detection (YOLO-World) and visual servoing.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'grasp_node = arm_vision.grasp_node:main',
            'gripper_jaws = arm_vision.jaw_node:main',
            'vla_grip = arm_vision.vla_grip:main',
            'learn_gripper_jaws = arm_vision.jaw_edges:main',
        ],
    },
)
