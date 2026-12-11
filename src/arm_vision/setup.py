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
        # gripper_jaws.yaml, gripper_jaws_templates.npz and the optional gripper_seg.pt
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
            'learn_gripper_jaws = arm_vision.jaw_edges:main',
        ],
    },
)
