from importlib_metadata import entry_points
from setuptools import find_packages, setup

package_name = 'fanuc_astar_apf'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        "console_scripts": [
            "scene_setup = fanuc_astar_apf.scene_setup:main",
            "validity_oracle = fanuc_astar_apf.validity_oracle:main",
            "baseline_runner = fanuc_astar_apf.baseline_runner:main",
            "astar_planner = fanuc_astar_apf.astar_planner:main",
            "apf_planner = fanuc_astar_apf.apf_planner:main",
            "hybrid_planner = fanuc_astar_apf.hybrid_planner:main",
        ],
    },
)
