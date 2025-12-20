FROM tiryoh/ros2-desktop-vnc:humble

SHELL ["/bin/bash", "-lc"]

# Basic tools + MoveIt2 + control + dev tools (NO Gazebo for now)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget nano \
    python3-colcon-common-extensions python3-rosdep \
    ros-humble-moveit \
    ros-humble-moveit-visual-tools \
    ros-humble-joint-state-publisher-gui \
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    ros-humble-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*
    
# rosdep init/update (safe)
RUN rosdep init || true && rosdep update || true

# Create workspace path (ownership will be handled by entrypoint when ubuntu user exists)
RUN mkdir -p /home/ubuntu/ros2_ws/src
