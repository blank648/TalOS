FROM ros:humble-ros-base

# 1. Unelte de build C++20 si colcon
#    - build-essential & cmake: necesare pentru nodurile C++20 ale licentei
#    - python3-colcon-common-extensions: sistemul standard de build ROS 2
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    python3-colcon-common-extensions \
    # 2. Foxglove Bridge: expune topicurile ROS 2 pe WebSocket (port 8765)
    ros-humble-foxglove-bridge \
    # 3. Gazebo & Bridge: Gazebo Fortress + ros_gz pentru simulare headless
    ros-humble-ros-gz \
    && rm -rf /var/lib/apt/lists/*

# 4. Dependente ROS 2 pentru S1-19 (bloc separat: pastreaza cache-ul Gazebo)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-ackermann-msgs \
    ros-humble-ament-cmake-pytest \
    python3-pytest \
    && rm -rf /var/lib/apt/lists/*

# Setare director de lucru
WORKDIR /workspace

# Auto-source al mediului ROS 2 la intrarea in shell
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
