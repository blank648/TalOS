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

# 5. ONNX Runtime C++ (CPU), separat de straturile Gazebo si ROS 2
RUN set -eux; \
    version=1.23.2; \
    case "$(dpkg --print-architecture)" in \
      arm64) arch=aarch64; sha=7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c ;; \
      amd64) arch=x64; sha=1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b ;; \
      *) echo "Unsupported architecture for ONNX Runtime" >&2; exit 1 ;; \
    esac; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl; \
    dist="onnxruntime-linux-${arch}-${version}"; \
    archive="/tmp/${dist}.tgz"; \
    curl --fail --silent --show-error --location --retry 3 \
      "https://github.com/microsoft/onnxruntime/releases/download/v${version}/${dist}.tgz" -o "$archive"; \
    printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -; \
    tar -xzf "$archive" -C /usr/local --strip-components=1 "$dist/include" "$dist/lib"; \
    ldconfig; \
    rm -rf "$archive" /var/lib/apt/lists/*
