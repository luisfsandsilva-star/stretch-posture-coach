# ROS 2 Humble development image for stretch-posture-coach (Ubuntu 22.04, CPU only).
#
# It matches the robot (Stretch 3 NUC: Ubuntu 22.04 + ROS 2 Humble) so the ROS 2 migration can be developed and
# tested in simulation on any Linux machine. No GPU: MuJoCo renders with OSMesa.
#
#   docker build -f docker/Dockerfile -t posture-coach-ros:humble .
#   docker run --rm -it -v "$PWD":/ws posture-coach-ros:humble bash
#
# Python: Humble's rclpy and message packages are built for the system Python 3.10 and numpy 1.x, so the app's
# dependencies go into a venv on that Python that can also see /opt/ros (see docker/ros-constraints.txt and
# ros2_ws/README.md).
FROM ros:humble-ros-base-jammy

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    ROS_LOCALHOST_ONLY=1 \
    VIRTUAL_ENV=/opt/venv \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy

# ROS 2 navigation stack (the pieces the migration plan uses) + runtime libraries of the app
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-navigation2 \
        ros-humble-nav2-bringup \
        ros-humble-slam-toolbox \
        ros-humble-twist-mux \
        ros-humble-laser-filters \
        ros-humble-robot-state-publisher \
        ros-humble-joint-state-publisher \
        ros-humble-xacro \
        ros-humble-rmw-cyclonedds-cpp \
        python3-venv python3-pip \
        libosmesa6 libgl1 libegl1 libglib2.0-0 libgomp1 \
        espeak-ng libportaudio2 \
        git curl \
    && apt-get clean

RUN python3 -m pip install --no-cache-dir "uv>=0.11,<0.12"

# venv on the system Python 3.10 that sees the ROS packages (rclpy, sensor_msgs, tf2_ros, ...)
RUN uv venv --python /usr/bin/python3.10 --system-site-packages /opt/venv

# Dependencies only (the project itself is installed editable from the mounted source, see devcontainer.json).
# numpy is pinned below 2: the ROS message packages are compiled against numpy 1.x.
COPY pyproject.toml README.md /tmp/pc/
COPY docker/ros-constraints.txt /tmp/pc/
# CPU-only torch (for YOLOv8-Pose): the robot's NUC has no CUDA GPU, and the CUDA wheels are several GB
RUN uv pip install --python /opt/venv/bin/python --index-url https://download.pytorch.org/whl/cpu \
        --constraint /tmp/pc/ros-constraints.txt torch torchvision
RUN cd /tmp/pc && uv pip install --python /opt/venv/bin/python \
        -r pyproject.toml --extra postural --extra sim \
        --constraint ros-constraints.txt \
        pytest

ENV PATH=/opt/venv/bin:$PATH
RUN echo 'source /opt/ros/humble/setup.bash' >> /root/.bashrc \
    && echo '[ -f /ws/ros2_ws/install/setup.bash ] && source /ws/ros2_ws/install/setup.bash' >> /root/.bashrc

WORKDIR /ws
