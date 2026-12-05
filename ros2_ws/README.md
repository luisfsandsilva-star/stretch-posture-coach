# ROS 2 workspace

The posture coach is moving from its own hardware access (`robot_helper.py`, `lidar.py`, `slam2d.py`) to
**ROS 2 Humble** on the Stretch 3 (Ubuntu 22.04), using Hello Robot's
[`stretch_ros2`](https://github.com/hello-robot/stretch_ros2/tree/humble) driver, `slam_toolbox` and Nav2.
The migration is done in phases; every phase leaves a working system, and the current (non-ROS) backend keeps
working until the real robot passes its checks.

| Phase | Branch | What it adds |
|---|---|---|
| P0 | `feat/devcontainer-ci` | this workspace, the ROS 2 dev image, CI, the environment check |
| P1 | `feat/fail-closed-safety` | motion safety fixes in the current code (no ROS) |
| P2 | `feat/ros-adapters-sim` | `posture_coach_ros`: robot/camera/lidar adapters, simulator driver node |
| P3 | `feat/slam-toolbox-maps` | saved maps per room, AMCL relocalization, TF-based camera registration |
| P4 | `feat/velocity-safety-chain` | twist_mux, velocity smoother, fail-closed CBF node, collision monitor |
| P5 | `feat/nav2-goals-follow` | Nav2 goals: frontal/sagittal observation poses, follow mode on Nav2 |
| P6 | `feat/real-robot-bringup` | real-robot checks, run step by step by a person at the robot |
| P7 | `feat/remove-legacy` | remove the non-ROS backend |

Packages will live in `ros2_ws/src/` (`posture_coach_ros`, `posture_coach_bringup`) and are built with
`colcon build` inside the dev image.

## Dev image (no GPU needed)

```bash
docker build -f docker/Dockerfile -t posture-coach-ros:humble .
docker run --rm -it --network=host -v "$PWD":/ws posture-coach-ros:humble bash
# inside:
uv pip install --python /opt/venv/bin/python --no-deps -e .   # the app, editable
python docker/spike_imports.py                                 # environment check
python -m pytest -q -p no:launch_testing -p no:launch_ros      # see "Python environment"
```

Or open the folder in VS Code and "Reopen in Container" (`.devcontainer/devcontainer.json`).
MuJoCo renders with OSMesa. To run the simulator, mount Hello Robot's Stretch MuJoCo models and set
`STRETCH_MUJOCO_MODELS` to the folder with `stretch.xml`.

## Python environment

Humble's `rclpy` and message packages are compiled for the system **Python 3.10** and **numpy 1.x**. The app's
`uv.lock` targets Python 3.11 and resolves numpy 2.x. In the dev image the app's dependencies are installed in a
venv on the system Python 3.10 that also sees `/opt/ros` (`--system-site-packages`), with numpy pinned below 2
(`docker/ros-constraints.txt`).

`docker/spike_imports.py` checks that this works in one process: it imports rclpy, tf2_ros, OpenCV, MediaPipe,
Ultralytics, faster-whisper, pyrealsense2, Piper and MuJoCo together, renders with MuJoCo, and round-trips ROS
messages with numpy-backed fields.

**Result (checked on the dev image):** the single-process design works. In one Python 3.10 process with numpy
1.26.4: OpenCV 4.11, MediaPipe 1.3 (tasks API), Ultralytics 8.4, torch CPU, faster-whisper 1.2, pyrealsense2,
Piper, MuJoCo 3.2 (OSMesa offscreen render), rclpy and tf2_ros all import, and CameraInfo / Image / LaserScan
round-trip with numpy fields. The app's test suite passes on Python 3.10 as well. So the app imports `rclpy`
directly; no bridge process is needed.

Two things to know:
- ROS installs pytest plugins (`launch_testing`, `launch_ros`) written for the older system pytest. They break the
  venv's pytest at startup, so the app's tests run with `-p no:launch_testing -p no:launch_ros`. ROS packages are
  tested with `colcon test`, which uses the system pytest.
- Code must stay valid on Python 3.10 (the floor in `pyproject.toml`): for example `asyncio.TimeoutError` is not
  the builtin `TimeoutError` before 3.11.

**Fallback** if that ever fails: the app stays on its own Python/numpy, and `posture_coach_ros` runs as a separate
bridge process on the system Python 3.10 (the same pattern as today's `robot_helper.py`).
