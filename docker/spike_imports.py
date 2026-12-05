"""Environment check for the ROS 2 migration (phase P0).

Can the app's heavy dependencies and ROS 2 Humble's rclpy live in ONE Python process? Humble is built for
Python 3.10 and numpy 1.x, while the app's lock resolves numpy 2.x on 3.11. This script imports everything
together and round-trips ROS messages whose fields go through numpy's C API.

Exit code 0 = the single-process design works; any failure prints which import or check broke.

    source /opt/ros/humble/setup.bash && python docker/spike_imports.py
"""

from __future__ import annotations

import importlib
import sys
import time
import traceback

results: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        info = fn()
        results.append((name, True, str(info or "")))
    except Exception as e:  # report every failure, keep going
        results.append((name, False, f"{type(e).__name__}: {e}"))
        traceback.print_exc()


def version(mod: str):
    return lambda: getattr(importlib.import_module(mod), "__version__", "imported")


check("python", lambda: sys.version.split()[0])
check("numpy", version("numpy"))
check("cv2 (opencv-contrib)", version("cv2"))
check("mediapipe", version("mediapipe"))
check("mediapipe.tasks.vision", lambda: importlib.import_module("mediapipe.tasks.python.vision") and "ok")
check("ultralytics", version("ultralytics"))
check("torch", version("torch"))
check("faster_whisper", version("faster_whisper"))
check("pyrealsense2", lambda: importlib.import_module("pyrealsense2") and "imported")
check("piper", lambda: importlib.import_module("piper") and "imported")
check("mujoco", version("mujoco"))


def mujoco_render():
    import mujoco

    m = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><light pos='0 0 3'/><geom type='box' size='.1 .1 .1'/></worldbody></mujoco>"
    )
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 64, 64)
    mujoco.mj_forward(m, d)
    r.update_scene(d)
    img = r.render()
    return f"rendered {img.shape}"


check("mujoco offscreen render (osmesa)", mujoco_render)
check(
    "stretch_posture_coach.pipeline",
    lambda: importlib.import_module("stretch_posture_coach.pipeline") and "ok",
)
check("rclpy", lambda: importlib.import_module("rclpy") and "imported")
check("tf2_ros", lambda: importlib.import_module("tf2_ros") and "imported")


def ros_roundtrip():
    """Publish and receive messages with numpy-backed fields (CameraInfo.k is a float64 array, Image.data bytes,
    LaserScan.ranges float32[]) inside one process."""
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image, LaserScan

    rclpy.init()
    try:
        node = Node("spike")
        got: dict[str, object] = {}
        node.create_subscription(CameraInfo, "spike/info", lambda m: got.setdefault("info", m), 1)
        node.create_subscription(Image, "spike/img", lambda m: got.setdefault("img", m), 1)
        node.create_subscription(LaserScan, "spike/scan", lambda m: got.setdefault("scan", m), 1)
        p_info = node.create_publisher(CameraInfo, "spike/info", 1)
        p_img = node.create_publisher(Image, "spike/img", 1)
        p_scan = node.create_publisher(LaserScan, "spike/scan", 1)

        info = CameraInfo()
        info.k = np.arange(9, dtype=np.float64)
        frame = (np.arange(48 * 64 * 3) % 256).astype(np.uint8).reshape(48, 64, 3)
        img = Image(height=48, width=64, encoding="bgr8", step=64 * 3, data=frame.tobytes())
        scan = LaserScan()
        scan.ranges = np.linspace(0.3, 5.0, 360, dtype=np.float32).tolist()

        t0 = time.monotonic()
        while len(got) < 3 and time.monotonic() - t0 < 10:
            p_info.publish(info)
            p_img.publish(img)
            p_scan.publish(scan)
            rclpy.spin_once(node, timeout_sec=0.1)
        if len(got) < 3:
            raise RuntimeError(f"only received {sorted(got)}")
        back = np.frombuffer(bytes(got["img"].data), np.uint8).reshape(48, 64, 3)
        assert np.array_equal(back, frame), "image bytes changed"
        assert np.allclose(np.asarray(got["info"].k), np.arange(9)), "CameraInfo.k changed"
        assert len(got["scan"].ranges) == 360, "scan length changed"
        node.destroy_node()
    finally:
        rclpy.shutdown()
    return "CameraInfo, Image, LaserScan round-trip ok"


check("ROS 2 message round-trip with numpy fields", ros_roundtrip)

width = max(len(n) for n, _, _ in results)
print("\n=== spike_imports ===")
for name, ok, info in results:
    print(f"{'OK  ' if ok else 'FAIL'} {name.ljust(width)}  {info}")
failed = [n for n, ok, _ in results if not ok]
print(
    "RESULT:", "single-process design works" if not failed else f"{len(failed)} failed: {', '.join(failed)}"
)
sys.exit(1 if failed else 0)
