# Gaussian splatting of recorded sessions (CPU)

A photorealistic 3-D model of the room from what the robot recorded: the head camera's RGB-D keyframes, posed by
lidar SLAM. It runs offline, after the session, on any CPU (no GPU needed). `gs.py` is a compact PyTorch 3-D Gaussian
Splatting (EWA projection, tile binning, front-to-back alpha compositing). `scene.ply` uses the standard 3DGS layout
(degree-0 colour), so it opens in [SuperSplat](https://superspl.at/editor) and other splat viewers.

Setup, once:

    uv sync --extra splat                  # torch (CPU), scipy, plyfile

Every session to use needs its scene map (`scene/points.bin`). `posture-coach report SESSION` builds it.

## One session

    uv run posture-coach report SESSION                    # scene map, if not built yet
    uv run python splat/prep.py  --work out/room SESSION   # keyframes, poses, person masks, start points -> data.npz
    uv run python splat/carve.py --work out/room           # drop floaters the depth camera saw through
    uv run python splat/train.py --work out/room --minutes 15   # resumable: run again to keep training
    uv run python splat/flythrough.py --work out/room      # -> out/room/flythrough.mp4

## Several sessions of the same room, merged

    uv run python splat/align.py --work out/room REF_SESSION OTHER_SESSION...   # -> align.json
    uv run python splat/prep.py  --work out/room                               # uses the sessions in align.json
    # then carve, train and flythrough as above

`align.py` puts every session in the reference session's map frame: a 2-D search over yaw and translation on the
top-down map density, then 3-D ICP. It prints the score and the share of points within 10 cm after ICP. Leave out a
session that scores poorly, or one recorded after the furniture was moved.

## What each step does

* **prep.py**: keeps about `--frames` keyframes (360 by default) and skips frames where the camera turned faster
  than 20°/s (motion blur). It also drops frames whose own depth does not land on the map (bad pose). Pixels not to
  learn from are masked out: the recorded person mask, and anything at body height in front of the person-free map
  (other people, the operator). The start Gaussians are the session maps plus the keyframes' depth, merged into
  4 cm voxels (at most 260 k).
* **train.py**: every 12th view is held out for testing. The loss is 0.8 L1 + 0.2 (1 − SSIM) + 0.2 depth L1, using
  the original 3DGS learning rates. Writes `ckpt.pt`, `scene.ply` and `test_psnr.json` (test PSNR over the
  iterations). `--max-iters` caps the total; `THREADS=n` sets the CPU threads.
* **flythrough.py**: the camera circles a point at head height, looking outward. The defaults are the mean robot
  position, radius 0.45 m and height 1.35 m; change them with `--center x,y --radius --height --tilt`, along with
  `--seconds --size --fov`. `--kmax` trades quality for time.

Times on a 2-core cloud CPU, for the simulated room (404 views at 240×424, about 106 k Gaussians): prep 1 min,
training 0.2–0.6 s per iteration (about 2,000 iterations for a usable model, about 23 dB test PSNR), fly-through
about 1 s per 640×360 frame.
