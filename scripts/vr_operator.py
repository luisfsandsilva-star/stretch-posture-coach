"""A scripted VR operator: the real headset web client (vr.html) in headless Chrome, recorded.

Connects to the robot's VR server like a Quest browser would, shows the operator's view (2-D preview of the same
three.js scene: RGB-D wall, lidar map, robot body, command panel, HUD) and records it as JPEGs named by
CLOCK_MONOTONIC time, so they line up with the rest of a sim_demo.py recording. Actions arrive as JSON lines on
stdin and go through the client itself (panel buttons, take control, stick, fall acknowledgement):

  {"op": "press", "label": "ES"}          look at the panel, point, press, look back
  {"op": "ppas", "values": [4, 2, 3, 1]}  PPAS stepper on the panel (support = index into none/manual/cushions/other)
  {"op": "claim"} / {"op": "release"}     take / give back expert control
  {"op": "stick", "drive": [1, 0]}        left stick (fwd, turn); [0, 0] or null to let go
  {"op": "ack"}                            acknowledge a fall check (left grip hold in the headset)
  {"op": "look", "target": "panel" | "front"}
  {"op": "quit"}

Needs playwright + Chrome (not a project dependency):  python scripts/vr_operator.py --url https://127.0.0.1:8443/
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

HIDE_HTML = "#ui, #help, #alarm, #toast { display: none !important; }"

JS_HELPERS = """
() => {
  const V = window.__vr, THREE_ = V.camera.constructor;
  const cam = V.camera;
  V._front = V._front || cam.quaternion.clone();
  V.tween = (q1, ms) => new Promise((res) => {
    const q0 = cam.quaternion.clone(), t0 = performance.now();
    const step = () => {
      const u = Math.min(1, (performance.now() - t0) / ms), e = u * u * (3 - 2 * u);
      cam.quaternion.copy(q0).slerp(q1, e);
      if (u < 1) requestAnimationFrame(step); else res();
    };
    step();
  });
  V.panelPoint = (u, v) => {   // panel pixel fraction -> world point
    const m = V.panel.mesh, p = m.geometry.parameters;
    const loc = m.position.clone().set((u - 0.5) * p.width, (0.5 - v) * p.height, 0);
    return m.localToWorld(loc);
  };
  V.lookAtPanel = (ms) => {
    const tgt = V.panelPoint(0.5, 0.42);
    const m = new cam.matrix.constructor().lookAt(cam.position, tgt, cam.up);
    const q = cam.quaternion.clone().setFromRotationMatrix(m);
    return V.tween(q, ms);
  };
  V.lookFront = (ms) => V.tween(V._front, ms);
  V.screenOf = (label) => {
    const r = V.rect(label); if (!r) return null;
    const w = V.panel.canvas.width, h = V.panel.canvas.height;
    const p = V.panelPoint((r.x + r.w / 2) / w, (r.y + r.h / 2) / h).project(cam);
    return [(p.x + 1) / 2 * innerWidth, (1 - p.y) / 2 * innerHeight];
  };
  let dot = document.getElementById('__ptr');
  if (!dot) {
    dot = document.createElement('div'); dot.id = '__ptr';
    dot.style.cssText = 'position:fixed;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;' +
      'background:rgba(120,200,255,.85);box-shadow:0 0 0 4px rgba(120,200,255,.35),0 0 18px #7cf;' +
      'z-index:99;display:none;pointer-events:none;transition:transform .15s';
    document.body.appendChild(dot);
  }
  V.point = (xy, on) => {
    if (!xy) { dot.style.display = 'none'; return; }
    dot.style.left = xy[0] + 'px'; dot.style.top = xy[1] + 'px'; dot.style.display = 'block';
    dot.style.transform = on ? 'scale(1.6)' : 'scale(1)';
  };
  return true;
}
"""


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://127.0.0.1:8443/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = (int(x) for x in a.size.split("x"))
    async with async_playwright() as pw:
        b = await pw.chromium.launch(
            executable_path=a.chrome,
            headless=True,
            args=[
                "--ignore-certificate-errors",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
            ],
        )
        ctx = await b.new_context(ignore_https_errors=True, viewport={"width": w, "height": h})
        page = await ctx.new_page()
        page.on("pageerror", lambda e: print("pageerror", e, file=sys.stderr, flush=True))
        await page.goto(a.url)
        await page.add_style_tag(content=HIDE_HTML)
        await page.wait_for_function("() => window.__vr && window.__vr.S.connected", timeout=60000)
        await page.evaluate(JS_HELPERS)
        print(json.dumps({"ready": True}), flush=True)
        running = True

        async def shots():
            nxt = time.monotonic()
            while running:
                t = time.monotonic()
                try:
                    await page.screenshot(path=str(out / f"{t:.3f}.jpg"), type="jpeg", quality=82)
                except Exception as e:  # noqa: BLE001
                    print("shot", e, file=sys.stderr, flush=True)
                nxt = max(nxt + 1.0 / a.fps, time.monotonic())
                await asyncio.sleep(max(0.0, nxt - time.monotonic()))

        async def press(label: str, look_back: bool = True) -> bool:
            await page.evaluate("() => window.__vr.lookAtPanel(700)")
            await asyncio.sleep(0.25)
            xy = await page.evaluate("(l) => window.__vr.screenOf(l)", label)
            await page.evaluate("(xy) => window.__vr.point(xy, false)", xy)
            await asyncio.sleep(0.45)
            await page.evaluate("(xy) => window.__vr.point(xy, true)", xy)
            ok = await page.evaluate("(l) => window.__vr.press(l)", label)
            await asyncio.sleep(0.35)
            await page.evaluate("() => window.__vr.point(null)")
            if look_back:
                await asyncio.sleep(0.6)
                await page.evaluate("() => window.__vr.lookFront(700)")
            return ok

        shooter = asyncio.create_task(shots())
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        while True:
            line = await reader.readline()
            if not line:
                break
            m = json.loads(line)
            op, res = m.get("op"), {"op": m.get("op"), "ok": True}
            if op == "press":
                res["ok"] = await press(m["label"], m.get("look_back", True))
            elif op == "ppas":
                labels = await page.evaluate("() => window.__vr.labels()")
                start = next((x for x in labels if "PPAS" in x), None)
                res["ok"] = bool(start) and await press(start, False)
                for i, v in enumerate(m["values"]):
                    await asyncio.sleep(0.5)
                    labels = await page.evaluate("() => window.__vr.labels()")
                    if i < 3:
                        lab = str(v)
                    else:  # support: the last four buttons before "cancel" are none/manual/cushions/other
                        lab = labels[-5 + v]
                    res["ok"] = res["ok"] and await press(lab, i == len(m["values"]) - 1)
            elif op == "claim":
                await page.evaluate(
                    "() => { document.getElementById('pin').value = '000000';"
                    " document.getElementById('claim').click(); }"
                )
                await asyncio.sleep(1.0)
                res["state"] = await page.evaluate("() => window.__vr.S.teleop")
            elif op == "release":
                await page.evaluate(
                    "() => { window.__vrStick = null; document.getElementById('release').click(); }"
                )
            elif op == "stick":
                await page.evaluate("(d) => { window.__vrStick = d; }", m.get("drive"))
            elif op == "ack":
                await page.evaluate("() => window.__vr.ackAlarm()")
            elif op == "look":
                fn = "lookAtPanel" if m.get("target") == "panel" else "lookFront"
                await page.evaluate(f"() => window.__vr.{fn}({int(m.get('ms', 900))})")
            elif op == "quit":
                break
            print(json.dumps(res), flush=True)
        running = False
        await shooter
        await b.close()


if __name__ == "__main__":
    asyncio.run(main())
