"""Unitree G1 bilateral workbench task. Distances in metres."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from g1_assets import ROOT

SIDES = ("right", "left")


def scene(xml_only=False):
    root = ET.parse(ROOT / "g1_with_hands.xml").getroot()
    root.find("compiler").set("meshdir", str((ROOT / "assets").resolve()))
    ET.SubElement(root, "statistic", center=".2 0 .76", extent="2.0")
    root.remove(root.find("keyframe"))
    root.append(
        ET.fromstring("""<visual><global offwidth="1280" offheight="720"/>
      <quality shadowsize="2048" offsamples="4"/>
      <headlight ambient=".38 .4 .44" diffuse=".32 .32 .32" specular=".3 .3 .3"/>
      <map shadowscale="1.15" shadowclip="3" znear=".01"/></visual>""")
    )
    asset = root.find("asset")
    asset.extend(
        ET.fromstring("""<assets>
    <texture type="skybox" builtin="gradient" rgb1=".22 .31 .42" rgb2=".8 .86 .91"
       width="512" height="512"/>
    <texture type="2d" name="tile" builtin="checker" rgb1=".29 .34 .39"
       rgb2=".32 .37 .42" width="256" height="256"/>
    <material name="floor" texture="tile" texrepeat="2 2" texuniform="true" reflectance=".04"/>
    </assets>""")
    )
    w = root.find("worldbody")
    w.extend(
        ET.fromstring("""<items>
    <light pos="1 -1 3" dir="-.4 .3 -1" type="directional" diffuse=".54 .51 .47"/>
    <light pos="-1 1 2" dir=".6 -.6 -1" type="directional" diffuse=".45 .54 .66"
       castshadow="false"/>
    <geom name="ground" type="plane" size="0 0 .1" material="floor"/>
    <geom type="box" name="bench" size=".25 .45 .022" pos=".52 0 .768" rgba=".48 .4 .31 1"/>
    <geom type="box" size=".24 .44 .033" pos=".52 0 .713" rgba=".12 .16 .21 1"/>
    </items>""")
    )

    # Non-contact scenery and dark visor insert. Keep the original inertias.
    def prop(parent, pos, size, color, shape="box"):
        ET.SubElement(
            parent,
            "geom",
            type=shape,
            pos=pos,
            size=size,
            rgba=color,
            contype="0",
            conaffinity="0",
            mass="0",
            group="2",
        )

    torso = root.find(".//body[@name='torso_link']")
    prop(torso, ".033 0 .374", ".052 .061 .077", ".032 .046 .064 1", "ellipsoid")
    for y in (-0.026, 0.026):
        prop(torso, f".083 {y} .389", ".006 .008 .008", ".06 .19 .26 1", "ellipsoid")
    slate = ".095 .13 .17 1"
    for j in range(-5, 6):
        prop(w, f"-2.4 {j * 0.8} 1.6", ".04 .398 1.6", ".49 .54 .58 1")
    for sign in (-1, 1):
        prop(w, f"0 {3 * sign} 1.6", "3 .05 1.6", ".46 .52 .57 1")
        for z in (0.12, 0.93, 2.25):
            prop(w, f"0 {2.93 * sign} {z}", "3 .025 .035", slate)
            prop(w, f"-2.34 0 {z}", ".02 3 .03", slate)
        for j in range(6):
            prop(w, f"{j * 0.88 - 2} {2.93 * sign} 1.6", ".419 .027 .61", ".2 .29 .36 1")
            prop(w, f"{j * 0.88 - 2} {2.89 * sign} 2.12", ".38 .015 .016", ".7 .85 .92 1")
        for z in (0.3, 0.76, 1.22, 1.68):
            prop(w, f"-1.95 {sign * 1.52} {z}", ".23 .72 .023", slate)
            for k in range(3):
                y = sign * (1.06 + 0.46 * k)
                prop(
                    w,
                    f"-1.97 {y} {z + 0.15}",
                    ".195 .19 .125",
                    ".09 .27 .35 1" if k != 1 else ".24 .29 .32 1",
                )
                prop(w, f"-1.77 {y} {z + 0.17}", ".004 .065 .023", ".75 .81 .8 1")
        for y in (0.84, 2.2):
            prop(w, f"-1.74 {sign * y} .91", ".025 .025 .91", slate)
    for y in (-0.39, 0.39):
        for x in (0.32, 0.72):
            ET.SubElement(
                w,
                "geom",
                type="box",
                size=".023 .023 .34",
                pos=f"{x} {y} .34",
                rgba=".16 .21 .25 1",
            )
    if xml_only:
        return root
    for side, y, color in zip(
        SIDES, (-0.15, 0.15), (".98 .29 .04 1", ".02 .51 .77 1"), strict=True
    ):
        body = ET.SubElement(w, "body", name=side, pos=f".40 {y} .866")
        ET.SubElement(body, "freejoint")
        ET.SubElement(
            body,
            "geom",
            name=side,
            type="box",
            size=".052 .052 .075",
            mass=".29",
            friction=".46 .01 .001",
            rgba=color,
        )
        for dy in (-0.07, 0.07):
            ET.SubElement(
                w,
                "geom",
                type="box",
                pos=f".56 {y + dy} .7903",
                size=".06 .003 .0003",
                rgba=color,
                contype="0",
                conaffinity="0",
            )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def motion(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def run(together=False):
    model = scene()
    d = mj.MjData(model)
    d.qpos[2] = 0.79
    ids = model.actuator_trnid[:, 0]
    q = model.jnt_qposadr[ids]
    v = model.jnt_dofadr[ids]
    hits = set()
    floor = model.geom("ground").id
    support = 0
    samples = []
    lowest = 1.0
    tilt = 0.0
    for i in range(2700 if together else 4000):
        t = i * model.opt.timestep
        for side, delay in zip(SIDES, (1, 1) if together else (1, 4.2), strict=True):
            f = motion((t - delay) / 1.65) - motion((t - delay - 1.95) / 1.1)
            a = 0.57 - (1.08) * f
            d.actuator(side + "_shoulder_pitch_joint").ctrl[0] = a
            d.actuator(side + "_shoulder_yaw_joint").ctrl[0] = (1 if side == "right" else -1) * (
                0.17 - 0.36 * f
            )
            d.actuator(side + "_elbow_joint").ctrl[0] = -a + 0.18 * f
        if not i:
            d.qpos[q] = d.ctrl
            mj.mj_forward(model, d)
        d.ctrl[:] += d.qfrc_bias[v] / 500
        mj.mj_step(model, d)
        d.ctrl[:] = 0
        feet = set()
        for c in d.contact:
            names = [model.body(model.geom_bodyid[j]).name for j in c.geom]
            for side in SIDES:
                if floor in c.geom and side + "_ankle_roll_link" in names:
                    feet.add(side)
                if side in names and any(n.startswith(side + "_hand") for n in names):
                    hits.add(side)
        support += int(len(feet) == 2)
        lowest = min(lowest, float(d.qpos[2]))
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(d.body("torso_link").xmat[8], -1, 1)))))
        if i % 20 == 0:
            samples.append(d.qpos.copy())
        if d.qpos[2] < 0.68:
            break
    offsets = [
        (d.body(s).xpos - [0.4, y, 0.865]).tolist()
        for s, y in zip(SIDES, (-0.15, 0.15), strict=True)
    ]
    errors = [float(np.hypot(x - 0.16, y)) for x, y, z in offsets]
    still = all(np.linalg.norm(d.body(s).cvel) < 0.02 for s in SIDES)
    ok = (
        len(hits) == 2
        and max(errors) < 0.02
        and lowest > 0.75
        and tilt < 6
        and still
        and support > i * 0.95
    )
    report = dict(
        together=together,
        contacts=sorted(hits),
        offsets_m=offsets,
        errors_m=errors,
        min_pelvis_m=lowest,
        max_tilt_deg=tilt,
        dual_support=support / (i + 1),
        settled=still,
        success=bool(ok),
    )
    print(report, flush=True)
    (ROOT / ("together.json" if together else "sequential.json")).write_text(
        json.dumps(report, indent=2)
    )
    if not ok:
        raise RuntimeError("Missed G1 workbench criteria")
    return model, samples


def render(model, samples, preview=False):
    from PIL import Image

    w, h = (640, 360) if preview else (1280, 720)
    d = mj.MjData(model)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    with mj.Renderer(model, h, w) as renderer:
        if not preview:
            proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1280x720",
                    "-r",
                    "25",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(ROOT / "G1.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        for i in [0, 65, 145] if preview else range(len(samples)):
            d.qpos[:] = samples[i]
            mj.mj_forward(model, d)
            cam.lookat[:] = (0.18, 0, 0.73)
            cam.distance = 2.16
            cam.azimuth = 132 + 10 * i / 200
            cam.elevation = -12
            if 32 <= i < 93:
                cam.lookat[:] = (0.26, -0.04, 0.98)
                cam.distance = 1.09
                cam.azimuth = 115 + 0.25 * (i - 32)
                cam.elevation = -17
            elif 100 <= i < 168:
                cam.lookat[:] = (0.28, 0.04, 0.99)
                cam.distance = 1.25
                cam.azimuth = 230 - 0.22 * (i - 100)
                cam.elevation = -24
            if i >= 200:
                u = (i - 200) / 135
                cam.lookat[:] = (0.22, 0, 0.94)
                cam.distance = 1.48 + 0.38 * u
                cam.azimuth = 160 + 40 * u
                cam.elevation = -34 + 12 * u
            renderer.update_scene(d, camera=cam, scene_option=opt)
            rgb = renderer.render()
            if preview:
                Image.fromarray(rgb).save(ROOT / f"view{i}.png")
            else:
                proc.stdin.write(rgb.tobytes())
        if not preview:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("video encode failed")


if __name__ == "__main__":
    robot, a = run()
    _, b = run(True)
    if "--test" not in sys.argv:
        render(robot, a + b, preview="--preview" in sys.argv)
