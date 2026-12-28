"""Render an evaluated gait with a following camera and fixed floor markings."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import gait
from PIL import Image


def render(root):
    tree = ET.parse(gait.XML)
    for i in range(-2, 14):
        ET.SubElement(
            tree.find("worldbody"),
            "geom",
            type="box",
            size=".008 1 .001",
            pos=f"{i / 2} 0 .002",
            contype="0",
            conaffinity="0",
            rgba=".85 .92 .95 1",
        )
    mj = gait.mj
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    model.vis.headlight.ambient[:] = 0.6
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = 2.65, 113, -10
    frames = []
    report = json.loads((root / "gait-final.json").read_text())
    with mj.Renderer(model, 288, 512) as renderer:

        def capture(data):
            cam.lookat[:] = (data.qpos[0] + 0.12, 0, 0.83)
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render().copy()))

        actual = gait.rollout(model, report["policy"], 6.0, report["velocities"][0], capture)
    print(actual)
    frames[0].save(
        root / "walk.webp", save_all=True, append_images=frames[1:], duration=60, loop=0, quality=85
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
