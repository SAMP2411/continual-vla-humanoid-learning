"""Build a relocatable MJCF source scene for the Isaac Sim importer."""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
from g1_assets import ROOT as G1
from g1_coil import scene
from inspire_assets import ROOT as HAND


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("isaac_probe.py"), dest / "isaac_probe.py")
    shutil.copyfile(Path(__file__).with_name("rtx_check.py"), dest / "rtx_check.py")
    root = scene(wide=True, xml_only=True)
    compiler = root.find("compiler")
    base = Path(compiler.attrib.pop("meshdir"))
    for mesh in root.findall(".//asset/mesh[@file]"):
        source = base / mesh.get("file")
        relative = (
            Path("meshes") / ("inspire" if source.parent == HAND.resolve() else "g1") / source.name
        )
        (dest / relative.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest / relative)
        mesh.set("file", relative.as_posix())
    for name, folder in (("unitree", G1), ("inspire", HAND)):
        shutil.copyfile(folder / "LICENSE", dest / (name + "-LICENSE.txt"))
    path = dest / "workcell.xml"
    ET.ElementTree(root).write(path, encoding="utf-8")
    if any(Path(n.get("file")).is_absolute() for n in root.findall(".//*[@file]")):
        raise ValueError("Nonportable path")
    model = mj.MjModel.from_xml_path(str(path))
    for name in ("syringe", "catheter", "flex1_15", "flex-1_15"):
        model.body(name)
    for name in ("thumb", "index"):
        model.sensor(name)
    for name in ("left", "right"):
        model.cam(name)
    model.geom("tray2")
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    stats = {
        key: getattr(model, key)
        for key in ("nbody", "njnt", "nmesh", "ngeom", "ncam", "nsensor", "nu")
    }
    print(stats)
    (dest / "source_check.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    export(Path(__file__).parent / "runs/isaac")
