"""Optional offline CPU still. Install mitsuba==3.10.0 in the simulation environment."""

import argparse
import tempfile
from pathlib import Path

import mitsuba as mi
import mujoco as mj
import numpy as np
from g1_coil import ROOT, run, scene

mi.set_variant("scalar_rgb")
T = mi.ScalarTransform4f


def photo(m, q, folder, width, samples):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    target = (d.geom("thumb").xpos + d.geom("index").xpos) / 2
    camera = T.look_at(
        origin=target + [0.28, -0.20, 0.14], target=target + [0, 0, 0.03], up=[0, 0, 1]
    )
    sc = dict(
        type="scene",
        integrator=dict(type="path", max_depth=5),
        sensor=dict(
            type="perspective",
            fov=47,
            to_world=camera,
            film=dict(type="hdrfilm", width=width, height=width * 9 // 16),
        ),
        sky=dict(type="constant", radiance=dict(type="rgb", value=[0.38, 0.42, 0.49])),
    )
    for j, (pos, power) in enumerate([([0.9, -0.6, 1.58], 4), ([0.36, 0.74, 1.62], 3)]):
        sc["softbox" + str(j)] = dict(
            type="rectangle",
            to_world=T.look_at(origin=pos, target=target, up=[0, 1, 0]) @ T.scale([0.42, 0.25, 1]),
            emitter=dict(type="area", radiance=dict(type="rgb", value=[power] * 3)),
        )
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.group[0] == 3 or g.rgba[3] < 0.1:
            continue
        M = np.eye(4)
        M[:3, :3] = d.geom_xmat[i].reshape(3, 3)
        M[:3, 3] = d.geom_xpos[i]
        t = T(M)
        kind = mj.mjtGeom(g.type[0]).name[7:].lower()
        color = np.clip(g.rgba[:3] ** 1.8, 0.012, 0.88)
        bsdf = dict(
            type="roughplastic",
            alpha=0.21,
            diffuse_reflectance=dict(type="rgb", value=color.tolist()),
        )
        obj = dict(type="cube", to_world=t, bsdf=bsdf)
        if kind == "mesh":
            mesh = m.mesh(g.dataid[0])
            v = m.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]]
            f = m.mesh_face[mesh.faceadr[0] : mesh.faceadr[0] + mesh.facenum[0]]
            file = folder / f"{i}.ply"
            with file.open("wb") as out:
                header = (
                    f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    f"element face {len(f)}\n"
                    "property list uchar int vertex_indices\nend_header\n"
                )
                out.write(header.encode())
                v.astype("<f4").tofile(out)
                data = np.empty(len(f), dtype=[("n", "u1"), ("idx", "<i4", 3)])
                data["n"] = 3
                data["idx"] = f
                data.tofile(out)
            obj.update(type="ply", filename=str(file))
        elif kind == "box":
            obj.update(to_world=t @ T.scale(g.size.tolist()))
        elif kind in ("sphere", "ellipsoid"):
            obj.update(type="sphere", radius=float(g.size[0]))
        elif kind in ("cylinder", "capsule"):
            r, h = map(float, g.size[:2])
            obj.update(type="cylinder", radius=r, p0=[0, 0, -h], p1=[0, 0, h])
            for sign in (-1, 1):
                end = t @ T.translate([0, 0, sign * h])
                if kind == "capsule":
                    sc[f"end{i}_{sign}"] = dict(type="sphere", radius=r, to_world=end, bsdf=bsdf)
                else:
                    sc[f"end{i}_{sign}"] = dict(
                        type="disk",
                        to_world=end @ T.rotate([1, 0, 0], 90 - 90 * sign) @ T.scale([r, r, r]),
                        bsdf=bsdf,
                    )
        else:
            continue
        sc["part" + str(i)] = obj
    image = mi.render(mi.load_dict(sc), spp=samples)
    mi.Bitmap(image).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, True).write(
        str(ROOT / "coil.png")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    if not args.cached:
        m, frames, stats = run()
        if not stats["success"]:
            raise RuntimeError("Invalid episode")
        np.save(ROOT / "poses.npy", frames)
    with tempfile.TemporaryDirectory() as tmp:
        photo(scene(), np.load(ROOT / "poses.npy")[505], Path(tmp), args.width, args.samples)
