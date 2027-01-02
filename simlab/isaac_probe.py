"""Isaac Sim 5.1 standalone import probe. No walking or grasp controller."""

from pathlib import Path


def main():
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import omni.kit.commands
        import omni.timeline
        import omni.usd
        from isaacsim.core.utils.extensions import enable_extension
        from pxr import Gf, UsdGeom, UsdPhysics

        enable_extension("isaacsim.asset.importer.mjcf")
        app.update()
        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        folder = Path(__file__).resolve().parent
        ok, cfg = omni.kit.commands.execute("MJCFCreateImportConfig")
        if not ok:
            raise RuntimeError("Enable the MJCF importer")
        cfg.set_fix_base(False)
        cfg.set_make_default_prim(False)
        ok, _ = omni.kit.commands.execute(
            "MJCFCreateAsset",
            mjcf_path=str(folder / "workcell.xml"),
            import_config=cfg,
            prim_path="/G1Lab",
        )
        if not ok:
            raise RuntimeError("MJCF import failed")
        app.update()
        prims = list(stage.Traverse())
        names = {p.GetName().lower() for p in prims}
        missing = [
            s
            for s in ("pelvis", "syringe", "catheter", "thumb", "index", "flex", "tray2")
            if not any(s in n for n in names)
        ]
        collisions = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims)
        print("Collision prims", collisions, "missing names", missing)
        if (
            missing
            or not collisions
            or not any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in prims)
        ):
            raise RuntimeError("Inspect importer output and prim naming before continuing")
        if not any(p.IsA(UsdPhysics.Scene) for p in prims):
            scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
            scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
            scene.CreateGravityMagnitudeAttr(9.81)
        stage.Export(str(folder / "inspection.usda"))
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(12):
            app.update()
        elapsed = timeline.get_current_time()
        timeline.stop()
        if elapsed <= 0:
            raise RuntimeError("Timeline did not advance")
        print("Uncontrolled stage advanced", elapsed, "s. No manipulation score.")
    finally:
        app.close()


if __name__ == "__main__":
    main()
