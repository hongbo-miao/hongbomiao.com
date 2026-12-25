import argparse
import logging
import sys
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from benchmark import (
    ARM_LENGTH,
    BOX_HALF_SIZE,
    DT,
    INITIAL_ANGLE,
    PIVOT_Z,
    RESULTS_DIR,
    STEPS,
    Recorder,
    add_scene_publisher_argument,
    pendulum_angle_from_bob,
    setup_logging,
)

logger = logging.getLogger(__name__)


def write_pendulum_usd() -> Path:
    """Write scene.xml's pendulum as USD; Isaac Lab's MJCF importer drops the hinge."""
    from pxr import (  # noqa: PLC0415 - available only after launch
        Gf,
        Usd,
        UsdGeom,
        UsdPhysics,
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "isaac-lab-pendulum.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Pendulum")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    # PhysX can't hinge a root link to the world, so hinge on a welded base link.
    base = UsdGeom.Xform.Define(stage, "/Pendulum/base")
    base.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, PIVOT_Z))
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(1.0)
    weld = UsdPhysics.FixedJoint.Define(stage, "/Pendulum/weld")
    weld.CreateBody1Rel().SetTargets([base.GetPath()])
    weld.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, PIVOT_Z))

    link = UsdGeom.Xform.Define(stage, "/Pendulum/pendulum")
    link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, PIVOT_Z))
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(link.GetPrim())
    mass.CreateMassAttr(1.0)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, -ARM_LENGTH))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-6, 1e-6, 1e-6))

    arm = UsdGeom.Capsule.Define(stage, "/Pendulum/pendulum/arm")
    arm.CreateRadiusAttr(0.01)
    arm.CreateHeightAttr(ARM_LENGTH)
    arm.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -ARM_LENGTH / 2))
    bob = UsdGeom.Sphere.Define(stage, "/Pendulum/pendulum/bob")
    bob.CreateRadiusAttr(0.05)
    bob.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -ARM_LENGTH))
    bob.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.3, 0.2)])

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Pendulum/hinge")
    hinge.CreateBody0Rel().SetTargets([base.GetPath()])
    hinge.CreateBody1Rel().SetTargets([link.GetPath()])
    hinge.CreateAxisAttr("Y")
    hinge.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    stage.Save()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(conflict_handler="resolve")
    parser.add_argument(
        "--physics",
        default="isaacsim_physx",
        choices=["isaacsim_physx", "newton_mjwarp"],
    )
    add_launcher_args(parser)
    add_scene_publisher_argument(parser)
    args = parser.parse_args()
    stack = (
        "isaac-lab-physx" if args.physics == "isaacsim_physx" else "isaac-lab-newton"
    )

    sim_cfg = SimulationCfg(dt=DT)
    with launch_simulation(sim_cfg, args):
        # These need the launched simulator.
        import isaaclab.sim as sim_utils  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from isaaclab.actuators import ImplicitActuatorCfg  # noqa: PLC0415
        from isaaclab.assets import (  # noqa: PLC0415
            ArticulationCfg,
            AssetBaseCfg,
            RigidObjectCfg,
        )
        from isaaclab.scene import InteractiveSceneCfg  # noqa: PLC0415
        from isaaclab.utils import configclass, instantiate  # noqa: PLC0415
        from isaaclab.utils.math import quat_apply  # noqa: PLC0415

        @configclass
        class BenchmarkSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/ground",
                spawn=sim_utils.GroundPlaneCfg(),
            )
            light = AssetBaseCfg(
                prim_path="/World/light",
                spawn=sim_utils.DomeLightCfg(intensity=3000.0),
            )
            pendulum = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Pendulum",
                spawn=sim_utils.UsdFileCfg(usd_path=str(write_pendulum_usd())),
                init_state=ArticulationCfg.InitialStateCfg(
                    joint_pos={"hinge": INITIAL_ANGLE},
                ),
                actuators={
                    "hinge": ImplicitActuatorCfg(
                        joint_names_expr=["hinge"],
                        stiffness=0.0,
                        damping=0.0,
                    ),
                },
            )
            box = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Box",
                spawn=sim_utils.CuboidCfg(
                    size=(2 * BOX_HALF_SIZE,) * 3,
                    mass_props=sim_utils.MassCfg(mass=1.0),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.2, 0.6, 0.9),
                    ),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 1.0)),
            )

        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view([0.5, -3.5, 1.5], [0.5, 0.0, 0.8])
        scene = instantiate(BenchmarkSceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()
        pendulum, box = scene["pendulum"], scene["box"]

        # init_state joint_pos isn't applied, so set the release angle directly.
        pendulum.write_joint_position_to_sim_index(
            position=torch.full((1, 1), INITIAL_ANGLE, device=sim.device),
        )
        pendulum.write_joint_velocity_to_sim_index(
            velocity=torch.zeros((1, 1), device=sim.device),
        )
        scene.update(0.0)

        pendulum_body = pendulum.body_names.index("pendulum")
        origin = scene.env_origins[0]
        bob_local = torch.tensor([0.0, 0.0, -ARM_LENGTH], device=sim.device)
        recorder = Recorder(stack, args.scene_publisher)

        def record(t: float) -> None:
            pos = pendulum.data.body_pos_w.torch[0, pendulum_body] - origin
            quat = pendulum.data.body_quat_w.torch[0, pendulum_body]  # (x, y, z, w)
            bob = (pos + quat_apply(quat, bob_local)).cpu().numpy()
            box_pos = (box.data.root_pos_w.torch[0] - origin).cpu().numpy()
            box_quat = box.data.root_quat_w.torch[0].cpu().numpy()  # (x, y, z, w)
            recorder.add(
                t,
                pendulum_angle_from_bob(bob[0], bob[2]),
                float(box_pos[2]),
                {
                    "pendulum": (tuple(pos.cpu().numpy()), tuple(quat.cpu().numpy())),
                    "box": (tuple(box_pos), tuple(box_quat)),
                },
            )

        t = 0.0
        record(t)
        wall = time.perf_counter()
        for _ in range(STEPS):
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT)
            t += DT
            record(t)
        logger.info(
            f"Simulated {STEPS} steps in {time.perf_counter() - wall:.2f} s wall time",
        )
        recorder.save()


if __name__ == "__main__":
    setup_logging()
    main()
