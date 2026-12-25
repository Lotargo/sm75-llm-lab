"""Procedural Blender 5.2 Cycles orthographic renderer for Strata Studio MAGI (EVA) 3D UI hardware assets.

Run headless:
    "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" --background --python ui/blender/build_magi_assets.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "ui" / "assets" / "magi"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = True
    scene.cycles.samples = 48
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 4
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    # Prefer GPU CUDA if available (SM75 / Turing supported), fallback to CPU
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        enabled = False
        for d in prefs.devices:
            if d.type == "CUDA":
                d.use = True
                enabled = True
        if enabled:
            scene.cycles.device = "GPU"
        else:
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    # Crisp color transform so emissive amber/crimson stay punchy without muddy desaturation
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def setup_world_and_lights(width: float, height: float, warm_boost: float = 1.0) -> None:
    world = bpy.data.worlds.new("MagiWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.045, 0.042, 0.040, 1.0)
        bg.inputs["Strength"].default_value = 0.75

    def add_area(name: str, loc, rot_deg, sx: float, sy: float, energy: float, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = sx
        ldata.size_y = sy
        ldata.energy = energy
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lobj

    span = max(width, height)
    # Top-left raking specular key light (creates crisp physical bevel highlight along top & left edges)
    add_area(
        "KeyTopLeft",
        (-width * 0.28, height * 0.85, span * 0.65),
        (-48, -14, 0),
        width * 1.15,
        height * 0.9,
        140.0 * (span / 10.0) ** 2,
        (1.0, 0.96, 0.90),
    )
    # Subtle warm amber rim bounce from bottom-right
    add_area(
        "RimAmber",
        (width * 0.35, -height * 0.95, span * 0.42),
        (56, 16, 0),
        width * 0.9,
        height * 0.6,
        36.0 * warm_boost * (span / 10.0) ** 2,
        (1.0, 0.56, 0.18),
    )
    # Cool graphite fill directly overhead to read brushed micro-texture evenly
    add_area(
        "FillTop",
        (0.0, 0.0, span * 1.1),
        (0, 0, 0),
        width * 1.3,
        height * 1.3,
        24.0 * (span / 10.0) ** 2,
        (0.86, 0.90, 0.96),
    )


def setup_ortho_camera(width: float, height: float, res_x: int, res_y: int) -> None:
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(width, height * (res_x / res_y))
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 10.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100


def make_brushed_metal(name: str, base_rgb, metallic: float = 0.82, roughness: float = 0.34, bump_strength: float = 0.035):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
        bsdf.inputs["Coat Roughness"].default_value = 0.22

    # Subtle horizontal brushed anodized grain
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.5, 42.0, 1.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.008

    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emissive_acrylic(name: str, base_rgb, emit_rgb, emit_strength: float = 1.65, roughness: float = 0.18):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.55
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emit_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_beveled_plate(
    name: str,
    width: float,
    height: float,
    depth: float,
    chamfer: float,
    bevel_w: float,
    loc=(0.0, 0.0, 0.0),
    mat=None,
    segments: int = 3,
):
    """Create a 45-degree octagonal chamfered armor plate with physical 3D edge bevels."""
    hw, hh = width / 2.0, height / 2.0
    c = min(chamfer, hw * 0.45, hh * 0.45)
    if c > 0.0001:
        pts = [
            (-hw + c, -hh),
            (hw - c, -hh),
            (hw, -hh + c),
            (hw, hh - c),
            (hw - c, hh),
            (-hw + c, hh),
            (-hw, hh - c),
            (-hw, -hh + c),
        ]
    else:
        pts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]

    bm = bmesh.new()
    verts = [bm.verts.new((x, y, 0.0)) for x, y in pts]
    face = bm.faces.new(verts)
    res = bmesh.ops.extrude_face_region(bm, geom=[face])
    ext_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=(0.0, 0.0, depth))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    if bevel_w > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel_w,
            segments=segments,
            profile=0.55,
            affect="EDGES",
            clamp_overlap=True,
        )

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def add_polygon_plate(name: str, pts_2d, depth: float, bevel_w: float, z0: float, mat=None, segments: int = 2):
    bm = bmesh.new()
    verts = [bm.verts.new((x, y, z0)) for x, y in pts_2d]
    face = bm.faces.new(verts)
    res = bmesh.ops.extrude_face_region(bm, geom=[face])
    ext_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=(0.0, 0.0, depth))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel_w > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel_w,
            segments=segments,
            profile=0.55,
            affect="EDGES",
            clamp_overlap=True,
        )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def add_hex_bolt(name: str, x: float, y: float, z: float, radius: float, mat_ring, mat_well):
    # Outer metallic socket rim
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=radius, depth=0.028, location=(x, y, z))
    ring = bpy.context.active_object
    ring.name = name + "_ring"
    ring.data.materials.append(mat_ring)
    # Recessed hex socket
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=radius * 0.56, depth=0.02, location=(x, y, z + 0.011))
    sock = bpy.context.active_object
    sock.name = name + "_hex"
    sock.data.materials.append(mat_well)


def add_angled_stripe(name: str, x_center: float, y_center: float, w: float, h: float, skew: float, z: float, mat):
    hw, hh = w / 2.0, h / 2.0
    pts = [
        (x_center - hw + skew, y_center - hh),
        (x_center + hw + skew, y_center - hh),
        (x_center + hw - skew, y_center + hh),
        (x_center - hw - skew, y_center + hh),
    ]
    return add_polygon_plate(name, pts, depth=0.018, bevel_w=0.004, z0=z, mat=mat, segments=2)


# ---------------------------------------------------------------------- Asset 1: Top Command Rail
def render_magi_rail() -> None:
    clear_scene()
    W, H = 16.0, 0.92
    setup_ortho_camera(W, H, 1600, 92)
    setup_world_and_lights(W, H, warm_boost=1.2)

    m_bed = make_brushed_metal("Bed", (0.025, 0.023, 0.022), metallic=0.65, roughness=0.48, bump_strength=0.02)
    m_armor = make_brushed_metal("Armor", (0.088, 0.082, 0.078), metallic=0.84, roughness=0.32, bump_strength=0.035)
    m_armor_hi = make_brushed_metal("ArmorHi", (0.118, 0.110, 0.104), metallic=0.86, roughness=0.28, bump_strength=0.03)
    m_bolt = make_brushed_metal("Bolt", (0.34, 0.32, 0.30), metallic=0.92, roughness=0.24, bump_strength=0.01)
    m_well = make_brushed_metal("Well", (0.014, 0.013, 0.012), metallic=0.4, roughness=0.6, bump_strength=0.0)
    m_amber = make_emissive_acrylic("Amber", (0.95, 0.16, 0.005), (1.0, 0.19, 0.006), emit_strength=0.72)
    m_crimson = make_emissive_acrylic("Crimson", (0.76, 0.022, 0.018), (0.85, 0.028, 0.020), emit_strength=0.65)
    m_steel = make_brushed_metal("SteelStripe", (0.48, 0.44, 0.40), metallic=0.88, roughness=0.28, bump_strength=0.01)

    # Dark chassis bed
    add_beveled_plate("RailBed", W - 0.02, H - 0.02, 0.08, chamfer=0.06, bevel_w=0.014, loc=(0, 0, 0.0), mat=m_bed)

    # Left armored bulkhead plate with 45-degree diagonal split positioned in the open mid-span
    left_pts = [
        (-W / 2 + 0.06, -H / 2 + 0.06),
        (-0.08, -H / 2 + 0.06),
        (-0.60, H / 2 - 0.06),
        (-W / 2 + 0.06, H / 2 - 0.06),
    ]
    add_polygon_plate("LeftArmor", left_pts, depth=0.14, bevel_w=0.028, z0=0.06, mat=m_armor, segments=3)

    # Right stepped bulkhead plate (slightly higher sheen)
    right_pts = [
        (0.10, -H / 2 + 0.06),
        (W / 2 - 0.06, -H / 2 + 0.06),
        (W / 2 - 0.06, H / 2 - 0.06),
        (-0.42, H / 2 - 0.06),
    ]
    add_polygon_plate("RightArmor", right_pts, depth=0.14, bevel_w=0.028, z0=0.06, mat=m_armor_hi, segments=3)

    # Diagonal Evangelion hazard stripes inlaid along the split seam
    add_angled_stripe("StripeAmber1", -1.40, 0.0, 0.22, H - 0.15, 0.26, 0.194, m_amber)
    add_angled_stripe("StripeCrimson", -1.06, 0.0, 0.18, H - 0.15, 0.26, 0.194, m_crimson)
    add_angled_stripe("StripeSteel", -0.76, 0.0, 0.12, H - 0.15, 0.26, 0.194, m_steel)

    # Machined recessed cooling louvres (open center-right stretch before utility chips)
    for i in range(9):
        vx = 0.42 + i * 0.115
        add_beveled_plate(
            f"Vent_{i}",
            0.048,
            0.38,
            0.022,
            chamfer=0.008,
            bevel_w=0.006,
            loc=(vx, 0.0, 0.192),
            mat=m_well,
            segments=2,
        )

    # Slim phosphor amber telemetry bar along lower center-right bevel
    add_beveled_plate(
        "LedBar",
        1.05,
        0.045,
        0.018,
        chamfer=0.01,
        bevel_w=0.004,
        loc=(0.88, -H / 2 + 0.13, 0.194),
        mat=m_amber,
        segments=2,
    )

    # Recessed titanium hex-socket bolts
    for idx, bx in enumerate((-W / 2 + 0.24, -1.96, 0.10, W / 2 - 0.24)):
        add_hex_bolt(f"Bolt_{idx}", bx, 0.0, 0.194, 0.065, m_bolt, m_well)

    out_path = OUT_DIR / "magi-rail.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


# ---------------------------------------------------------------------- Asset 2-4: Backlit & Matte Console Keys
def render_console_key(filename: str, kind: str, res_x: int = 360, res_y: int = 80) -> None:
    clear_scene()
    W, H = res_x / 100.0, res_y / 100.0
    setup_ortho_camera(W, H, res_x, res_y)
    setup_world_and_lights(W, H, warm_boost=1.0)

    m_bezel = make_brushed_metal("Bezel", (0.032, 0.030, 0.028), metallic=0.75, roughness=0.40, bump_strength=0.02)
    if kind == "amber":
        m_cap = make_emissive_acrylic("CapAmber", (0.92, 0.15, 0.005), (1.0, 0.18, 0.006), emit_strength=0.66, roughness=0.22)
        m_slash = make_brushed_metal("SlashDark", (0.04, 0.02, 0.01), metallic=0.5, roughness=0.4, bump_strength=0.01)
    elif kind == "crimson":
        m_cap = make_emissive_acrylic("CapCrimson", (0.72, 0.020, 0.018), (0.82, 0.025, 0.020), emit_strength=0.58, roughness=0.22)
        m_slash = make_brushed_metal("SlashDark", (0.05, 0.01, 0.01), metallic=0.5, roughness=0.4, bump_strength=0.01)
    else:
        m_cap = make_brushed_metal("CapDark", (0.115, 0.108, 0.102), metallic=0.80, roughness=0.32, bump_strength=0.03)
        m_slash = None

    # Outer physical machined housing bezel
    add_beveled_plate("KeyBezel", W - 0.02, H - 0.02, 0.10, chamfer=0.11, bevel_w=0.022, loc=(0, 0, 0.0), mat=m_bezel)
    # Raised chamfered tactile keycap
    add_beveled_plate("KeyCap", W - 0.12, H - 0.12, 0.18, chamfer=0.09, bevel_w=0.042, loc=(0, 0, 0.06), mat=m_cap, segments=4)

    # Subtle diagonal mechanical grip notches on the flanks of primary amber/crimson switches
    if m_slash is not None:
        for side in (-1.0, 1.0):
            x_base = side * (W / 2.0 - 0.28)
            add_angled_stripe(f"GripA_{side}", x_base, 0.0, 0.038, H * 0.42, 0.055, 0.236, m_slash)
            add_angled_stripe(f"GripB_{side}", x_base - side * 0.085, 0.0, 0.038, H * 0.42, 0.055, 0.236, m_slash)

    out_path = OUT_DIR / filename
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


# ---------------------------------------------------------------------- Asset 5: Armored Tactical Chassis Bar
def render_magi_bar() -> None:
    clear_scene()
    W, H = 16.0, 1.04
    setup_ortho_camera(W, H, 1600, 104)
    setup_world_and_lights(W, H, warm_boost=0.8)

    m_bed = make_brushed_metal("BarBed", (0.022, 0.020, 0.019), metallic=0.70, roughness=0.45, bump_strength=0.02)
    m_plate = make_brushed_metal("BarPlate", (0.072, 0.067, 0.064), metallic=0.82, roughness=0.35, bump_strength=0.032)
    m_bolt = make_brushed_metal("BarBolt", (0.30, 0.28, 0.26), metallic=0.90, roughness=0.25, bump_strength=0.01)
    m_well = make_brushed_metal("BarWell", (0.014, 0.013, 0.012), metallic=0.4, roughness=0.6, bump_strength=0.0)
    m_amber = make_emissive_acrylic("BarAmber", (0.95, 0.16, 0.005), (1.0, 0.19, 0.006), emit_strength=0.72)

    add_beveled_plate("BarOuter", W - 0.02, H - 0.02, 0.08, chamfer=0.10, bevel_w=0.018, loc=(0, 0, 0.0), mat=m_bed)
    add_beveled_plate("BarInner", W - 0.14, H - 0.14, 0.14, chamfer=0.08, bevel_w=0.028, loc=(0, 0, 0.05), mat=m_plate, segments=3)

    # Corner hex fasteners
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            add_hex_bolt(
                f"BarBolt_{sx}_{sy}",
                sx * (W / 2 - 0.24),
                sy * (H / 2 - 0.22),
                0.184,
                0.052,
                m_bolt,
                m_well,
            )

    # Small recessed amber status slit bottom-right
    add_beveled_plate("BarLed", 0.85, 0.036, 0.015, chamfer=0.008, bevel_w=0.003, loc=(W / 2 - 1.15, -H / 2 + 0.14, 0.186), mat=m_amber)

    out_path = OUT_DIR / "magi-bar.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def main() -> None:
    render_magi_rail()
    render_console_key("magi-key-amber.png", "amber", 360, 80)
    render_console_key("magi-key-crimson.png", "crimson", 360, 80)
    render_console_key("magi-key-dark.png", "dark", 320, 76)
    render_magi_bar()
    print("ALL_MAGI_3D_ASSETS_DONE")


if __name__ == "__main__":
    main()
