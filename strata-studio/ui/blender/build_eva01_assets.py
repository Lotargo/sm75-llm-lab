"""Procedural Blender 5.2 Cycles orthographic renderer for Strata Studio EVA-01 3D UI armor assets.

Run headless:
    "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" --background --python ui/blender/build_eva01_assets.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "ui" / "assets" / "eva01"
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

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        enabled = False
        for d in prefs.devices:
            if d.type == "CUDA":
                d.use = True
                enabled = True
        scene.cycles.device = "GPU" if enabled else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def setup_world_and_lights(width: float, height: float) -> None:
    world = bpy.data.worlds.new("EvaWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.042, 0.025, 0.068, 1.0)
        bg.inputs["Strength"].default_value = 0.82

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
    # Cool violet-white specular key light top-left
    add_area(
        "KeyViolet",
        (-width * 0.28, height * 0.85, span * 0.65),
        (-48, -14, 0),
        width * 1.15,
        height * 0.9,
        145.0 * (span / 10.0) ** 2,
        (0.92, 0.86, 1.0),
    )
    # Bio-green rim bounce bottom-right (classic EVA-01 chest/armor underglow)
    add_area(
        "RimBioGreen",
        (width * 0.34, -height * 0.95, span * 0.42),
        (56, 16, 0),
        width * 0.9,
        height * 0.6,
        42.0 * (span / 10.0) ** 2,
        (0.35, 1.0, 0.22),
    )
    # Overhead fill for anodized purple grain readability
    add_area(
        "FillTop",
        (0.0, 0.0, span * 1.1),
        (0, 0, 0),
        width * 1.3,
        height * 1.3,
        26.0 * (span / 10.0) ** 2,
        (0.84, 0.78, 0.98),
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


def make_anodized_armor(name: str, base_rgb, metallic: float = 0.84, roughness: float = 0.30, bump_strength: float = 0.03):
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
        bsdf.inputs["Coat Weight"].default_value = 0.22
        bsdf.inputs["Coat Roughness"].default_value = 0.18

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.5, 44.0, 1.0)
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


def make_emissive_acrylic(name: str, base_rgb, emit_rgb, emit_strength: float = 0.65, roughness: float = 0.18):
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
        bsdf.inputs["Coat Weight"].default_value = 0.58
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emit_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_beveled_plate(name: str, width: float, height: float, depth: float, chamfer: float, bevel_w: float, loc=(0.0, 0.0, 0.0), mat=None, segments: int = 3):
    hw, hh = width / 2.0, height / 2.0
    c = min(chamfer, hw * 0.45, hh * 0.45)
    if c > 0.0001:
        pts = [
            (-hw + c, -hh), (hw - c, -hh), (hw, -hh + c), (hw, hh - c),
            (hw - c, hh), (-hw + c, hh), (-hw, hh - c), (-hw, -hh + c),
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
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel_w, segments=segments, profile=0.55, affect="EDGES", clamp_overlap=True)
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
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel_w, segments=segments, profile=0.55, affect="EDGES", clamp_overlap=True)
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
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=radius, depth=0.028, location=(x, y, z))
    ring = bpy.context.active_object
    ring.name = name + "_ring"
    ring.data.materials.append(mat_ring)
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


def render_eva01_rail() -> None:
    clear_scene()
    W, H = 16.0, 0.92
    setup_ortho_camera(W, H, 1600, 92)
    setup_world_and_lights(W, H)

    m_bed = make_anodized_armor("Bed", (0.022, 0.014, 0.036), metallic=0.70, roughness=0.44, bump_strength=0.02)
    m_purple = make_anodized_armor("EvaPurple", (0.115, 0.052, 0.225), metallic=0.86, roughness=0.28, bump_strength=0.03)
    m_purple_dark = make_anodized_armor("EvaPurpleDark", (0.075, 0.038, 0.148), metallic=0.84, roughness=0.32, bump_strength=0.03)
    m_bolt = make_anodized_armor("Bolt", (0.36, 0.34, 0.42), metallic=0.92, roughness=0.22, bump_strength=0.01)
    m_well = make_anodized_armor("Well", (0.012, 0.009, 0.018), metallic=0.4, roughness=0.6, bump_strength=0.0)
    # Unit-01 bio-green + shoulder restraint orange
    m_green = make_emissive_acrylic("BioGreen", (0.12, 0.86, 0.04), (0.16, 0.96, 0.05), emit_strength=0.78)
    m_orange = make_emissive_acrylic("RestraintOrange", (0.94, 0.18, 0.008), (1.0, 0.22, 0.01), emit_strength=0.68)

    add_beveled_plate("RailBed", W - 0.02, H - 0.02, 0.08, chamfer=0.06, bevel_w=0.014, loc=(0, 0, 0.0), mat=m_bed)

    left_pts = [
        (-W / 2 + 0.06, -H / 2 + 0.06),
        (-0.08, -H / 2 + 0.06),
        (-0.60, H / 2 - 0.06),
        (-W / 2 + 0.06, H / 2 - 0.06),
    ]
    add_polygon_plate("LeftArmor", left_pts, depth=0.14, bevel_w=0.028, z0=0.06, mat=m_purple_dark, segments=3)

    right_pts = [
        (0.10, -H / 2 + 0.06),
        (W / 2 - 0.06, -H / 2 + 0.06),
        (W / 2 - 0.06, H / 2 - 0.06),
        (-0.42, H / 2 - 0.06),
    ]
    add_polygon_plate("RightArmor", right_pts, depth=0.14, bevel_w=0.028, z0=0.06, mat=m_purple, segments=3)

    # Signature EVA-01 angled stripes (bio-green + bio-green thin + restraint orange)
    add_angled_stripe("EvaGreen1", -1.42, 0.0, 0.24, H - 0.15, 0.26, 0.194, m_green)
    add_angled_stripe("EvaOrange", -1.06, 0.0, 0.14, H - 0.15, 0.26, 0.194, m_orange)
    add_angled_stripe("EvaGreen2", -0.80, 0.0, 0.10, H - 0.15, 0.26, 0.194, m_green)

    # Cooling louvres + bio-green sync bar
    for i in range(9):
        vx = 0.42 + i * 0.115
        add_beveled_plate(f"Vent_{i}", 0.048, 0.38, 0.022, chamfer=0.008, bevel_w=0.006, loc=(vx, 0.0, 0.192), mat=m_well, segments=2)

    add_beveled_plate("SyncLed", 1.05, 0.045, 0.018, chamfer=0.01, bevel_w=0.004, loc=(0.88, -H / 2 + 0.13, 0.194), mat=m_green, segments=2)

    for idx, bx in enumerate((-W / 2 + 0.24, -1.96, 0.10, W / 2 - 0.24)):
        add_hex_bolt(f"Bolt_{idx}", bx, 0.0, 0.194, 0.065, m_bolt, m_well)

    out_path = OUT_DIR / "eva01-rail.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def render_eva01_key(filename: str, kind: str, res_x: int = 360, res_y: int = 80) -> None:
    clear_scene()
    W, H = res_x / 100.0, res_y / 100.0
    setup_ortho_camera(W, H, res_x, res_y)
    setup_world_and_lights(W, H)

    m_bezel = make_anodized_armor("Bezel", (0.032, 0.018, 0.055), metallic=0.78, roughness=0.38, bump_strength=0.02)
    if kind == "green":
        m_cap = make_emissive_acrylic("CapGreen", (0.10, 0.78, 0.04), (0.14, 0.88, 0.05), emit_strength=0.68, roughness=0.20)
        m_slash = make_anodized_armor("SlashDark", (0.02, 0.05, 0.02), metallic=0.5, roughness=0.4, bump_strength=0.01)
    elif kind == "crimson":
        m_cap = make_emissive_acrylic("CapCrimson", (0.76, 0.022, 0.045), (0.88, 0.030, 0.060), emit_strength=0.62, roughness=0.20)
        m_slash = make_anodized_armor("SlashDark", (0.06, 0.01, 0.02), metallic=0.5, roughness=0.4, bump_strength=0.01)
    else:
        m_cap = make_anodized_armor("CapPurple", (0.105, 0.055, 0.195), metallic=0.82, roughness=0.30, bump_strength=0.028)
        m_slash = None

    add_beveled_plate("KeyBezel", W - 0.02, H - 0.02, 0.10, chamfer=0.11, bevel_w=0.022, loc=(0, 0, 0.0), mat=m_bezel)
    add_beveled_plate("KeyCap", W - 0.12, H - 0.12, 0.18, chamfer=0.09, bevel_w=0.042, loc=(0, 0, 0.06), mat=m_cap, segments=4)

    if m_slash is not None:
        for side in (-1.0, 1.0):
            x_base = side * (W / 2.0 - 0.28)
            add_angled_stripe(f"GripA_{side}", x_base, 0.0, 0.038, H * 0.42, 0.055, 0.236, m_slash)
            add_angled_stripe(f"GripB_{side}", x_base - side * 0.085, 0.0, 0.038, H * 0.42, 0.055, 0.236, m_slash)

    out_path = OUT_DIR / filename
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def render_eva01_bar() -> None:
    clear_scene()
    W, H = 16.0, 1.04
    setup_ortho_camera(W, H, 1600, 104)
    setup_world_and_lights(W, H)

    m_bed = make_anodized_armor("BarBed", (0.020, 0.013, 0.032), metallic=0.72, roughness=0.44, bump_strength=0.02)
    m_plate = make_anodized_armor("BarPlate", (0.082, 0.042, 0.155), metallic=0.84, roughness=0.33, bump_strength=0.03)
    m_bolt = make_anodized_armor("BarBolt", (0.34, 0.32, 0.40), metallic=0.90, roughness=0.24, bump_strength=0.01)
    m_well = make_anodized_armor("BarWell", (0.012, 0.009, 0.018), metallic=0.4, roughness=0.6, bump_strength=0.0)
    m_green = make_emissive_acrylic("BarGreen", (0.12, 0.86, 0.04), (0.16, 0.96, 0.05), emit_strength=0.74)

    add_beveled_plate("BarOuter", W - 0.02, H - 0.02, 0.08, chamfer=0.10, bevel_w=0.018, loc=(0, 0, 0.0), mat=m_bed)
    add_beveled_plate("BarInner", W - 0.14, H - 0.14, 0.14, chamfer=0.08, bevel_w=0.028, loc=(0, 0, 0.05), mat=m_plate, segments=3)

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            add_hex_bolt(f"BarBolt_{sx}_{sy}", sx * (W / 2 - 0.24), sy * (H / 2 - 0.22), 0.184, 0.052, m_bolt, m_well)

    add_beveled_plate("BarLed", 0.90, 0.038, 0.015, chamfer=0.008, bevel_w=0.003, loc=(W / 2 - 1.15, -H / 2 + 0.14, 0.186), mat=m_green)

    out_path = OUT_DIR / "eva01-bar.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def main() -> None:
    render_eva01_rail()
    render_eva01_key("eva01-key-green.png", "green", 360, 80)
    render_eva01_key("eva01-key-crimson.png", "crimson", 360, 80)
    render_eva01_key("eva01-key-purple.png", "purple", 320, 76)
    render_eva01_bar()
    print("ALL_EVA01_3D_ASSETS_DONE")


if __name__ == "__main__":
    main()
