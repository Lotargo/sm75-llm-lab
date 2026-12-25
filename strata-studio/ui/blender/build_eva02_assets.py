"""Procedural Blender 5.2 Cycles orthographic renderer for Strata Studio EVA-02 3D UI armor assets.

Canon Evangelion Unit-02 palette (EV-06 Scarlet Red #D8262E, EV-08 Mandarin Orange #F78A18,
Stark White #F5F7FA, Optical Emerald-Teal #1CE8B5, Cool Dark Gunmetal #151822).
Distinct aerodynamic geometry: V-cowl scarlet center fairing, horizontal intake gills,
quad-optic emerald-teal LED pips, white + orange production chevrons, and arrowhead switch notches.

Run headless:
    "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" --background --python ui/blender/build_eva02_assets.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "ui" / "assets" / "eva02"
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
    world = bpy.data.worlds.new("Eva02CanonWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.016, 0.020, 0.028, 1.0)
        bg.inputs["Strength"].default_value = 0.72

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
    # Clean neutral white studio key so canon EV-06 Red, EV-08 Orange, and Stark White stay true
    add_area(
        "KeyTopRight",
        (width * 0.25, height * 0.88, span * 0.68),
        (-46, 12, 0),
        width * 1.15,
        height * 0.9,
        140.0 * (span / 10.0) ** 2,
        (0.98, 0.99, 1.0),
    )
    # Cool steel-teal rim bounce bottom-left
    add_area(
        "RimCool",
        (-width * 0.34, -height * 0.95, span * 0.44),
        (54, -14, 0),
        width * 0.9,
        height * 0.6,
        30.0 * (span / 10.0) ** 2,
        (0.72, 0.96, 1.0),
    )
    add_area(
        "FillTop",
        (0.0, 0.0, span * 1.1),
        (0, 0, 0),
        width * 1.3,
        height * 1.3,
        28.0 * (span / 10.0) ** 2,
        (0.94, 0.96, 1.0),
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


def make_armor_mat(
    name: str,
    base_rgb,
    metallic: float = 0.28,
    roughness: float = 0.28,
    bump_strength: float = 0.020,
    coat: float = 0.48,
):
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
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.14

    if bump_strength > 0.001:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (1.6, 46.0, 1.0)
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
        bsdf.inputs["Coat Weight"].default_value = 0.60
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


def add_rivet(name: str, x: float, y: float, z: float, radius: float, mat_ring, mat_well):
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=radius, depth=0.026, location=(x, y, z))
    ring = bpy.context.active_object
    ring.name = name + "_ring"
    ring.data.materials.append(mat_ring)
    add_beveled_plate(
        name + "_slot",
        radius * 1.15,
        radius * 0.28,
        0.018,
        chamfer=0.004,
        bevel_w=0.003,
        loc=(x, y, z + 0.010),
        mat=mat_well,
        segments=1,
    )


def add_chevron(name: str, cx: float, cy: float, w: float, h: float, dir_sign: float, z: float, mat):
    """Add an aerodynamic '>' or '<' chevron polygon."""
    hw, hh = w / 2.0, h / 2.0
    tip = dir_sign * (hh * 0.72)
    pts = [
        (cx - hw, cy - hh),
        (cx + hw, cy - hh),
        (cx + hw + tip, cy),
        (cx + hw, cy + hh),
        (cx - hw, cy + hh),
        (cx - hw + tip, cy),
    ]
    return add_polygon_plate(name, pts, depth=0.018, bevel_w=0.004, z0=z, mat=mat, segments=2)


def render_eva02_rail() -> None:
    clear_scene()
    W, H = 16.0, 0.92
    setup_ortho_camera(W, H, 1600, 92)
    setup_world_and_lights(W, H)

    # Canon EV-06 Red, EV-08 Orange, Stark White, Optical Emerald-Teal, Cool Gunmetal
    m_bed = make_armor_mat("BedRedTrim", (0.48, 0.015, 0.022), metallic=0.30, roughness=0.30, bump_strength=0.015)
    m_wing_gun = make_armor_mat("GunmetalWing", (0.020, 0.025, 0.036), metallic=0.82, roughness=0.30, bump_strength=0.026, coat=0.25)
    m_eva_red = make_armor_mat("CanonEvaRed", (0.76, 0.020, 0.028), metallic=0.14, roughness=0.26, bump_strength=0.014, coat=0.58)
    m_eva_orange = make_emissive_acrylic("CanonEvaOrange", (0.94, 0.25, 0.008), (0.98, 0.28, 0.010), emit_strength=0.55)
    m_eva_white = make_armor_mat("CanonEvaWhite", (0.88, 0.91, 0.95), metallic=0.14, roughness=0.24, bump_strength=0.008, coat=0.45)
    m_rivet = make_armor_mat("RivetSteel", (0.62, 0.66, 0.72), metallic=0.90, roughness=0.22, bump_strength=0.01, coat=0.15)
    m_well = make_armor_mat("Well", (0.008, 0.010, 0.014), metallic=0.40, roughness=0.60, bump_strength=0.0, coat=0.0)
    m_optic_teal = make_emissive_acrylic("CanonOpticTeal", (0.02, 0.82, 0.56), (0.04, 0.95, 0.66), emit_strength=0.80)

    # Outer scarlet-red perimeter rail bed (gives crisp canon EV-06 red frame edge!)
    add_beveled_plate("RailBed", W - 0.02, H - 0.02, 0.08, chamfer=0.06, bevel_w=0.014, loc=(0, 0, 0.0), mat=m_bed)

    # Left Wing (dark gunmetal steel with crisp top scarlet armor stripe)
    left_pts = [
        (-W / 2 + 0.06, -H / 2 + 0.06),
        (-1.45, -H / 2 + 0.06),
        (-1.05, H / 2 - 0.06),
        (-W / 2 + 0.06, H / 2 - 0.06),
    ]
    add_polygon_plate("LeftWing", left_pts, depth=0.14, bevel_w=0.026, z0=0.06, mat=m_wing_gun, segments=3)

    # Center Aerodynamic V-Cowl in VIVID CANON EV-06 SCARLET RED!
    cowl_pts = [
        (-1.30, -H / 2 + 0.06),
        (1.06, -H / 2 + 0.06),
        (0.66, H / 2 - 0.06),
        (-0.90, H / 2 - 0.06),
    ]
    add_polygon_plate("CenterCowl", cowl_pts, depth=0.16, bevel_w=0.026, z0=0.06, mat=m_eva_red, segments=3)

    # Right Wing (cool dark gunmetal steel)
    right_pts = [
        (1.22, -H / 2 + 0.06),
        (W / 2 - 0.06, -H / 2 + 0.06),
        (W / 2 - 0.06, H / 2 - 0.06),
        (0.82, H / 2 - 0.06),
    ]
    add_polygon_plate("RightWing", right_pts, depth=0.14, bevel_w=0.026, z0=0.06, mat=m_wing_gun, segments=3)

    # Stark White + EV-08 Mandarin Orange production chevrons inside the scarlet center cowl
    add_chevron("ChevWhite", -0.82, 0.0, 0.13, H - 0.22, 1.0, 0.214, m_eva_white)
    add_chevron("ChevOrange", -0.58, 0.0, 0.15, H - 0.22, 1.0, 0.214, m_eva_orange)

    # FOUR glowing CANON EMERALD-TEAL optical pips (Unit-02's iconic 4 green sensor eyes!)
    for rx, ry in ((-0.16, 0.12), (0.14, 0.12), (-0.16, -0.12), (0.14, -0.12)):
        add_beveled_plate(f"QuadPodWell_{rx}_{ry}", 0.22, 0.14, 0.016, chamfer=0.03, bevel_w=0.004, loc=(rx, ry, 0.212), mat=m_well, segments=2)
        add_beveled_plate(f"QuadPip_{rx}_{ry}", 0.15, 0.075, 0.018, chamfer=0.02, bevel_w=0.004, loc=(rx, ry, 0.218), mat=m_optic_teal, segments=2)

    # Horizontal recessed intake gills on the right wing
    for row_i, gy in enumerate((-0.18, 0.0, 0.18)):
        add_beveled_plate(f"Gill_{row_i}", 0.56, 0.062, 0.020, chamfer=0.012, bevel_w=0.005, loc=(1.55, gy, 0.194), mat=m_well, segments=2)

    # Slim EV-08 orange + white production trim accent under the gills
    add_beveled_plate("TrimOrange", 0.56, 0.042, 0.016, chamfer=0.01, bevel_w=0.003, loc=(1.55, -H / 2 + 0.12, 0.194), mat=m_eva_orange, segments=2)

    # Flush aerospace steel slot rivets (raise cowl rivet to sit flush on CenterCowl top)
    for idx, (bx, bz) in enumerate(((-W / 2 + 0.24, 0.198), (-1.62, 0.198), (0.58, 0.214), (W / 2 - 0.24, 0.198))):
        add_rivet(f"Rivet_{idx}", bx, 0.0, bz, 0.060, m_rivet, m_well)

    out_path = OUT_DIR / "eva02-rail.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def render_eva02_key(filename: str, kind: str, res_x: int = 360, res_y: int = 80) -> None:
    clear_scene()
    W, H = res_x / 100.0, res_y / 100.0
    setup_ortho_camera(W, H, res_x, res_y)
    setup_world_and_lights(W, H)

    if kind == "amber":
        # Canon EV-08 Mandarin Orange primary CTA switch with scarlet bevel frame!
        m_bezel = make_armor_mat("BezelRed", (0.52, 0.015, 0.022), metallic=0.35, roughness=0.32, bump_strength=0.015)
        m_cap = make_emissive_acrylic("CapOrange", (0.94, 0.25, 0.008), (0.98, 0.27, 0.008), emit_strength=0.66, roughness=0.20)
        m_notch = make_armor_mat("NotchDark", (0.018, 0.020, 0.026), metallic=0.6, roughness=0.35, bump_strength=0.01)
    elif kind == "crimson":
        # Canon EV-06 Scarlet Red stop switch with dark gunmetal bezel & crisp white notches!
        m_bezel = make_armor_mat("BezelGun", (0.024, 0.028, 0.038), metallic=0.80, roughness=0.32, bump_strength=0.015)
        m_cap = make_emissive_acrylic("CapScarlet", (0.76, 0.020, 0.028), (0.86, 0.024, 0.032), emit_strength=0.64, roughness=0.20)
        m_notch = make_armor_mat("NotchWhite", (0.90, 0.92, 0.96), metallic=0.15, roughness=0.25, bump_strength=0.008)
    else:
        # Cool dark gunmetal aluminum secondary keycap framed in vivid EV-06 Scarlet Red bezel!
        m_bezel = make_armor_mat("BezelScarlet", (0.50, 0.016, 0.022), metallic=0.36, roughness=0.30, bump_strength=0.015)
        m_cap = make_armor_mat("CapGunmetal", (0.036, 0.043, 0.058), metallic=0.82, roughness=0.28, bump_strength=0.022, coat=0.25)
        m_notch = None

    add_beveled_plate("KeyBezel", W - 0.02, H - 0.02, 0.10, chamfer=0.11, bevel_w=0.022, loc=(0, 0, 0.0), mat=m_bezel)
    add_beveled_plate("KeyCap", W - 0.12, H - 0.12, 0.18, chamfer=0.09, bevel_w=0.042, loc=(0, 0, 0.06), mat=m_cap, segments=4)

    if m_notch is not None:
        add_chevron("ChevL", -W / 2.0 + 0.30, 0.0, 0.065, H * 0.44, 1.0, 0.236, m_notch)
        add_chevron("ChevR", W / 2.0 - 0.30, 0.0, 0.065, H * 0.44, -1.0, 0.236, m_notch)

    out_path = OUT_DIR / filename
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def render_eva02_bar() -> None:
    clear_scene()
    W, H = 16.0, 1.04
    setup_ortho_camera(W, H, 1600, 104)
    setup_world_and_lights(W, H)

    # Outer EV-06 Scarlet Red chassis lip framing a sleek dark gunmetal deck plate!
    m_bed = make_armor_mat("BarScarletRim", (0.48, 0.016, 0.022), metallic=0.32, roughness=0.30, bump_strength=0.015)
    m_plate = make_armor_mat("BarGunmetal", (0.022, 0.026, 0.036), metallic=0.80, roughness=0.30, bump_strength=0.024, coat=0.24)
    m_rivet = make_armor_mat("BarRivet", (0.62, 0.66, 0.72), metallic=0.90, roughness=0.22, bump_strength=0.01, coat=0.15)
    m_well = make_armor_mat("BarWell", (0.008, 0.010, 0.014), metallic=0.40, roughness=0.60, bump_strength=0.0, coat=0.0)
    m_orange = make_emissive_acrylic("BarOrange", (0.94, 0.25, 0.008), (0.98, 0.28, 0.010), emit_strength=0.64)
    m_white = make_armor_mat("BarWhite", (0.88, 0.91, 0.95), metallic=0.14, roughness=0.24, bump_strength=0.008, coat=0.45)
    m_teal = make_emissive_acrylic("BarTeal", (0.02, 0.82, 0.56), (0.04, 0.95, 0.66), emit_strength=0.78)

    add_beveled_plate("BarOuter", W - 0.02, H - 0.02, 0.08, chamfer=0.10, bevel_w=0.018, loc=(0, 0, 0.0), mat=m_bed)
    add_beveled_plate("BarInner", W - 0.14, H - 0.14, 0.14, chamfer=0.08, bevel_w=0.028, loc=(0, 0, 0.05), mat=m_plate, segments=3)

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            add_rivet(f"BarRivet_{sx}_{sy}", sx * (W / 2 - 0.24), sy * (H / 2 - 0.22), 0.184, 0.050, m_rivet, m_well)

    # Canon tri-color Unit-02 telemetry slits bottom-right: Stark White + EV-08 Orange + Optical Teal
    add_beveled_plate("BarWhiteSlit", 0.30, 0.036, 0.015, chamfer=0.008, bevel_w=0.003, loc=(W / 2 - 1.72, -H / 2 + 0.14, 0.186), mat=m_white)
    add_beveled_plate("BarOrangeSlit", 0.54, 0.036, 0.015, chamfer=0.008, bevel_w=0.003, loc=(W / 2 - 1.22, -H / 2 + 0.14, 0.186), mat=m_orange)
    add_beveled_plate("BarTealSlit", 0.22, 0.036, 0.015, chamfer=0.008, bevel_w=0.003, loc=(W / 2 - 0.76, -H / 2 + 0.14, 0.186), mat=m_teal)

    out_path = OUT_DIR / "eva02-bar.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print("RENDERED:", out_path)


def main() -> None:
    render_eva02_rail()
    render_eva02_key("eva02-key-amber.png", "amber", 360, 80)
    render_eva02_key("eva02-key-crimson.png", "crimson", 360, 80)
    render_eva02_key("eva02-key-redmetal.png", "redmetal", 320, 76)
    render_eva02_bar()
    print("ALL_EVA02_CANON_3D_ASSETS_DONE")


if __name__ == "__main__":
    main()
