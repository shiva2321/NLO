"""Generate 4 brand-new unseen Wavefront .obj/.mtl external test scenes for exp_039b_external_2k_gen.

Pure Python geometry generator (no GPU, zero tuning):
  1. FireMirrorsRoom     - Sealed stone/oak room lit solely by multi-layer fireplace embers/flames
                           surrounded by 5 randomly oriented angled mirrors (no sun/sky leak).
  2. ThinWallLanternLab  - Two rooms separated by a 6 cm thin limestone wall with a narrow doorway
                           & transom; bright warm tungsten left room vs dark cool slate right room.
  3. AtelierStillLife    - Curved studio cyclorama with bronze sphere, satin copper torus, chrome
                           faceted gem, matte plaster cube, cobalt prism, emerald cylinder.
  4. LatticePavilion     - Sunlit gallery with 18 thin overhead louvers, fluted columns, recessed
                           dark obsidian reflection pool, carved side screens, tilted brass ring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "benchmarks" / "external_exp039b"

Vec3 = Tuple[float, float, float]


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> Vec3:
    l = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-12 else (0.0, 1.0, 0.0)


def rot_xyz(p: Vec3, rx: float, ry: float, rz: float) -> Vec3:
    x, y, z = p
    cx, sx = math.cos(rx), math.sin(rx)
    y, z = y * cx - z * sx, y * sx + z * cx
    cy, sy = math.cos(ry), math.sin(ry)
    x, z = x * cy + z * sy, -x * sy + z * cy
    cz, sz = math.cos(rz), math.sin(rz)
    x, y = x * cz - y * sz, x * sz + y * cz
    return (x, y, z)


class ObjBuilder:
    def __init__(self, mtl_name: str) -> None:
        self.mtl_name = mtl_name
        self.verts: List[Vec3] = []
        self.norms: List[Vec3] = []
        self.uvs: List[Tuple[float, float]] = []
        self.faces: List[Tuple[str, List[Tuple[int, int, int]]]] = []
        self.cur_mat = "default"
        self.materials: List[str] = []

    def add_mat(
        self,
        name: str,
        kd: Vec3,
        ks: Vec3 = (0.04, 0.04, 0.04),
        pr: float = 0.65,
        pm: float = 0.0,
        ke: Vec3 = (0.0, 0.0, 0.0),
        map_kd: Optional[str] = None,
    ) -> None:
        lines = [
            f"newmtl {name}",
            f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}",
            f"Ks {ks[0]:.4f} {ks[1]:.4f} {ks[2]:.4f}",
            f"Pr {pr:.4f}",
            f"Pm {pm:.4f}",
            f"Ke {ke[0]:.4f} {ke[1]:.4f} {ke[2]:.4f}",
        ]
        if map_kd:
            lines.append(f"map_Kd {map_kd}")
        self.materials.append("\n".join(lines) + "\n")

    def use_mat(self, name: str) -> None:
        self.cur_mat = name

    def add_quad(self, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, n: Optional[Vec3] = None, uv_scale: float = 1.0) -> None:
        if n is None:
            n = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
        else:
            n = v_norm(n)
        u_len = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3))) * uv_scale
        v_len = math.sqrt(sum((p3[i] - p0[i]) ** 2 for i in range(3))) * uv_scale
        b = len(self.verts) + 1
        nb = len(self.norms) + 1
        tb = len(self.uvs) + 1
        self.verts.extend([p0, p1, p2, p3])
        self.norms.append(n)
        self.uvs.extend([(0.0, 0.0), (u_len, 0.0), (u_len, v_len), (0.0, v_len)])
        self.faces.append((self.cur_mat, [(b, tb, nb), (b + 1, tb + 1, nb), (b + 2, tb + 2, nb)]))
        self.faces.append((self.cur_mat, [(b, tb, nb), (b + 2, tb + 2, nb), (b + 3, tb + 3, nb)]))

    def add_tri(self, p0: Vec3, p1: Vec3, p2: Vec3, n: Optional[Vec3] = None) -> None:
        if n is None:
            n = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
        b = len(self.verts) + 1
        nb = len(self.norms) + 1
        tb = len(self.uvs) + 1
        self.verts.extend([p0, p1, p2])
        self.norms.append(v_norm(n))
        self.uvs.extend([(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)])
        self.faces.append((self.cur_mat, [(b, tb, nb), (b + 1, tb + 1, nb), (b + 2, tb + 2, nb)]))

    def add_box(
        self,
        center: Vec3,
        size: Vec3,
        rx: float = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
        uv_scale: float = 0.5,
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        raw_faces = [
            ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (0, 0, 1)),
            ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (0, 0, -1)),
            ((hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (1, 0, 0)),
            ((-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-1, 0, 0)),
            ((-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz), (0, 1, 0)),
            ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (0, -1, 0)),
        ]
        for q0, q1, q2, q3, n in raw_faces:
            pts = [v_add(center, rot_xyz(p, rx, ry, rz)) for p in (q0, q1, q2, q3)]
            rn = rot_xyz(n, rx, ry, rz)
            self.add_quad(pts[0], pts[1], pts[2], pts[3], rn, uv_scale=uv_scale)

    def add_inward_room(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, uv_scale: float = 0.4) -> None:
        # Floor (+Y), Ceiling (-Y), Back z0 (+Z), Front z1 (-Z), Left x0 (+X), Right x1 (-X)
        self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0), (0, 1, 0), uv_scale)
        self.add_quad((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (0, -1, 0), uv_scale)
        self.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (0, 0, 1), uv_scale)
        self.add_quad((x1, y0, z1), (x0, y0, z1), (x0, y1, z1), (x1, y1, z1), (0, 0, -1), uv_scale)
        self.add_quad((x0, y0, z1), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (1, 0, 0), uv_scale)
        self.add_quad((x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0), (-1, 0, 0), uv_scale)

    def add_framed_mirror(self, center: Vec3, width: float, height: float, rx: float, ry: float, rz: float, mat_frame: str, mat_mir: str) -> None:
        thick = 0.05
        border = 0.07
        self.use_mat(mat_frame)
        self.add_box(center, (width + 2 * border, height + 2 * border, thick), rx, ry, rz)
        # Mirror pane sits cleanly in front of frame (+Z local)
        zoff = thick * 0.5 + 0.008
        hw, hh = width * 0.5, height * 0.5
        self.use_mat(mat_mir)
        pts = [v_add(center, rot_xyz(p, rx, ry, rz)) for p in ((-hw, -hh, zoff), (hw, -hh, zoff), (hw, hh, zoff), (-hw, hh, zoff))]
        self.add_quad(pts[0], pts[1], pts[2], pts[3], rot_xyz((0, 0, 1), rx, ry, rz), uv_scale=1.0)

    def add_sphere(self, center: Vec3, radius: float, segs: int = 32, rings: int = 18) -> None:
        nb = len(self.norms) + 1
        vb = len(self.verts) + 1
        tb = len(self.uvs) + 1
        for r in range(rings + 1):
            phi = math.pi * r / rings
            sp, cp = math.sin(phi), math.cos(phi)
            for s in range(segs + 1):
                th = 2.0 * math.pi * s / segs
                nx, ny, nz = sp * math.cos(th), cp, sp * math.sin(th)
                self.norms.append((nx, ny, nz))
                self.verts.append((center[0] + radius * nx, center[1] + radius * ny, center[2] + radius * nz))
                self.uvs.append((s / segs, r / rings))
        stride = segs + 1
        for r in range(rings):
            for s in range(segs):
                i0 = r * stride + s
                i1 = i0 + 1
                i2 = i0 + stride + 1
                i3 = i0 + stride
                if r > 0:
                    self.faces.append((self.cur_mat, [(vb + i0, tb + i0, nb + i0), (vb + i1, tb + i1, nb + i1), (vb + i2, tb + i2, nb + i2)]))
                if r < rings - 1:
                    self.faces.append((self.cur_mat, [(vb + i0, tb + i0, nb + i0), (vb + i2, tb + i2, nb + i2), (vb + i3, tb + i3, nb + i3)]))

    def add_cylinder(self, base: Vec3, radius: float, height: float, segs: int = 24, fluted: float = 0.0, flutes: int = 12) -> None:
        for s in range(segs):
            t0 = 2.0 * math.pi * s / segs
            t1 = 2.0 * math.pi * (s + 1) / segs
            r0 = radius * (1.0 - fluted * (0.5 - 0.5 * math.cos(flutes * t0)))
            r1 = radius * (1.0 - fluted * (0.5 - 0.5 * math.cos(flutes * t1)))
            p0 = (base[0] + r0 * math.cos(t0), base[1], base[2] + r0 * math.sin(t0))
            p1 = (base[0] + r1 * math.cos(t1), base[1], base[2] + r1 * math.sin(t1))
            p2 = (p1[0], base[1] + height, p1[2])
            p3 = (p0[0], base[1] + height, p0[2])
            self.add_quad(p0, p1, p2, p3, uv_scale=1.0)
            self.add_tri((base[0], base[1] + height, base[2]), p3, p2, (0, 1, 0))
            self.add_tri((base[0], base[1], base[2]), p1, p0, (0, -1, 0))

    def add_torus(self, center: Vec3, major: float, minor: float, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0, u_segs: int = 44, v_segs: int = 20) -> None:
        vb = len(self.verts) + 1
        nb = len(self.norms) + 1
        tb = len(self.uvs) + 1
        for i in range(u_segs + 1):
            u = 2.0 * math.pi * i / u_segs
            cu, su = math.cos(u), math.sin(u)
            for j in range(v_segs + 1):
                v = 2.0 * math.pi * j / v_segs
                cv, sv = math.cos(v), math.sin(v)
                px = (major + minor * cv) * cu
                py = minor * sv
                pz = (major + minor * cv) * su
                nx, ny, nz = cv * cu, sv, cv * su
                self.verts.append(v_add(center, rot_xyz((px, py, pz), rx, ry, rz)))
                self.norms.append(v_norm(rot_xyz((nx, ny, nz), rx, ry, rz)))
                self.uvs.append((i / u_segs * 4.0, j / v_segs * 2.0))
        stride = v_segs + 1
        for i in range(u_segs):
            for j in range(v_segs):
                i0 = i * stride + j
                i1 = i0 + stride
                i2 = i1 + 1
                i3 = i0 + 1
                self.faces.append((self.cur_mat, [(vb + i0, tb + i0, nb + i0), (vb + i1, tb + i1, nb + i1), (vb + i2, tb + i2, nb + i2)]))
                self.faces.append((self.cur_mat, [(vb + i0, tb + i0, nb + i0), (vb + i2, tb + i2, nb + i2), (vb + i3, tb + i3, nb + i3)]))

    def save(self, obj_path: Path) -> int:
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        mtl_path = obj_path.with_name(self.mtl_name)
        mtl_path.write_text("\n".join(self.materials), encoding="utf-8")
        out = [f"mtllib {self.mtl_name}\n"]
        for v in self.verts:
            out.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for t in self.uvs:
            out.append(f"vt {t[0]:.4f} {t[1]:.4f}\n")
        for n in self.norms:
            out.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
        last_mat = None
        for mat, tri in self.faces:
            if mat != last_mat:
                out.append(f"usemtl {mat}\n")
                last_mat = mat
            out.append(
                f"f {tri[0][0]}/{tri[0][1]}/{tri[0][2]} {tri[1][0]}/{tri[1][1]}/{tri[1][2]} {tri[2][0]}/{tri[2][1]}/{tri[2][2]}\n"
            )
        obj_path.write_text("".join(out), encoding="utf-8")
        return len(self.faces)


def build_fire_mirrors_room() -> dict:
    b = ObjBuilder("closed_fire_mirrors.mtl")
    b.add_mat("oak_floor", (0.34, 0.23, 0.14), (0.08, 0.08, 0.08), pr=0.28, map_kd="oak_planks.png")
    b.add_mat("stone_wall", (0.42, 0.39, 0.36), (0.04, 0.04, 0.04), pr=0.82, map_kd="limestone_wall.png")
    b.add_mat("brick_hearth", (0.48, 0.21, 0.14), (0.04, 0.04, 0.04), pr=0.85, map_kd="terracotta_brick.png")
    b.add_mat("dark_wood", (0.16, 0.10, 0.06), (0.06, 0.06, 0.06), pr=0.45, map_kd="oak_planks.png")
    b.add_mat("brass", (0.88, 0.68, 0.30), (0.94, 0.74, 0.36), pr=0.18, pm=1.0, map_kd="brass_metal.png")
    b.add_mat("mirror", (0.96, 0.96, 0.97), (0.97, 0.97, 0.98), pr=0.035, pm=1.0)
    b.add_mat("mirror_warm", (0.97, 0.90, 0.78), (0.96, 0.88, 0.72), pr=0.04, pm=1.0)
    b.add_mat("charred_log", (0.07, 0.04, 0.03), (0.03, 0.03, 0.03), pr=0.92)
    b.add_mat("ember_red", (0.8, 0.15, 0.02), pr=0.9, ke=(22.0, 4.0, 0.5))
    b.add_mat("fire_amber", (1.0, 0.45, 0.08), pr=0.9, ke=(38.0, 14.0, 2.0))
    b.add_mat("fire_core", (1.0, 0.85, 0.38), pr=0.9, ke=(55.0, 34.0, 9.5))

    # Sealed cabin room (7m x 3.6m x 7m) — zero exterior opening!
    b.use_mat("oak_floor")
    b.add_quad((-3.5, 0, 3.5), (3.5, 0, 3.5), (3.5, 0, -3.5), (-3.5, 0, -3.5), (0, 1, 0), uv_scale=0.5)
    b.use_mat("dark_wood")
    b.add_quad((-3.5, 3.6, -3.5), (3.5, 3.6, -3.5), (3.5, 3.6, 3.5), (-3.5, 3.6, 3.5), (0, -1, 0), uv_scale=0.5)
    b.use_mat("stone_wall")
    b.add_quad((-3.5, 0, -3.5), (3.5, 0, -3.5), (3.5, 3.6, -3.5), (-3.5, 3.6, -3.5), (0, 0, 1), uv_scale=0.45)
    b.add_quad((3.5, 0, 3.5), (-3.5, 0, 3.5), (-3.5, 3.6, 3.5), (3.5, 3.6, 3.5), (0, 0, -1), uv_scale=0.45)
    b.add_quad((-3.5, 0, 3.5), (-3.5, 0, -3.5), (-3.5, 3.6, -3.5), (-3.5, 3.6, 3.5), (1, 0, 0), uv_scale=0.45)
    b.add_quad((3.5, 0, -3.5), (3.5, 0, 3.5), (3.5, 3.6, 3.5), (3.5, 3.6, -3.5), (-1, 0, 0), uv_scale=0.45)

    # Brick fireplace on back wall (-Z)
    b.use_mat("brick_hearth")
    b.add_box((0.0, 0.08, -2.85), (2.5, 0.16, 1.3))
    b.add_box((-0.95, 0.72, -2.95), (0.55, 1.25, 1.0))
    b.add_box((0.95, 0.72, -2.95), (0.55, 1.25, 1.0))
    b.add_box((0.0, 2.42, -3.05), (2.25, 2.35, 0.85))
    b.add_box((0.0, 0.72, -3.38), (1.45, 1.25, 0.22))
    b.use_mat("dark_wood")
    b.add_box((0.0, 1.34, -2.82), (2.75, 0.14, 1.15))
    # Logs
    b.use_mat("charred_log")
    b.add_box((-0.18, 0.25, -2.92), (0.95, 0.13, 0.14), 0.0, 0.28, 0.12)
    b.add_box((0.20, 0.27, -2.88), (0.90, 0.12, 0.13), 0.0, -0.35, -0.14)
    b.add_box((0.0, 0.34, -2.98), (0.85, 0.11, 0.12), 0.08, 0.06, 0.0)
    # Multi-layer flame & glowing ember bed
    b.use_mat("ember_red")
    b.add_box((0.0, 0.20, -2.92), (0.96, 0.09, 0.44))
    b.use_mat("fire_amber")
    for ox, oy, oz, sx, sy, sz, rz in (
        (-0.28, 0.56, -2.93, 0.22, 0.58, 0.18, -0.16),
        (0.24, 0.52, -2.89, 0.24, 0.50, 0.19, 0.19),
        (-0.04, 0.72, -2.95, 0.26, 0.78, 0.20, -0.05),
        (0.11, 0.65, -2.86, 0.17, 0.52, 0.16, 0.11),
    ):
        b.add_box((ox, oy, oz), (sx, sy, sz), 0.0, 0.3, rz)
    b.use_mat("fire_core")
    b.add_box((-0.02, 0.54, -2.88), (0.28, 0.46, 0.17), 0.0, 0.12, 0.06)
    b.add_box((0.18, 0.44, -2.84), (0.16, 0.32, 0.14), 0.0, -0.25, -0.12)

    # 5 randomly angled mirrors around the room reflecting the fire & each other!
    b.add_framed_mirror((0.0, 2.28, -2.59), 1.45, 1.05, 0.05, 0.0, 0.0, "brass", "mirror")
    b.add_framed_mirror((-2.35, 1.15, -1.65), 1.15, 2.05, -0.08, 0.92, 0.0, "dark_wood", "mirror")
    b.add_framed_mirror((2.40, 1.08, -1.20), 1.05, 1.95, -0.10, -0.82, 0.0, "brass", "mirror_warm")
    b.add_framed_mirror((-1.55, 0.98, 1.15), 1.00, 1.75, -0.12, 2.38, 0.0, "dark_wood", "mirror")
    b.add_framed_mirror((1.75, 1.10, 1.45), 1.18, 1.85, -0.07, -2.42, 0.0, "brass", "mirror")

    # Bench + brass vase/sphere near center for rich multi-bounce occlusion & speculars
    b.use_mat("dark_wood")
    b.add_box((0.05, 0.38, 0.35), (1.35, 0.09, 0.52), 0.0, -0.15, 0.0)
    b.add_box((-0.48, 0.18, 0.42), (0.11, 0.36, 0.42), 0.0, -0.15, 0.0)
    b.add_box((0.58, 0.18, 0.28), (0.11, 0.36, 0.42), 0.0, -0.15, 0.0)
    b.use_mat("brass")
    b.add_sphere((-0.30, 0.62, 0.36), 0.20, segs=28, rings=16)
    b.add_torus((0.36, 0.60, 0.24), 0.16, 0.055, rx=0.6, ry=0.5)

    n_tris = b.save(OUT_DIR / "closed_fire_mirrors.obj")
    return {
        "name": "FireMirrorsRoom",
        "obj": "closed_fire_mirrors.obj",
        "n_tris": n_tris,
        "views": [
            {"pos": [0.15, 1.55, 2.85], "look": [0.0, 1.15, -2.35], "fov": 62.0},
            {"pos": [-1.85, 1.40, 2.55], "look": [0.75, 1.05, -2.05], "fov": 60.0},
            {"pos": [1.95, 1.50, 2.35], "look": [-0.55, 1.00, -2.15], "fov": 60.0},
            {"pos": [-0.65, 0.95, 2.10], "look": [0.25, 0.95, -2.65], "fov": 58.0},
            {"pos": [0.85, 2.15, 2.75], "look": [-0.10, 0.85, -2.20], "fov": 64.0},
        ],
        "env": {"sun_dir": [0.0, 1.0, 0.0], "sun_rad": [0.0, 0.0, 0.0], "sun_cos_half": 0.9985, "sky_horizon": [0.0, 0.0, 0.0], "sky_zenith": [0.0, 0.0, 0.0], "fog_sigma_t": 0.0},
    }


def build_thin_wall_lantern_lab() -> dict:
    b = ObjBuilder("thin_wall_lanterns.mtl")
    b.add_mat("slate_floor", (0.28, 0.30, 0.33), (0.14, 0.14, 0.14), pr=0.22, map_kd="slate_tile.png")
    b.add_mat("limestone", (0.62, 0.60, 0.56), (0.04, 0.04, 0.04), pr=0.78, map_kd="limestone_wall.png")
    b.add_mat("dark_plaster", (0.30, 0.32, 0.35), (0.04, 0.04, 0.04), pr=0.84, map_kd="concrete_wall.png")
    b.add_mat("oak_table", (0.42, 0.29, 0.18), (0.06, 0.06, 0.06), pr=0.42, map_kd="oak_planks.png")
    b.add_mat("steel", (0.82, 0.84, 0.87), (0.88, 0.90, 0.93), pr=0.16, pm=1.0, map_kd="carbon_metal.png")
    b.add_mat("ceramic", (0.76, 0.74, 0.70), (0.12, 0.12, 0.12), pr=0.32)
    b.add_mat("lamp_warm", (1.0, 0.82, 0.55), pr=0.8, ke=(22.0, 14.0, 6.5))
    b.add_mat("led_teal", (0.15, 0.85, 0.95), pr=0.8, ke=(1.4, 9.5, 13.0))

    # Sealed dual-chamber box (x in [-4.5, 4.5], y in [0, 3.4], z in [-3.5, 3.5])
    b.use_mat("slate_floor")
    b.add_quad((-4.5, 0, 3.5), (4.5, 0, 3.5), (4.5, 0, -3.5), (-4.5, 0, -3.5), (0, 1, 0), uv_scale=0.5)
    b.use_mat("dark_plaster")
    b.add_quad((-4.5, 3.4, -3.5), (4.5, 3.4, -3.5), (4.5, 3.4, 3.5), (-4.5, 3.4, 3.5), (0, -1, 0), uv_scale=0.4)
    b.add_quad((-4.5, 0, -3.5), (4.5, 0, -3.5), (4.5, 3.4, -3.5), (-4.5, 3.4, -3.5), (0, 0, 1), uv_scale=0.4)
    b.add_quad((4.5, 0, 3.5), (-4.5, 0, 3.5), (-4.5, 3.4, 3.5), (4.5, 3.4, 3.5), (0, 0, -1), uv_scale=0.4)
    b.add_quad((-4.5, 0, 3.5), (-4.5, 0, -3.5), (-4.5, 3.4, -3.5), (-4.5, 3.4, 3.5), (1, 0, 0), uv_scale=0.4)
    b.add_quad((4.5, 0, -3.5), (4.5, 0, 3.5), (4.5, 3.4, 3.5), (4.5, 3.4, -3.5), (-1, 0, 0), uv_scale=0.4)

    # 6 cm thin limestone partition at x=0 with narrow doorway (z in [-0.7, 0.7], y in [0, 2.2]) and transom slot (y in [2.65, 2.95])
    b.use_mat("limestone")
    b.add_box((0.0, 1.7, -2.1), (0.06, 3.4, 2.8))
    b.add_box((0.0, 1.7, 2.1), (0.06, 3.4, 2.8))
    b.add_box((0.0, 2.425, 0.0), (0.06, 0.45, 1.4))
    b.add_box((0.0, 3.175, 0.0), (0.06, 0.45, 1.4))

    # Bright warm room (left, x < 0)
    b.use_mat("lamp_warm")
    b.add_box((-2.2, 3.30, -0.4), (1.8, 0.08, 1.8))
    b.add_box((-3.8, 1.65, -1.5), (0.12, 1.2, 0.6))
    b.use_mat("oak_table")
    b.add_box((-2.2, 0.76, -0.8), (1.6, 0.08, 1.0))
    for lx in (-2.9, -1.5):
        for lz in (-1.2, -0.4):
            b.add_box((lx, 0.36, lz), (0.09, 0.72, 0.09))
    b.use_mat("ceramic")
    b.add_sphere((-2.2, 1.08, -0.8), 0.28, segs=28, rings=16)

    # Dark cool room (right, x > 0) lit only by doorway bleed + small teal console LED
    b.use_mat("steel")
    b.add_cylinder((1.85, 0.0, -1.35), 0.34, 2.15, segs=28)
    b.add_cylinder((3.15, 0.0, 0.15), 0.28, 1.65, segs=28)
    b.use_mat("ceramic")
    b.add_box((2.35, 0.32, 0.95), (0.64, 0.64, 0.64), 0.0, 0.35, 0.0)
    b.use_mat("led_teal")
    b.add_box((4.36, 1.25, -0.45), (0.08, 0.18, 2.1))

    n_tris = b.save(OUT_DIR / "thin_wall_lanterns.obj")
    return {
        "name": "ThinWallLanternLab",
        "obj": "thin_wall_lanterns.obj",
        "n_tris": n_tris,
        "views": [
            {"pos": [3.55, 1.55, 2.85], "look": [0.25, 1.15, -0.65], "fov": 60.0},
            {"pos": [1.85, 1.40, 2.95], "look": [-1.25, 1.25, -0.75], "fov": 62.0},
            {"pos": [3.85, 2.05, -2.45], "look": [0.40, 1.10, -0.25], "fov": 60.0},
            {"pos": [2.75, 1.10, 1.95], "look": [0.95, 1.05, -0.95], "fov": 56.0},
            {"pos": [-3.45, 1.65, 2.75], "look": [0.25, 1.15, -0.45], "fov": 62.0},
        ],
        "env": {"sun_dir": [0.0, 1.0, 0.0], "sun_rad": [0.0, 0.0, 0.0], "sun_cos_half": 0.9985, "sky_horizon": [0.0, 0.0, 0.0], "sky_zenith": [0.0, 0.0, 0.0], "fog_sigma_t": 0.0},
    }


def build_atelier_still_life() -> dict:
    b = ObjBuilder("atelier_still_life.mtl")
    b.add_mat("terra_floor", (0.50, 0.28, 0.20), (0.08, 0.08, 0.08), pr=0.40, map_kd="terracotta_brick.png")
    b.add_mat("cyc_plaster", (0.66, 0.64, 0.60), (0.03, 0.03, 0.03), pr=0.88, map_kd="limestone_wall.png")
    b.add_mat("plinth_marble", (0.72, 0.70, 0.66), (0.14, 0.14, 0.14), pr=0.22, map_kd="travertine_marble.png")
    b.add_mat("bronze_rough", (0.78, 0.54, 0.30), (0.86, 0.62, 0.36), pr=0.38, pm=1.0, map_kd="brass_metal.png")
    b.add_mat("copper_satin", (0.92, 0.50, 0.36), (0.95, 0.56, 0.42), pr=0.20, pm=1.0)
    b.add_mat("chrome", (0.93, 0.94, 0.96), (0.96, 0.96, 0.97), pr=0.04, pm=1.0)
    b.add_mat("chalk", (0.80, 0.78, 0.74), (0.02, 0.02, 0.02), pr=0.92)
    b.add_mat("cobalt_velvet", (0.14, 0.28, 0.72), (0.06, 0.06, 0.06), pr=0.78)
    b.add_mat("emerald", (0.12, 0.52, 0.36), (0.28, 0.28, 0.28), pr=0.25)
    b.add_mat("softbox_warm", (1.0, 0.88, 0.70), pr=0.9, ke=(15.0, 10.5, 5.5))
    b.add_mat("window_cool", (0.72, 0.84, 1.0), pr=0.9, ke=(5.5, 7.8, 12.0))
    b.add_mat("rim_strip", (1.0, 0.95, 0.88), pr=0.9, ke=(18.0, 15.0, 11.0))

    # Enclosed studio box with curved cyclorama backdrop
    b.use_mat("terra_floor")
    b.add_quad((-5.0, 0, 5.0), (5.0, 0, 5.0), (5.0, 0, -5.0), (-5.0, 0, -5.0), (0, 1, 0), uv_scale=0.5)
    b.use_mat("cyc_plaster")
    b.add_quad((-5.0, 4.8, -5.0), (5.0, 4.8, -5.0), (5.0, 4.8, 5.0), (-5.0, 4.8, 5.0), (0, -1, 0), uv_scale=0.3)
    b.add_quad((5.0, 0, 5.0), (-5.0, 0, 5.0), (-5.0, 4.8, 5.0), (5.0, 4.8, 5.0), (0, 0, -1), uv_scale=0.3)
    b.add_quad((-5.0, 0, 5.0), (-5.0, 0, -5.0), (-5.0, 4.8, -5.0), (-5.0, 4.8, 5.0), (1, 0, 0), uv_scale=0.3)
    b.add_quad((5.0, 0, -5.0), (5.0, 0, 5.0), (5.0, 4.8, 5.0), (5.0, 4.8, -5.0), (-1, 0, 0), uv_scale=0.3)
    b.add_quad((-5.0, 1.4, -4.6), (5.0, 1.4, -4.6), (5.0, 4.8, -4.6), (-5.0, 4.8, -4.6), (0, 0, 1), uv_scale=0.3)
    # Cyclorama quarter-circle cove
    r_cove = 1.4
    segs = 18
    for i in range(segs):
        a0 = -math.pi * 0.5 + (math.pi * 0.5) * i / segs
        a1 = -math.pi * 0.5 + (math.pi * 0.5) * (i + 1) / segs
        y0, z0 = 1.4 + r_cove * math.sin(a0), -3.2 - r_cove * math.cos(a0)
        y1, z1 = 1.4 + r_cove * math.sin(a1), -3.2 - r_cove * math.cos(a1)
        b.add_quad((-5.0, y0, z0), (5.0, y0, z0), (5.0, y1, z1), (-5.0, y1, z1), (0, -math.sin(0.5 * (a0 + a1)), math.cos(0.5 * (a0 + a1))), uv_scale=0.3)

    # Marble plinths + hero materials
    b.use_mat("plinth_marble")
    b.add_box((-1.35, 0.35, -0.45), (1.15, 0.70, 1.15), 0.0, 0.18, 0.0)
    b.add_box((0.05, 0.55, -0.85), (1.25, 1.10, 1.25), 0.0, -0.10, 0.0)
    b.add_box((1.55, 0.28, -0.35), (1.05, 0.56, 1.05), 0.0, 0.30, 0.0)

    b.use_mat("bronze_rough")
    b.add_sphere((-1.35, 1.12, -0.45), 0.42, segs=36, rings=20)
    b.use_mat("copper_satin")
    b.add_torus((0.05, 1.56, -0.85), 0.38, 0.14, rx=1.18, ry=0.45)
    b.use_mat("chrome")
    b.add_sphere((1.55, 0.94, -0.35), 0.38, segs=12, rings=6)  # faceted gem-like chrome
    b.use_mat("chalk")
    b.add_box((-0.65, 0.32, 0.75), (0.64, 0.64, 0.64), 0.0, 0.52, 0.0)
    b.use_mat("cobalt_velvet")
    b.add_box((0.72, 0.48, 0.65), (0.58, 0.96, 0.58), 0.0, -0.38, 0.0)
    b.use_mat("emerald")
    b.add_cylinder((0.05, 0.0, 1.05), 0.26, 0.78, segs=28)

    # Three-point studio area lighting
    b.use_mat("softbox_warm")
    b.add_box((-3.8, 2.75, 0.9), (0.14, 1.75, 2.2), 0.0, -0.35, -0.25)
    b.use_mat("window_cool")
    b.add_box((4.4, 2.35, 0.4), (0.14, 2.4, 3.0))
    b.use_mat("rim_strip")
    b.add_box((0.0, 4.15, -2.55), (3.4, 0.10, 0.38))

    n_tris = b.save(OUT_DIR / "atelier_still_life.obj")
    return {
        "name": "AtelierStillLife",
        "obj": "atelier_still_life.obj",
        "n_tris": n_tris,
        "views": [
            {"pos": [-0.25, 1.75, 4.15], "look": [0.05, 1.05, -0.45], "fov": 52.0},
            {"pos": [2.45, 1.85, 3.65], "look": [-0.15, 0.95, -0.40], "fov": 52.0},
            {"pos": [-2.35, 1.65, 3.55], "look": [0.35, 1.00, -0.35], "fov": 54.0},
            {"pos": [0.35, 2.55, 3.85], "look": [0.00, 0.85, -0.25], "fov": 56.0},
            {"pos": [1.15, 1.10, 3.25], "look": [-0.30, 0.95, -0.55], "fov": 48.0},
        ],
        "env": {"sun_dir": [0.0, 1.0, 0.0], "sun_rad": [0.0, 0.0, 0.0], "sun_cos_half": 0.9985, "sky_horizon": [0.0, 0.0, 0.0], "sky_zenith": [0.0, 0.0, 0.0], "fog_sigma_t": 0.0},
    }


def build_lattice_pavilion() -> dict:
    b = ObjBuilder("lattice_pavilion.mtl")
    b.add_mat("travertine", (0.68, 0.64, 0.57), (0.08, 0.08, 0.08), pr=0.58, map_kd="travertine_marble.png")
    b.add_mat("limestone", (0.60, 0.58, 0.54), (0.04, 0.04, 0.04), pr=0.80, map_kd="limestone_wall.png")
    b.add_mat("obsidian_pool", (0.06, 0.08, 0.10), (0.90, 0.92, 0.95), pr=0.05, pm=0.0, map_kd="wet_obsidian.png")
    b.add_mat("timber_col", (0.40, 0.27, 0.17), (0.06, 0.06, 0.06), pr=0.50, map_kd="oak_planks.png")
    b.add_mat("brass", (0.90, 0.72, 0.34), (0.94, 0.76, 0.38), pr=0.14, pm=1.0, map_kd="brass_metal.png")
    b.add_mat("sandstone", (0.64, 0.52, 0.38), (0.04, 0.04, 0.04), pr=0.76, map_kd="terracotta_brick.png")

    # Floor flanking recessed obsidian pool
    b.use_mat("travertine")
    b.add_quad((-5.5, 0.0, 6.0), (-1.4, 0.0, 6.0), (-1.4, 0.0, -7.0), (-5.5, 0.0, -7.0), (0, 1, 0), uv_scale=0.45)
    b.add_quad((1.4, 0.0, 6.0), (5.5, 0.0, 6.0), (5.5, 0.0, -7.0), (1.4, 0.0, -7.0), (0, 1, 0), uv_scale=0.45)
    b.add_quad((-1.4, 0.0, 6.0), (1.4, 0.0, 6.0), (1.4, 0.0, 3.8), (-1.4, 0.0, 3.8), (0, 1, 0), uv_scale=0.45)
    b.add_quad((-1.4, 0.0, -5.0), (1.4, 0.0, -5.0), (1.4, 0.0, -7.0), (-1.4, 0.0, -7.0), (0, 1, 0), uv_scale=0.45)
    b.use_mat("obsidian_pool")
    b.add_quad((-1.4, -0.02, 3.8), (1.4, -0.02, 3.8), (1.4, -0.02, -5.0), (-1.4, -0.02, -5.0), (0, 1, 0), uv_scale=0.8)

    # 18 thin overhead louvers (high-frequency shadows!)
    b.use_mat("limestone")
    for i in range(18):
        z = -5.6 + i * 0.62
        b.add_box((0.0, 4.10, z), (9.2, 0.36, 0.08))
    # Side beams
    b.add_box((-4.4, 3.92, -0.5), (0.34, 0.38, 12.2))
    b.add_box((4.4, 3.92, -0.5), (0.34, 0.38, 12.2))

    # Slender fluted timber columns
    b.use_mat("timber_col")
    for x in (-4.2, 4.2):
        for z in (-5.2, -2.0, 1.2, 4.4):
            b.add_cylinder((x, 0.0, z), 0.22, 3.85, segs=28, fluted=0.14, flutes=12)

    # Pierced limestone side screens (high-freq cutouts)
    b.use_mat("limestone")
    for side_x in (-4.9, 4.9):
        for i in range(9):
            z = -4.8 + i * 1.15
            b.add_box((side_x, 1.85, z), (0.14, 3.7, 0.26))
        for y in (0.6, 1.6, 2.6):
            b.add_box((side_x, y, -0.2), (0.10, 0.14, 10.6))

    # End sandstone wall + central plinth & tilted brass ring sculpture
    b.use_mat("sandstone")
    b.add_box((0.0, 1.95, -6.55), (10.2, 3.9, 0.35))
    b.use_mat("travertine")
    b.add_box((0.0, 0.48, -4.65), (1.45, 0.96, 1.45))
    b.use_mat("brass")
    b.add_torus((0.0, 1.85, -4.65), 0.72, 0.14, rx=0.95, ry=0.35, u_segs=48, v_segs=22)
    b.add_sphere((-2.45, 0.55, -2.85), 0.55, segs=32, rings=18)

    n_tris = b.save(OUT_DIR / "lattice_pavilion.obj")
    return {
        "name": "LatticePavilion",
        "obj": "lattice_pavilion.obj",
        "n_tris": n_tris,
        "views": [
            {"pos": [-0.85, 1.65, 5.25], "look": [0.15, 1.35, -3.55], "fov": 56.0},
            {"pos": [2.65, 1.75, 4.45], "look": [-0.45, 1.30, -3.25], "fov": 58.0},
            {"pos": [-2.85, 1.55, 4.65], "look": [0.55, 1.30, -3.35], "fov": 58.0},
            {"pos": [0.10, 2.35, 5.35], "look": [0.00, 1.15, -3.75], "fov": 60.0},
            {"pos": [1.75, 1.15, 3.25], "look": [-0.55, 1.25, -4.10], "fov": 54.0},
        ],
        "env": {
            "sun_dir": [0.46, 0.72, 0.52],
            "sun_rad": [220.0, 185.0, 130.0],
            "sun_cos_half": 0.9985,
            "sky_horizon": [0.75, 0.86, 1.05],
            "sky_zenith": [0.28, 0.48, 0.95],
            "fog_sigma_t": 0.0025,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes = [
        build_fire_mirrors_room(),
        build_thin_wall_lantern_lab(),
        build_atelier_still_life(),
        build_lattice_pavilion(),
    ]
    manifest = {"scenes": scenes}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for s in scenes:
        print(f"Generated {s['name']:22s} -> {s['obj']:28s} ({s['n_tris']} tris, {len(s['views'])} views)")


if __name__ == "__main__":
    main()
