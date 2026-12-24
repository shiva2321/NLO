"""Game-scale BVH + Hash-NRC + ReSTIR DI + SVGF Python package utilities."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

GAME_FAMILIES: Tuple[str, ...] = ("ArchVilla", "Colonnade", "NeonCorridor")
VAL_SEEDS_GAME: List[int] = list(range(9000, 9021))   # 21 disjoint validation seeds (7 per family)
TEST_SEEDS_GAME: List[int] = list(range(9500, 9524))  # 24 disjoint held-out test seeds (8 per family)

AAA_FAMILIES: Tuple[str, ...] = (
    "TexturedVilla",
    "InstancedColonnade1M",
    "SkinnedArena",
    "CyberHallPBR",
    "ObjMuseum",
)
VAL_SEEDS_AAA: List[int] = list(range(10000, 10025))   # 25 disjoint validation seeds (5 per family)
TEST_SEEDS_AAA: List[int] = list(range(11000, 11025))  # 25 disjoint held-out test seeds (5 per family)

EXP15_FAMILIES: Tuple[str, ...] = (
    "CrytekSponza",
    "BunnyTeapotGallery",
    "InstancedColonnade1M",
    "TexturedVilla",
    "SkinnedArena",
    "CyberHallPBR",
    "ObjMuseum",
)
VAL_SEEDS_EXP15: List[int] = list(range(12000, 12021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP15: List[int] = list(range(13000, 13028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP16: List[int] = list(range(14000, 14021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP16: List[int] = list(range(15000, 15028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP17: List[int] = list(range(16000, 16021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP17: List[int] = list(range(17000, 17028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP18: List[int] = list(range(18000, 18021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP18: List[int] = list(range(19000, 19028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP19: List[int] = list(range(20000, 20021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP19: List[int] = list(range(21000, 21028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP20: List[int] = list(range(22000, 22021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP20: List[int] = list(range(23000, 23028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP21: List[int] = list(range(24000, 24021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP21: List[int] = list(range(25000, 25028))  # 28 disjoint held-out test seeds (4 per family)
VAL_SEEDS_EXP22: List[int] = list(range(26000, 26021))   # 21 disjoint validation seeds (3 per family)
TEST_SEEDS_EXP22: List[int] = list(range(27000, 27028))  # 28 disjoint held-out test seeds (4 per family)

EXP23_FAMILIES: Tuple[str, ...] = EXP15_FAMILIES + ("BotanicalAtrium",)
TEST_SEEDS_EXP23: List[int] = list(range(28000, 28032))  # 32 disjoint held-out test seeds (8 families x 4 seeds)

EXP24_FAMILIES: Tuple[str, ...] = EXP23_FAMILIES + ("NordicFoundry",)
VAL_SEEDS_EXP24: List[int] = list(range(29000, 29014))   # 14 disjoint validation seeds (7 original families x 2 seeds; zero tuning on Atrium/Foundry)
TEST_SEEDS_EXP24: List[int] = list(range(30000, 30036))  # 36 disjoint held-out test seeds (9 families x 4 seeds)
OFFLINE_TRAIN_SEEDS_EXP24: List[int] = list(range(70000, 70120))  # 120 disjoint SyntheticTrainRoom scenes
OFFLINE_VAL_SEEDS_EXP24: List[int] = list(range(70200, 70216))    # 16 disjoint SyntheticTrainRoom val scenes

EXP25_FAMILIES: Tuple[str, ...] = EXP24_FAMILIES + ("CathedralVault",)
VAL_SEEDS_EXP25: List[int] = list(range(32000, 32021))   # 21 disjoint validation seeds (7 original families x 3 seeds; zero tuning on Atrium/Foundry/Cathedral)
TEST_SEEDS_EXP25: List[int] = list(range(33000, 33040))  # 40 disjoint held-out test seeds (10 families x 4 seeds)
OFFLINE_TRAIN_SEEDS_EXP25: List[int] = list(range(71000, 71240))  # 240 disjoint SyntheticTrainWorld multi-archetype scenes
OFFLINE_VAL_SEEDS_EXP25: List[int] = list(range(71300, 71324))    # 24 disjoint SyntheticTrainWorld val scenes (>=20 for integrity gate)


@dataclass
class AaaRenderConfig:
    """Configuration for `RustAaaGiEngine.render_frame`."""

    gi_mode: int = 2  # 0: ZeroInd, 1: Hyb1B, 2: SplitLobe, 3: ReSTIR_GI, 4: NbsrfAdaptive, 5: NbsrfFullSpec, 6: CvNbsrfPcss, 7: NbsrfV3NeuralFirst, 8: NbsrfV4SelfReliant, 9: NbsrfV35Hybrid, 10: NbsrfV5NeuralFirst, 11: MullerNRC_SVGF
    use_restir: bool = True
    restir_mode: int = 1
    use_alias_table: bool = True
    use_fp16_wmma: bool = True
    dual_lobe: bool = True
    use_svgf: bool = True
    use_nrc: bool = True
    train_steps: int = 2
    train_rays: int = 2048
    lr: float = 0.015
    ema_decay: float = 0.90
    max_hash_levels: int = 5
    blind_zero: bool = False
    jitter_aa: bool = True
    profile_stages: bool = True
    exposure: float = 1.0
    tau_unc: float = 0.35
    unc_mode: int = 0
    use_hwrt: bool = False
    use_shadow_head: bool = False
    fast_opts: int = 0
    train_every: int = 1
    warmup_frames: int = 0
    steady_steps: int = 0
    cv_max_levels: int = 0
    nvc_mode: int = 0
    nvc_p_uni: float = 0.5

    def as_kwargs(self) -> Dict[str, object]:
        return {
            "gi_mode": int(self.gi_mode),
            "use_restir": bool(self.use_restir),
            "restir_mode": int(self.restir_mode),
            "use_alias_table": bool(self.use_alias_table),
            "use_fp16_wmma": bool(self.use_fp16_wmma),
            "dual_lobe": bool(self.dual_lobe),
            "use_svgf": bool(self.use_svgf),
            "use_nrc": bool(self.use_nrc),
            "train_steps": int(self.train_steps),
            "train_rays": int(self.train_rays),
            "lr": float(self.lr),
            "ema_decay": float(self.ema_decay),
            "max_hash_levels": int(self.max_hash_levels),
            "blind_zero": bool(self.blind_zero),
            "jitter_aa": bool(self.jitter_aa),
            "profile_stages": bool(self.profile_stages),
            "exposure": float(self.exposure),
            "tau_unc": float(self.tau_unc),
            "unc_mode": int(self.unc_mode),
            "use_hwrt": bool(self.use_hwrt),
            "use_shadow_head": bool(self.use_shadow_head),
            "fast_opts": int(self.fast_opts),
            "train_every": int(self.train_every),
            "warmup_frames": int(self.warmup_frames),
            "steady_steps": int(self.steady_steps),
            "cv_max_levels": int(self.cv_max_levels),
            "nvc_mode": int(self.nvc_mode),
            "nvc_p_uni": float(self.nvc_p_uni),
        }


def tm_hdr(hdr: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(hdr, dtype=np.float64), 0.0)
    return x / (1.0 + x)


def tm_mse(pred: np.ndarray, target: np.ndarray) -> float:
    d = tm_hdr(pred) - tm_hdr(target)
    return float(np.mean(d * d))


def tm_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """Fast 8x8 block SSIM on Reinhard-tonemapped luminance [0, 1]."""
    p = tm_hdr(pred)
    t = tm_hdr(target)
    yp = 0.2126 * p[..., 0] + 0.7152 * p[..., 1] + 0.0722 * p[..., 2]
    yt = 0.2126 * t[..., 0] + 0.7152 * t[..., 1] + 0.0722 * t[..., 2]
    h, w = yp.shape
    bh, bw = h // 8, w // 8
    yp_b = yp[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yt_b = yt[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_p = yp_b.mean(axis=1)
    mu_t = yt_b.mean(axis=1)
    dp = yp_b - mu_p[:, None]
    dt = yt_b - mu_t[:, None]
    var_p = np.mean(dp * dp, axis=1)
    var_t = np.mean(dt * dt, axis=1)
    cov = np.mean(dp * dt, axis=1)
    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu_p * mu_t + c1) * (2.0 * cov + c2)
    den = (mu_p * mu_p + mu_t * mu_t + c1) * (var_p + var_t + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


@dataclass
class GameRenderConfig:
    """Configuration for `RustGameGiEngine.render_frame`."""

    gi_mode: int = 0  # 0: Zero-Indirect (Hash-NRC at primary); 1: 1-Bounce Hybrid
    use_restir: bool = True
    restir_mode: int = 1
    use_svgf: bool = True
    use_nrc: bool = True
    train_steps: int = 2
    train_rays: int = 2048
    lr: float = 0.015
    ema_decay: float = 0.90
    max_hash_levels: int = 5
    blind_zero: bool = False
    jitter_aa: bool = True
    profile_stages: bool = True

    def as_kwargs(self) -> Dict[str, object]:
        return {
            "gi_mode": int(self.gi_mode),
            "use_restir": bool(self.use_restir),
            "restir_mode": int(self.restir_mode),
            "use_svgf": bool(self.use_svgf),
            "use_nrc": bool(self.use_nrc),
            "train_steps": int(self.train_steps),
            "train_rays": int(self.train_rays),
            "lr": float(self.lr),
            "ema_decay": float(self.ema_decay),
            "max_hash_levels": int(self.max_hash_levels),
            "blind_zero": bool(self.blind_zero),
            "jitter_aa": bool(self.jitter_aa),
            "profile_stages": bool(self.profile_stages),
        }


def aces_tonemap(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """ACES filmic curve from linear HDR float32 (H,W,3) to sRGB uint8 (H,W,3)."""
    x = np.maximum(np.asarray(hdr, dtype=np.float32) * float(exposure), 0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    clamped = np.clip(mapped, 0.0, 1.0)
    srgb = np.power(clamped, 1.0 / 2.2)
    return np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def hdr_mse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(diff * diff))


def hdr_rel_l2(pred: np.ndarray, target: np.ndarray, eps: float = 1e-2) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    return float(np.mean(((p - t) ** 2) / (p * p + float(eps))))


def camera_sweep_frames(
    base_pos: Tuple[float, float, float],
    base_look: Tuple[float, float, float],
    fov_deg: float,
    n_frames: int = 16,
    dx: float = 0.16,
    dz: float = 0.08,
) -> List[Tuple[List[float], List[float], float]]:
    """Generate smooth multi-frame camera sweep for dynamic online GI convergence."""
    frames: List[Tuple[List[float], List[float], float]] = []
    denom = max(n_frames - 1, 1)
    for f in range(n_frames):
        t = float(f) / float(denom)
        frames.append((
            [base_pos[0] + dx * t, base_pos[1], base_pos[2] + dz * t],
            [base_look[0], base_look[1], base_look[2]],
            float(fov_deg),
        ))
    return frames


def build_stress_obj_room(subdiv: int = 16) -> Tuple[str, str]:
    """Build a multi-thousand-triangle Wavefront .obj/.mtl room with emissive luminaire, divider, and sphere."""
    mtl = "\n".join([
        "newmtl wall_neutral",
        "Kd 0.74 0.72 0.69",
        "Pr 0.90",
        "newmtl wall_accent",
        "Kd 0.78 0.24 0.18",
        "Pr 0.85",
        "newmtl chrome_sphere",
        "Kd 0.35 0.55 0.68",
        "Ks 0.92 0.94 0.96",
        "Pr 0.18",
        "newmtl ceiling_lamp",
        "Kd 0.0 0.0 0.0",
        "Ke 18.0 14.5 9.5",
    ])

    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[str, Tuple[int, int, int]]] = []

    def add_quad_grid(p00, p10, p01, p11, nx: int, ny: int, mat: str) -> None:
        base = len(verts) + 1
        for j in range(ny + 1):
            v = j / ny
            for i in range(nx + 1):
                u = i / nx
                p = [
                    (1 - u) * (1 - v) * p00[k] + u * (1 - v) * p10[k]
                    + (1 - u) * v * p01[k] + u * v * p11[k]
                    for k in range(3)
                ]
                verts.append((p[0], p[1], p[2]))
        stride = nx + 1
        for j in range(ny):
            for i in range(nx):
                a = base + j * stride + i
                b = a + 1
                c = a + stride + 1
                d = a + stride
                faces.append((mat, (a, b, c)))
                faces.append((mat, (a, c, d)))

    # Floor, ceiling, back wall, side walls
    add_quad_grid((-3.0, 0.0, -3.0), (3.0, 0.0, -3.0), (-3.0, 0.0, 3.0), (3.0, 0.0, 3.0), subdiv, subdiv, "wall_neutral")
    add_quad_grid((-3.0, 3.2, 3.0), (3.0, 3.2, 3.0), (-3.0, 3.2, -3.0), (3.0, 3.2, -3.0), subdiv, subdiv, "wall_neutral")
    add_quad_grid((-3.0, 0.0, 3.0), (3.0, 0.0, 3.0), (-3.0, 3.2, 3.0), (3.0, 3.2, 3.0), subdiv, subdiv, "wall_neutral")
    add_quad_grid((-3.0, 0.0, -3.0), (-3.0, 0.0, 3.0), (-3.0, 3.2, -3.0), (-3.0, 3.2, 3.0), subdiv, subdiv, "wall_accent")
    add_quad_grid((3.0, 0.0, 3.0), (3.0, 0.0, -3.0), (3.0, 3.2, 3.0), (3.0, 3.2, -3.0), subdiv, subdiv, "wall_neutral")
    # Ceiling luminaire panel
    add_quad_grid((-1.0, 3.17, 1.0), (1.0, 3.17, 1.0), (-1.0, 3.17, -0.6), (1.0, 3.17, -0.6), 4, 4, "ceiling_lamp")

    # UV Sphere in center
    stacks, slices = 18, 28
    cx, cy, cz, rad = 0.35, 0.72, 0.85, 0.72
    s_base = len(verts) + 1
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        for j in range(slices + 1):
            theta = 2.0 * math.pi * j / slices
            vx = cx + rad * math.sin(phi) * math.cos(theta)
            vy = cy + rad * math.cos(phi)
            vz = cz + rad * math.sin(phi) * math.sin(theta)
            verts.append((vx, vy, vz))
    for i in range(stacks):
        for j in range(slices):
            a = s_base + i * (slices + 1) + j
            b = a + 1
            c = a + slices + 1 + 1
            d = a + slices + 1
            faces.append(("chrome_sphere", (a, c, b)))
            faces.append(("chrome_sphere", (a, d, c)))

    lines = ["mtllib room.mtl"]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}" for (x, y, z) in verts)
    cur_m: Optional[str] = None
    for m, (i0, i1, i2) in faces:
        if m != cur_m:
            lines.append(f"usemtl {m}")
            cur_m = m
        lines.append(f"f {i0} {i1} {i2}")
    return "\n".join(lines), mtl
