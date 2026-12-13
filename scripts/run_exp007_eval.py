"""Frozen test evaluation for exp_007_ufno_plus on TEST_SEEDS (2000..2024)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.model.export_nlom import export_nlom_weights
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import TEST_SEEDS, generate_scene
from nlo.physics.solvers import solve_anderson, solve_bicgstab, solve_overrelaxed, solve_source_iteration
from run_exp006_eval import _eval_resolution


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("run_exp007_eval requires CUDA")

    tlog = json.loads(Path("results/exp_007_ufno_plus/tuning_log.json").read_text(encoding="utf-8"))
    best_name = tlog["best_config"]
    ckpt = torch.load(f"results/exp_007_ufno_plus/checkpoints/{best_name}.pt", map_location=device, weights_only=True)
    bw = int(ckpt["config"]["base_width"])
    modes = int(ckpt["config"]["modes"])

    trained_model = SpectralLightPreconditioner(base_width=bw, modes=modes).to(device)
    trained_model.load_state_dict(ckpt["state_dict"])
    trained_model.eval()
    n_params = sum(p.numel() for p in trained_model.parameters())

    export_nlom_weights(trained_model, "results/exp_007_ufno_plus/ufno_plus.nlom")

    torch.manual_seed(999)
    untrained_model = SpectralLightPreconditioner(base_width=bw, modes=modes).to(device).eval()

    eng64 = CudaRadiativeTransport2D(64, 64, 16, step_size=1.0).to(device)
    eng128 = CudaRadiativeTransport2D(128, 128, 32, step_size=1.0).to(device)

    seeds = list(TEST_SEEDS[:25])
    res_64 = _eval_resolution("exp_007 64x64 D=16 g=0.0", eng64, trained_model, untrained_model, seeds, device, phase_g=0.0)
    res_128 = _eval_resolution("exp_007 128x128 D=32 g=0.0 (Zero-Shot)", eng128, trained_model, untrained_model, seeds, device, phase_g=0.0)
    res_64_aniso = _eval_resolution("exp_007 64x64 D=16 g=0.55", eng64, trained_model, untrained_model, seeds, device, phase_g=0.55)

    payload = {
        "metadata": build_metadata(
            exp_id="exp_007_ufno_plus",
            seeds=seeds,
            config={"best_config": best_name, "n_params": n_params, "base_width": bw, "modes": modes},
            command=" ".join(sys.argv),
        ),
        "res_64x64_d16": res_64,
        "res_128x128_d32_zeroshot": res_128,
        "res_64x64_d16_aniso_g055": res_64_aniso,
    }
    save_json("results/exp_007_ufno_plus/results.json", payload)
    print(f"Saved results/exp_007_ufno_plus/results.json ({best_name}, {n_params} params)", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
