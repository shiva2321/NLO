"""Launch the interactive 2D Global Illumination + Participating Media RTX 3060 Studio."""

from __future__ import annotations

import argparse
from nlo.viz.interactive import InteractiveLightApp


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 2D Neural Light Optimizer Studio")
    parser.add_argument(
        "--checkpoint",
        default="results/exp_006_ufno_fgmres/checkpoints/ufno_w16_m5_k5.pt",
        help="Path to trained SpectralLightPreconditioner (U-FNO) or FastLightOptimizerV3 checkpoint",
    )
    parser.add_argument(
        "--v3-checkpoint",
        default="results/exp_005_fast_v3/checkpoints/v3_w16_k5_ema.pt",
        help="Optional fallback path to FastLightOptimizerV3 checkpoint",
    )
    args = parser.parse_args()
    app = InteractiveLightApp(args.checkpoint, v3_checkpoint_path=args.v3_checkpoint)
    app.run()


if __name__ == "__main__":
    main()
