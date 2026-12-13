"""Launch the interactive 2D Global Illumination + Participating Media RTX 3060 demo."""

from __future__ import annotations

import argparse
from nlo.viz.interactive import InteractiveLightApp


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 2D Neural Light Optimizer Demo")
    parser.add_argument(
        "--checkpoint",
        default="results/exp_005_fast_v3/checkpoints/v3_w16_k5_ema.pt",
        help="Path to trained FastLightOptimizerV3 checkpoint",
    )
    args = parser.parse_args()
    app = InteractiveLightApp(args.checkpoint)
    app.run()


if __name__ == "__main__":
    main()
