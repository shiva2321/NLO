"""Neural Light Optimizer model package."""

from nlo.model.optimizer_net import NeuralLightOptimizer, solve_neural_iterative
from nlo.model.fast_optimizer_net import (
    FastLightOptimizerV2,
    solve_fast_neural_iterative,
    solve_neural_precond_anderson,
)

from nlo.model.source_optimizer_net import (
    SourceLightOptimizer,
    solve_source_neural,
    solve_source_neural_anderson,
)
from nlo.model.fast_v3 import (
    FastLightOptimizerV3,
    SceneOpticalCache,
    prepare_scene_cache,
    solve_v3_iterative,
    solve_v3_precond_anderson,
)
from nlo.model.ufno_fgmres import (
    SpectralLightPreconditioner,
    UFNOOpticalCache,
    prepare_ufno_cache,
    solve_gmres,
    solve_fgmres,
)

__all__ = [
    "NeuralLightOptimizer",
    "solve_neural_iterative",
    "FastLightOptimizerV2",
    "solve_fast_neural_iterative",
    "solve_neural_precond_anderson",
    "SourceLightOptimizer",
    "solve_source_neural",
    "solve_source_neural_anderson",
    "FastLightOptimizerV3",
    "SceneOpticalCache",
    "prepare_scene_cache",
    "solve_v3_iterative",
    "solve_v3_precond_anderson",
    "SpectralLightPreconditioner",
    "UFNOOpticalCache",
    "prepare_ufno_cache",
    "solve_gmres",
    "solve_fgmres",
]
