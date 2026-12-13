import torch

from nlo.model.export_nlom import export_nlom_weights, load_nlom_weights
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, prepare_ufno_cache
from nlo.physics import RadiativeTransport2D, generate_scene


def test_nlom_export_and_reload_exact_roundtrip(tmp_path):
    torch.manual_seed(11)
    model = SpectralLightPreconditioner(base_width=14, modes=4).eval()
    out_path = tmp_path / "test_model.nlom"
    export_nlom_weights(model, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size == 16 + 4 * sum(p.numel() for p in model.parameters())

    reloaded = load_nlom_weights(out_path).eval()
    assert reloaded.base_width == 14
    assert reloaded.modes == 4

    eng = RadiativeTransport2D(16, 16, 16)
    sc = generate_scene(1000, height=16, width=16)
    v = torch.randn(1, 16, 3, 16, 16)
    with torch.no_grad():
        y1 = model(v, prepare_ufno_cache(eng, sc, model))
        y2 = reloaded(v, prepare_ufno_cache(eng, sc, reloaded))
    assert (y1 - y2).abs().max().item() < 1e-6
