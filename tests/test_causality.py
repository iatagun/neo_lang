"""
Causality regression tests.

An autoregressive LM must satisfy: outputs at position i depend only on
inputs at positions <= i.  We check it the direct way — perturb the last
token and require that every earlier output is unchanged.
"""
import __future__
import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fluidlm import FluidLayer, FluidLM, causal_rms_normalize, solve_poisson
from fluidlm_v2 import FluidLayer as FluidLayerV2

B, L, D = 2, 64, 32
ATOL = 1e-6
EXPERIMENTS = Path(__file__).resolve().parent.parent / "experiments"


def _active(layer):
    """Default W_q/W_k init (std 0.02) makes routing ~0, which hides leaks."""
    for name in ("W_q", "W_k"):
        if hasattr(layer, name):
            torch.nn.init.normal_(getattr(layer, name).weight, std=0.3)
    return layer.eval()


def _future_leak(fn, x):
    """Max |change| at positions < L-1 after perturbing the last position."""
    x2 = x.clone()
    x2[:, -1] += 5.0
    return (fn(x2)[:, :-1] - fn(x)[:, :-1]).abs().max().item()


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_causal_rms_normalize_is_prefix_only():
    x = torch.randn(B, L)
    y = x.clone()
    y[:, 40:] = torch.randn(B, L - 40) * 10
    assert torch.equal(causal_rms_normalize(x)[:, :40], causal_rms_normalize(y)[:, :40])


def test_causal_rms_normalize_is_bounded_and_finite():
    out = causal_rms_normalize(torch.zeros(B, L))          # all-zero input
    assert torch.isfinite(out).all() and out.abs().max() == 0
    out = causal_rms_normalize(torch.randn(B, L) * 1e-8)   # tiny input
    assert torch.isfinite(out).all() and out.abs().max() <= 1.0 + 1e-4


def test_causal_rms_normalize_propagates_gradient():
    x = torch.randn(B, L, requires_grad=True)
    causal_rms_normalize(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


@pytest.mark.parametrize("integrator", ["euler", "rk4"])
def test_fluid_layer_v1_is_causal(integrator):
    layer = _active(FluidLayer(D, integrator=integrator, causal=True))
    assert _future_leak(lambda t: layer(t)[0], torch.randn(B, L, D)) < ATOL


@pytest.mark.parametrize("integrator", ["euler", "rk4"])
def test_fluid_layer_v2_is_causal(integrator):
    layer = FluidLayerV2(D, integrator=integrator, causal=True).eval()
    assert _future_leak(lambda t: layer(t)[0], torch.randn(B, L, D)) < ATOL


def test_legacy_global_norm_is_detected_as_leaky():
    """Guards the test itself: the legacy option must FAIL the causality check."""
    layer = _active(FluidLayer(D, integrator="euler", pressure_norm="global"))
    assert _future_leak(lambda t: layer(t)[0], torch.randn(B, L, D)) > ATOL


def test_full_model_is_causal():
    model = FluidLM(vocab_size=50, d_model=D, n_layers=3, max_seq_len=L,
                    integrator="euler", dropout=0.0).eval()
    for layer in model.layers:
        _active(layer)
    ids = torch.randint(0, 50, (B, L))
    ids2 = ids.clone()
    ids2[:, -1] = (ids2[:, -1] + 1) % 50
    diff = (model(ids2)[:, :-1] - model(ids)[:, :-1]).abs().max().item()
    assert diff < ATOL


def test_invalid_pressure_norm_rejected():
    with pytest.raises(ValueError):
        FluidLayer(D, pressure_norm="nope")


def test_causal_pressure_is_local():
    """
    Characterisation, not a desideratum: in causal mode the pressure term
    telescopes to a ~2-token stencil, so the NS sublayer barely reaches
    beyond its neighbours.  If this test starts failing, the mechanism became
    genuinely non-local and the README claims should be revisited.
    """
    layer = _active(FluidLayer(D, integrator="euler", causal=True))
    x = torch.randn(1, L, D)
    x2 = x.clone()
    x2[:, 0] += 5.0
    step = lambda t: layer._euler(layer.norm1(t), layer.dt)
    d = (step(x2) - step(x)).abs().amax(-1).squeeze()
    near, far = d[1:3].max().item(), d[8:].max().item()
    assert far < 0.05 * near, f"far/near = {far / near:.3f}"


def test_spectral_poisson_is_not_causal():
    """solve_poisson is periodic-FFT over the whole sequence: analysis only."""
    rhs = torch.randn(B, L)
    rhs2 = rhs.clone()
    rhs2[:, -1] += 5.0
    diff = (solve_poisson(rhs2)[:, :-1] - solve_poisson(rhs)[:, :-1]).abs().max()
    assert diff > 1e-3


# ── Known leaks in frozen historical experiment scripts ─────────────────────
# These scripts produced the reported numbers and are intentionally not
# edited.  strict xfail => the suite turns red if someone "fixes" one without
# updating the README erratum.

def _load_functions(script):
    """Exec only the top-level function defs of an experiment script."""
    path = EXPERIMENTS / script
    tree = ast.parse(path.read_text(encoding="utf-8"))
    ns = dict(torch=torch, F=F, math=math)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            # annotations deferred: scripts annotate with names we don't import
            code = compile(ast.Module([node], []), str(path), "exec",
                           flags=__future__.annotations.compiler_flag)
            exec(code, ns)
    return ns


def test_exp24_selective_scan_is_causal():
    scan = _load_functions("24_fluid_ssm.py")["selective_scan"]
    A = torch.rand(B, L, 8) * 0.9 + 0j
    b = torch.randn(B, L, 8) + 0j
    b2 = b.clone()
    b2[:, -1] += 5.0
    assert (scan(A, b2)[:, :-1] - scan(A, b)[:, :-1]).abs().max() < ATOL


def test_exp21_fft_causal_conv_is_causal():
    conv = _load_functions("21_fft_advection_s_scale.py")["fft_causal_conv"]
    kernel = torch.randn(L)
    # float32 FFT round-off is ~1e-6 here; a real leak would be O(1).
    assert _future_leak(lambda t: conv(t, kernel), torch.randn(B, L, D)) < 1e-4


@pytest.mark.xfail(strict=True, reason="historical: periodic FFT pressure sees the future")
@pytest.mark.parametrize("script", ["10_fluidlm_faircompare.py", "12_ablation_alpha_pscale.py"])
def test_historical_spectral_pressure_is_causal(script):
    fn = _load_functions(script)["spectral_pressure"]
    adv = torch.randn(1, L, D)
    alpha = torch.tensor(1.0)
    assert _future_leak(lambda t: fn(t, alpha).unsqueeze(-1).expand(-1, -1, 1), adv) < ATOL
