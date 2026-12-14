"""The adapted EMCAD and EMO blocks: shapes, agreement with a direct call of the upstream code, and the equations."""
import importlib.util
import pickle
import sys
import types
from pathlib import Path

import pytest
import torch
import lytrack
from helpers import THIRD_PARTY, requires_upstream


def _by_path(name: str, relative: str):
    """Load an upstream file straight from its path, independently of lytrack.detector.upstream."""
    spec = importlib.util.spec_from_file_location(f"_direct_{name}", THIRD_PARTY / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same_weights(adapted, direct):
    direct.load_state_dict(adapted.state_dict())
    return adapted.eval(), direct.eval()


@pytest.mark.parametrize(
    "name, build, shape",
    [
        ("CAB", lambda cls, c: cls(c, c), (2, 32, 1, 1)),
        ("SAB", lambda cls, c: cls(), (2, 1, 12, 9)),
        ("MSDC", lambda cls, c: cls(c, [1, 3, 5], 1), None),
        ("MSCB", lambda cls, c: cls(c, c, 1), (2, 32, 12, 9)),
    ],
)
@requires_upstream("EMCAD")
def test_emcad_block_matches_direct_upstream(name, build, shape):
    from lytrack.detector import upstream

    torch.manual_seed(0)
    x = torch.randn(2, 32, 12, 9)
    adapted = build(getattr(upstream, name), 32)
    direct = build(getattr(_by_path("emcad", "EMCAD/lib/decoders.py"), name), 32)
    adapted, direct = _same_weights(adapted, direct)
    with torch.no_grad():
        mine, theirs = adapted(x), direct(x)
    if name == "MSDC":  # Eq. (5): one depthwise branch per kernel size
        assert [tuple(out.shape) for out in mine] == [(2, 32, 12, 9)] * 3
        for a, b in zip(mine, theirs):
            torch.testing.assert_close(a, b)
    else:
        assert tuple(mine.shape) == shape
        torch.testing.assert_close(mine, theirs)


@requires_upstream("EMCAD")
def test_cab_and_sab_are_the_equations():
    """CAB returns the channel weights of Eq. (2) and SAB the spatial weights of Eq. (3)."""
    from lytrack.detector import upstream

    torch.manual_seed(1)
    x = torch.randn(2, 64, 10, 8)
    cab, sab = upstream.CAB(64).eval(), upstream.SAB().eval()
    with torch.no_grad():
        weights, attention = cab(x), sab(x)

        def shared(pooled):  # C2(R(C1(P(x)))) of Eq. (2)
            return cab.fc2(cab.activation(cab.fc1(pooled)))

        expected_cab = torch.sigmoid(shared(x.mean((2, 3), keepdim=True)) + shared(x.amax((2, 3), keepdim=True)))
        together = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        expected_sab = torch.sigmoid(sab.conv(together))
    assert weights.shape == (2, 64, 1, 1) and attention.shape == (2, 1, 10, 8)
    for value in (weights, attention):
        assert 0 <= value.min() and value.max() <= 1
    torch.testing.assert_close(weights, expected_cab)
    torch.testing.assert_close(attention, expected_sab)
    assert sab.conv.kernel_size == (7, 7) and sab.conv.in_channels == 2  # L_KC of Eq. (3)
    assert cab.fc1.in_channels == 64 and cab.fc1.out_channels == 4  # ratio 16, as EMCAD


def _shuffle(x, groups):
    batch, channels, height, width = x.shape
    x = x.view(batch, groups, channels // groups, height, width).transpose(1, 2)
    return x.reshape(batch, channels, height, width)


@requires_upstream("EMCAD")
def test_mscb_is_the_equation_with_its_shortcut():
    """Eq. (4): x + BN(PWC2(CS(MSDC(R6(BN(PWC1(x))))))), with MSDC the sum of Eq. (5)."""
    from lytrack.detector import upstream

    torch.manual_seed(2)
    block = upstream.MSCB(48, 48, 1).eval()
    x = torch.randn(2, 48, 9, 9)
    with torch.no_grad():
        got = block(x)
        expanded = block.pconv1(x)  # PWC_1, BN, ReLU6
        branches = block.msdc(expanded)  # DWC_1, DWC_3 and DWC_5, all of them on `expanded`
        summed = branches[0] + branches[1] + branches[2]  # Eq. (5)
        expected = x + block.pconv2(_shuffle(summed, 48))
        chained = branches[0]  # a wrong MSDC: the branches run one after the other
        for branch in block.msdc.dwconvs[1:]:
            chained = branch(chained)
        wrong = x + block.pconv2(_shuffle(chained, 48))
    assert got.shape == x.shape
    torch.testing.assert_close(got, expected)
    assert not torch.allclose(got, wrong, atol=1e-3)
    assert [tuple(conv[0].kernel_size) for conv in block.msdc.dwconvs] == [(1, 1), (3, 3), (5, 5)]
    assert all(conv[0].groups == 96 for conv in block.msdc.dwconvs)  # depthwise on the 2 x 48 expanded channels


def _direct_emo():
    """EMO's model/emo.py loaded by path; only the timm compatibility and the ``model`` name are lent to it."""
    from lytrack.detector import upstream

    upstream._timm_compatibility()
    package = types.ModuleType("model")
    package.MODEL = _by_path("emo_registry", "EMO/util/registry.py").Registry("Model")
    package.basic_modules = _by_path("emo_basic", "EMO/model/basic_modules.py")
    lent = {"model": package, "model.basic_modules": package.basic_modules}
    previous = {key: sys.modules.get(key) for key in lent}
    sys.modules.update(lent)
    try:
        return _by_path("emo", "EMO/model/emo.py")
    finally:
        for key, module in previous.items():
            sys.modules.pop(key, None) if module is None else sys.modules.__setitem__(key, module)


@pytest.mark.parametrize("shape", [(2, 64, 20, 20), (1, 32, 15, 9)])
@requires_upstream("EMO")
def test_irmb_matches_direct_upstream(shape):
    from lytrack.detector import upstream

    torch.manual_seed(3)
    x = torch.randn(*shape)
    kwargs = dict(exp_ratio=2.0, dim_head=32, window_size=7)
    adapted, direct = _same_weights(
        upstream.iRMB(shape[1], shape[1], **kwargs), _direct_emo().iRMB(shape[1], shape[1], **kwargs)
    )
    with torch.no_grad():
        mine, theirs = adapted(x), direct(x)
    assert mine.shape == x.shape
    torch.testing.assert_close(mine, theirs)


@requires_upstream("EMO")
def test_irmb_is_equation_six():
    """Eq. (6): softmax(QK^T / sqrt(d_k)) V with Q = K = X and V = Expand(X), then the depthwise
    convolution with its own skip, the projection and the outer residual. One window: no padding."""
    from lytrack.detector import upstream

    torch.manual_seed(4)
    dim, side = 32, 4
    block = upstream.iRMB(dim, dim, exp_ratio=2.0, dim_head=32, window_size=side, has_skip=True).eval()
    x = torch.randn(1, dim, side, side)
    tokens = side * side
    with torch.no_grad():
        got = block(x)
        normalized = block.norm(x)
        qk = block.qk(normalized)  # Q and K are the two halves of one 1 x 1 convolution
        tokens_of = lambda t: t.permute(0, 2, 3, 1).reshape(1, tokens, t.shape[1])  # noqa: E731  (b, c, h, w) -> (b, h w, c)
        q, k = tokens_of(qk[:, :dim]), tokens_of(qk[:, dim:])
        value = tokens_of(block.v(normalized))  # Expand(X)
        attended = (torch.softmax(q @ k.transpose(1, 2) / dim**0.5, dim=-1) @ value)
        attended = attended.reshape(1, side, side, 2 * dim).permute(0, 3, 1, 2)
        inner = block.conv_local(attended) + attended  # 3 x 3 DW-Conv and its skip connection
        expected = x + block.proj(inner)  # 1 x 1 projection, outer residual
        no_residual = (block.proj(inner),)
    assert got.shape == x.shape
    torch.testing.assert_close(got, expected)
    assert block.conv_local.conv.groups == 2 * dim and block.conv_local.conv.kernel_size == (3, 3)
    assert block.proj.conv.kernel_size == (1, 1) and block.v.conv.out_channels == 2 * dim
    assert not torch.allclose(got, no_residual[0])  # the outer residual carries x, it is not a no-op


@requires_upstream("EMCAD")
@requires_upstream("EMO")
def test_upstream_classes_do_not_occupy_generic_names():
    """The repositories' ``lib`` and ``model`` packages stay out of ``sys.modules``, the code is not
    copied into the package, and a saved model names this package's adapter module."""
    from lytrack.detector import upstream

    for name in ("model", "lib", "model.emo", "lib.decoders"):
        assert name not in sys.modules
    for block in ("CAB", "SAB", "MSDC", "MSCB", "iRMB"):
        cls = getattr(upstream, block)
        assert cls.__module__ == "lytrack.detector.upstream"
        assert pickle.dumps(cls).startswith(b"\x80\x04\x95") and b"lytrack.detector.upstream" in pickle.dumps(cls)
    root = upstream.third_party_root()
    assert (root / "EMCAD" / "lib" / "decoders.py").is_file() and (root / "EMO" / "model" / "emo.py").is_file()
    package = Path(lytrack.__file__).resolve().parent
    assert not [path for path in package.rglob("*.py") if path.name in {"decoders.py", "emo.py", "basic_modules.py"}]
