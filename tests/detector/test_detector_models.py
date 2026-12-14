"""MSCAM, C2f_iRMB, their registration with ultralytics, and the five models of the ablation table."""
import copy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import ultralytics
from helpers import ROOT, read_config, requires_upstream
from ultralytics.nn.modules import C2f
from ultralytics.nn.tasks import DetectionModel, yaml_model_load

MODELS = ROOT / "lytrack" / "detector" / "models"
SWITCHES = {  # Model k -> overrides of configs/lytracknet.yaml (Table tab:ablation)
    1: ["detector.p2=false", "detector.mscam=false", "detector.c2f_irmb=false"],
    2: ["detector.p2=true", "detector.mscam=false", "detector.c2f_irmb=false"],
    3: ["detector.p2=true", "detector.mscam=true", "detector.c2f_irmb=false"],
    4: ["detector.p2=true", "detector.mscam=false", "detector.c2f_irmb=true"],
    5: ["detector.p2=true", "detector.mscam=true", "detector.c2f_irmb=true"],
}
CONFIGS = {  # Model k -> (ablation configuration in configs/detector, model YAML)
    1: ("m1_yolov8s", "yolov8s-m1.yaml"),
    2: ("m2_yolov8s_p2", "yolov8s-p2-m2.yaml"),
    3: ("m3_yolov8s_p2_mscam", "yolov8s-p2-mscam-m3.yaml"),
    4: ("m4_yolov8s_p2_irmb", "yolov8s-p2-irmb-m4.yaml"),
    5: ("m5_lyfocusdet", "yolov8s-p2-mscam-irmb-m5.yaml"),
}
# Parameters of the five models as the package builds them (nc = 1). A change means that a
# model YAML, the registration or a block changed; see work/detector_topology.md.
PARAMETERS = {1: 11_135_987, 2: 10_637_236, 3: 13_948_950, 4: 9_418_228, 5: 12_729_942}
STRIDES = {1: [8.0, 16.0, 32.0]}
STRIDES.update({k: [4.0, 8.0, 16.0, 32.0] for k in (2, 3, 4, 5)})
def needs_blocks(test):
    """Skip unless both fetched repositories are present."""
    return requires_upstream("EMCAD")(requires_upstream("EMO")(test))


def _build(k, extra=()):
    import lytrack.detector as detector

    return detector.build_model(read_config(SWITCHES[k] + list(extra)))


def _n_params(model):
    return sum(p.numel() for p in model.parameters())


def _kinds(net):
    return [type(layer).__name__ for layer in net.model]


# ---------------------------------------------------------------- C2f_iRMB and MSCAM


@requires_upstream("EMO")
def test_c2f_irmb_keeps_the_c2f_shell():
    """``C2f_iRMB`` keeps the split/merge of ``C2f``; every bottleneck became one iRMB block."""
    from lytrack.detector import modules, upstream

    torch.manual_seed(0)
    for c1, c2, n, shortcut in ((128, 64, 1, True), (256, 128, 2, True), (128, 128, 3, False)):
        block, reference = modules.C2f_iRMB(c1, c2, n, shortcut), C2f(c1, c2, n, shortcut)
        assert [p.shape for p in block.cv1.parameters()] == [p.shape for p in reference.cv1.parameters()]
        assert [p.shape for p in block.cv2.parameters()] == [p.shape for p in reference.cv2.parameters()]
        assert len(block.m) == n and all(isinstance(inner, upstream.iRMB) for inner in block.m)
        assert all(inner.has_skip is shortcut for inner in block.m)  # shortcut = the outer residual of Eq. (6)
        assert all(inner.v.conv.in_channels == block.c for inner in block.m)
        out = block(torch.randn(2, c1, 20, 16))
        assert out.shape == (2, c2, 20, 16) and torch.isfinite(out).all()


@requires_upstream("EMO")
def test_c2f_irmb_residual_paths():
    """With zeroed projections, an iRMB with its residual passes its input through and one without gives
    zero; the block then reduces to the ``C2f`` split and merge, which is computed here by hand."""
    from lytrack.detector import modules

    torch.manual_seed(1)
    x = torch.randn(2, 128, 12, 12)
    for shortcut in (True, False):
        block = modules.C2f_iRMB(128, 64, 2, shortcut).eval()
        for inner in block.m:
            torch.nn.init.zeros_(inner.proj.conv.weight)
        with torch.no_grad():
            got = block(x)
            first, second = block.cv1(x).chunk(2, 1)
            chain = second if shortcut else torch.zeros_like(second)  # what the two blocks hand on
            expected = block.cv2(torch.cat([first, second, chain, chain], dim=1))
        assert got.shape == (2, 64, 12, 12)
        torch.testing.assert_close(got, expected)
    block = modules.C2f_iRMB(128, 64, 2, True).eval()
    with torch.no_grad():
        first, second = block.cv1(x).chunk(2, 1)
        shell = block.cv2(torch.cat([first, second, second, second], dim=1))
    assert not torch.allclose(block(x), shell, atol=1e-4)  # the iRMB blocks do change the output


@requires_upstream("EMCAD")
def test_mscam_is_mscb_of_sab_of_cab():
    """Eq. (1), computed with independent instances of the three upstream blocks that carry MSCAM's weights."""
    from lytrack.detector import modules, upstream

    torch.manual_seed(2)
    block = modules.MSCAM(64).eval()
    x = torch.randn(2, 64, 16, 12)
    cab, sab = upstream.CAB(64).eval(), upstream.SAB().eval()  # independent instances, the options of MSCAM
    mscb = upstream.MSCB(64, 64, 1, expansion_factor=block.mscb.ex_channels // 64).eval()
    cab.load_state_dict(block.cab.state_dict())
    sab.load_state_dict(block.sab.state_dict())
    mscb.load_state_dict(block.mscb.state_dict())
    with torch.no_grad():
        got = block(x)
        channel = cab(x) * x  # Eq. (2)
        spatial = sab(channel) * channel  # Eq. (3)
        expected = mscb(spatial)  # Eq. (4), (5)
        wrong_order = cab(x) * mscb(sab(x) * x)  # the same blocks cascaded in another order
    assert got.shape == x.shape
    assert isinstance(block.mscb, upstream.MSCB) and isinstance(block.cab, upstream.CAB)
    torch.testing.assert_close(got, expected)
    assert not torch.allclose(got, wrong_order, atol=1e-4)


def test_mscam_signature_guards():
    from lytrack.detector import modules

    with pytest.raises(ValueError, match="keeps the channel count"):
        modules.MSCAM(16, 32)
    with pytest.raises(ValueError, match="repeat count"):
        modules.MSCAM(16, 16, n=2)


# ---------------------------------------------------------------- registration


def test_layers_are_registered_with_ultralytics():
    from ultralytics.nn import tasks

    from lytrack.detector import modules, register

    assert tasks.MSCAM is modules.MSCAM and tasks.C2f_iRMB is modules.C2f_iRMB
    assert tasks.parse_model is register.parse_model
    assert register.LAYERS == {"MSCAM": modules.MSCAM, "C2f_iRMB": modules.C2f_iRMB}


@needs_blocks
def test_parse_model_places_registered_layers():
    """A YAML may mix ``C2f`` and ``C2f_iRMB``. ultralytics' own parser does the channel arithmetic
    (width 0.5, depth 0.33) and the ``MSCAM`` line repeats the channels of the layer before it."""
    import lytrack.detector  # noqa: F401  importing the package is what registers the layers

    yaml = {
        "nc": 1,
        "scale": "s",
        "scales": {"s": [0.33, 0.5, 1024]},
        "backbone": [
            [-1, 1, "Conv", [64, 3, 2]],
            [-1, 6, "C2f_iRMB", [128, True]],
            [-1, 1, "Conv", [256, 3, 2]],
            [-1, 6, "C2f", [256, True]],
            [-1, 1, "Conv", [512, 3, 2]],
            [-1, 3, "C2f_iRMB", [512]],
            [-1, 1, "SPPF", [512, 5]],
            [-1, 1, "MSCAM", [512]],
        ],
        "head": [[[-1], 1, "Detect", [1]]],
    }
    net = DetectionModel(yaml, verbose=False)
    assert _kinds(net) == ["Conv", "C2f_iRMB", "Conv", "C2f", "Conv", "C2f_iRMB", "SPPF", "MSCAM", "Detect"]
    assert [layer.type for layer in net.model] == [
        "ultralytics.nn.modules.conv.Conv",
        "lytrack.detector.modules.C2f_iRMB",
        "ultralytics.nn.modules.conv.Conv",
        "ultralytics.nn.modules.block.C2f",
        "ultralytics.nn.modules.conv.Conv",
        "lytrack.detector.modules.C2f_iRMB",
        "ultralytics.nn.modules.block.SPPF",
        "lytrack.detector.modules.MSCAM",
        "ultralytics.nn.modules.head.Detect",
    ]
    assert net.model[1].cv2.conv.out_channels == 64 and net.model[1].cv1.conv.in_channels == 32
    assert len(net.model[1].m) == 2 and len(net.model[3].m) == 2 and len(net.model[5].m) == 1  # repeats x 0.33
    assert net.model[7].mscb.pconv1[0].in_channels == 256  # 512 x width 0.5: what SPPF outputs
    assert yaml["backbone"][1][2] == "C2f_iRMB"  # the caller's dictionary is left as it is
    out = net(torch.zeros(1, 3, 64, 64))  # training mode: decoded boxes, class scores and the feature maps
    assert torch.isfinite(out["boxes"]).all() and torch.isfinite(out["scores"]).all()
    assert [tuple(f.shape) for f in out["feats"]] == [(1, 256, 8, 8)]  # what SPPF and MSCAM output: 512 x 0.5, 64 / 8


def test_parse_model_leaves_stock_yaml_to_ultralytics():
    net = DetectionModel(yaml_model_load(MODELS / "yolov8s-m1.yaml"), verbose=False)
    assert _kinds(net) == [
        "Conv", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "SPPF", "Upsample", "Concat", "C2f",
        "Upsample", "Concat", "C2f", "Conv", "Concat", "C2f", "Conv", "Concat", "C2f", "Detect",
    ]


# ---------------------------------------------------------------- the five models


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_ablation_config_selects_its_model(k):
    import lytrack.detector as detector
    from lytrack.config import load_config

    config, yaml_name = CONFIGS[k]
    cfg = load_config(ROOT / "configs" / "detector" / f"{config}.yaml")
    assert detector.model_file(cfg).name == yaml_name
    for key, value in zip(("p2", "mscam", "c2f_irmb"), (k >= 2, k in (3, 5), k >= 4)):
        assert bool(cfg.detector[key]) is value
    assert cfg.detector.train.epochs == 300 and cfg.detector.train.batch == 16 and cfg.detector.train.lr0 == 0.001
    assert cfg.detector.train.momentum == 0.937 and cfg.detector.train.weight_decay == 0.0005  # IV-A2


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
@needs_blocks
def test_model_k_parameters_and_strides(k):
    model = _build(k)
    assert _n_params(model) == PARAMETERS[k]
    assert model.model.stride.tolist() == STRIDES[k]
    assert model.task == "detect" and model.model.yaml["nc"] == 1


@needs_blocks
def test_parameter_counts_across_the_switches():
    """Model 5 (LyFocusDet) has more parameters than Models 1, 2 and 4 and lies within 3 % of the
    13.1 M the paper reports. Model 3 (P2 + MSCAM) has more than Model 5: iRMB blocks are
    lighter than the C2f bottlenecks they replace, so C2f_iRMB takes parameters away."""
    params = {k: _n_params(_build(k)) for k in (1, 2, 3, 4, 5)}
    assert params[5] > params[1] > params[2] > params[4]
    assert params[3] > params[5]
    assert abs(params[5] - 13.1e6) < 0.4e6
    assert abs(params[1] - 11.2e6) < 0.1e6  # YOLOv8s, as in the paper


@needs_blocks
def test_m1_and_m2_are_ultralytics_yolov8s_and_yolov8s_p2():
    """The baseline and the P2 variant differ from ultralytics' own YAMLs only in the class count."""
    stock_dir = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "v8"
    for k, stock in ((1, "yolov8s.yaml"), (2, "yolov8-p2.yaml")):
        mine = DetectionModel(dict(yaml_model_load(MODELS / CONFIGS[k][1]), nc=80), verbose=False)
        theirs = DetectionModel(dict(yaml_model_load(stock_dir / stock), scale="s", nc=80), verbose=False)
        assert _n_params(mine) == _n_params(theirs)
        assert _kinds(mine) == _kinds(theirs)
        assert [layer.f for layer in mine.model] == [layer.f for layer in theirs.model]  # same wiring


@needs_blocks
def test_forward_once():
    """Model 5 runs once and detects on P2 to P5 (160 x 160 for P2 at 640, so 80 x 80 at 320)."""
    net = _build(5).model.eval()
    with torch.no_grad():
        decoded, extra = net(torch.randn(1, 3, 320, 320))
    features = extra["feats"]  # ultralytics returns the decoded boxes and the four feature maps
    assert [tuple(f.shape) for f in features] == [(1, 64, 80, 80), (1, 128, 40, 40), (1, 256, 20, 20), (1, 512, 10, 10)]
    assert decoded.shape == (1, 5, 80 * 80 + 40 * 40 + 20 * 20 + 10 * 10)  # x, y, w, h and one class score
    assert torch.isfinite(decoded).all()
    kinds = _kinds(net)
    assert kinds[:11] == ["Conv", "Conv", "C2f_iRMB", "Conv", "C2f_iRMB", "Conv", "C2f_iRMB", "Conv", "C2f_iRMB", "SPPF", "MSCAM"]
    assert kinds.count("C2f_iRMB") == 10 and kinds.count("C2f") == 0 and kinds.count("MSCAM") == 1  # Fig. 3
    assert net.model[27].f == [-1, 9]  # the last Concat takes the SPPF output, not MSCAM's


@needs_blocks
def test_save_and_reload(tmp_path):
    """A saved Model 5 names this package's classes only: it reloads after ``import lytrack.detector``,
    gives the same output, and a fresh interpreter finds the classes through the checkpoint."""
    from ultralytics import YOLO

    net = _build(5).model.eval()
    path = tmp_path / "lyfocusdet.pt"
    torch.save({"model": copy.deepcopy(net).half()}, path)
    reloaded = YOLO(str(path))
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        before = net(x)[0]
        after = reloaded.model.float().eval()(x)[0]
    torch.testing.assert_close(before, after, rtol=1e-2, atol=1e-3)
    assert type(reloaded.model.model[2]) is type(net.model[2]) and type(reloaded.model.model[10]) is type(net.model[10])
    assert _n_params(reloaded) == PARAMETERS[5]
    code = "import sys; from ultralytics import YOLO; m = YOLO(sys.argv[1]); print(sum(p.numel() for p in m.model.parameters()))"
    run = subprocess.run(
        [sys.executable, "-c", code, str(path)], cwd=str(ROOT), capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == str(PARAMETERS[5])


def test_unknown_switch_combination_is_an_error():
    import lytrack.detector as detector

    with pytest.raises(ValueError, match="no model YAML"):
        detector.model_file(read_config(["detector.p2=false", "detector.mscam=true", "detector.c2f_irmb=true"]))
    with pytest.raises(FileNotFoundError):
        detector.build_model(read_config(["detector.model=does_not_exist.yaml"]))
    cfg = read_config(["detector.model=lytrack/detector/models/yolov8s-m1.yaml"])
    assert detector.model_file(cfg).name == "yolov8s-m1.yaml"
    assert detector.model_file(read_config()).name == CONFIGS[5][1]  # the default switches give LyFocusDet


@pytest.mark.parametrize("k", [1, 5])
@needs_blocks
def test_complexity_reports_both_flop_numbers(k):
    """``gflops`` is thop on the 640 x 640 input. ``gflops_info`` is what ``model.info()`` prints;
    it agrees for Model 1 and is far too high for Model 5, whose window attention is padded on
    the stride-sized input that ultralytics profiles (see work/detector_topology.md)."""
    import lytrack.detector as detector

    numbers = detector.complexity(_build(k))
    assert numbers["params"] == PARAMETERS[k]
    if k == 1:
        assert numbers["gflops"] == pytest.approx(numbers["gflops_info"], rel=1e-6)
        assert numbers["gflops"] == pytest.approx(28.6, abs=0.1)
    else:
        assert numbers["gflops"] == pytest.approx(36.7, abs=0.6)  # the paper: 36.0
        assert numbers["gflops_info"] > 2.4 * numbers["gflops"]  # 92.7 against 36.7
