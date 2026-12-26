"""Offline regressions: no camera, checkpoints, downloads or GUI."""

import hashlib
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import focusguard as fg


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("mode", fg.MODES)
def test_detect_filters_at_mode_threshold_and_normalizes_output(mode):
    threshold = fg.CONF[mode]
    boxes = torch.tensor([[1.4, 2, 8.9, 9], [3, 4, 6, 7]])
    labels = torch.tensor([1, 0])
    scores = torch.tensor([threshold, threshold - 0.01], dtype=torch.float64)
    names = ["person", "cell phone"]

    def fake_model(_frame, **kwargs):
        if mode == "yolo":
            assert kwargs["conf"] == threshold
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=boxes, cls=labels, conf=scores), names=names)]
        return [{"boxes": boxes, "labels": labels, "scores": scores}]

    detectors = fg.Detectors()
    detectors.device = "cpu"
    detectors._models[mode] = fake_model, names
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    assert detectors.detect(mode, frame) == [((1, 2, 8, 9), "cell phone", threshold)]


def test_draw_red_phone_green_other_and_labels(monkeypatch):
    frame = np.zeros((90, 90, 3), dtype=np.uint8)
    captions = []
    monkeypatch.setattr(fg.cv2, "putText", lambda _, text, pos, font, size, color, width: captions.append((text, pos, color)))
    fg.draw(frame, [((5, 7, 20, 20), fg.PHONE, 0.95), ((35, 40, 55, 60), "person", 0.7)])
    assert tuple(frame[7, 5]) == (0, 0, 255)
    assert tuple(frame[40, 35]) == (0, 255, 0)
    assert captions == [("cell phone 0.95", (5, 15), (0, 0, 255)), ("person 0.70", (35, 32), (0, 255, 0))]


def test_latency_summary_interpolates_tail_and_uses_total_time_for_fps():
    # Five samples, including a stall. P95 falls 80% of the way from 4 to 10.
    assert fg.latency_summary([10, 2, 4, 1, 3]) == pytest.approx((3, 8.8, 250))
    assert fg.latency_summary([4]) == pytest.approx((4, 4, 250))
    assert fg.latency_summary([4, 2]) == pytest.approx((3, 3.9, 1000 / 3))


def test_weight_paths_follow_loaded_checkpoint_and_torchvision_cache(monkeypatch, tmp_path):
    weights = SimpleNamespace(url="https://example.invalid/models/variant-7.pth", meta={"categories": []})
    fake_builder = lambda weights: torch.nn.Identity()
    monkeypatch.setattr(fg.tvd, "ssd300_vgg16", fake_builder)
    monkeypatch.setattr(fg.tvd, "SSD300_VGG16_Weights", SimpleNamespace(DEFAULT=weights))
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    yolo_path = tmp_path / "weights" / "resolved.pt"
    monkeypatch.setattr(fg, "YOLO", lambda _: SimpleNamespace(ckpt_path=str(yolo_path)))
    detectors = fg.Detectors()
    detectors._get("yolo")
    detectors._get("ssd")
    assert Path(detectors.weight_path("yolo")) == yolo_path
    assert Path(detectors.weight_path("ssd")) == tmp_path / "checkpoints" / "variant-7.pth"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_benchmark_rotates_order_reuses_frames_and_reports_observed_shapes_and_weights(monkeypatch, tmp_path, capsys, device):
    frames = [np.zeros((h, 20, 3), dtype=np.uint8) for h in (11, 13)]
    frame_ids = {id(frame): i for i, frame in enumerate(frames)}
    reads = iter([(True, frame) for frame in frames] + [(False, None)])
    released = []
    monkeypatch.setattr(fg, "open_source", lambda _: SimpleNamespace(read=lambda: next(reads), release=lambda: released.append(True)))
    detectors = fg.Detectors()
    detectors.device = device
    calls = []
    sync_at_call = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: sync_at_call.append(len(calls)))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock GPU")
    paths = {mode: tmp_path / f"{mode}.pt" for mode in fg.MODES}
    networks = {mode: torch.nn.Identity() for mode in fg.MODES}
    for mode in fg.MODES:
        paths[mode].write_bytes(mode.encode())
        detectors._models[mode] = SimpleNamespace(model=networks[mode], backbone=networks[mode]), None
    monkeypatch.setattr(detectors, "weight_path", paths.__getitem__)

    def fake_detect(mode, frame):
        i = frame_ids[id(frame)]
        calls.append((mode, i))
        if len(calls) > 30:
            assert not networks[mode]._forward_pre_hooks  # No instrumentation inside timed calls.
        # Tensor dims AFTER fake preprocessing; distinct from the captured frame.
        if calls == [("yolo", 0)]:
            networks[mode](torch.empty(1, 3, 99, 99))  # predictor setup, not a measured input
        networks[mode](torch.empty(1, 3, 4 + i, 8 + fg.MODES.index(mode)))
        return [object()] * i

    monkeypatch.setattr(detectors, "detect", fake_detect)
    monkeypatch.setattr(fg, "Detectors", lambda: detectors)
    ticks = count()
    monkeypatch.setattr(fg.time, "perf_counter", lambda: next(ticks) / 1000)
    fg.run_benchmark("synthetic", 50)
    report = capsys.readouterr().out
    assert released == [True]
    # Ten untimed warm-ups per model, even for a two-frame clip.
    for j, mode in enumerate(fg.MODES):
        warmup = calls[j * 10:(j + 1) * 10]
        assert len(warmup) == 10 and all(m == mode for m, _ in warmup)
        assert {i for _, i in warmup} == {0, 1}
    assert calls[30:] == [(m, i) for order in (("yolo", "ssd", "rcnn"), ("ssd", "rcnn", "yolo"),
                                               ("rcnn", "yolo", "ssd")) for m in order for i in (0, 1)]
    # Fence pending warm-up work and each prediction, including empty predictions.
    assert sync_at_call == (list(range(30, 49)) if device == "cuda" else [])
    assert "2 frames" in report and "3 passes" in report
    assert "Median" in report and "p95" in report and "FPS" in report
    for j, mode in enumerate(fg.MODES):
        assert f"{8+j}x4" in report and f"{8+j}x5" in report
        assert paths[mode].name in report and hashlib.sha256(mode.encode()).hexdigest() in report
    assert "99x99" not in report and str(tmp_path) not in report
    assert report.count("| 1.0 | 1.0 | 1000.0 | 0.5 |") == 3
    for package in ("Python", "torchvision", "torch", "ultralytics", "OpenCV"):
        assert package in report
