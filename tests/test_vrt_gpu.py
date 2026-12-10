"""GPU 后端的完整组发布、CPU 回退与相机网格。"""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk

from src.reconstruction import vrt_gpu
from src.reconstruction.vrt import prepare_vrt_framing, render_views


@pytest.mark.parametrize("resolution,fill", [(None, 0), (64, 0), (64, 80)])
def test_gpu_job_uses_cpu_grid_and_falls_back_on_partial_file(tmp_path, resolution, fill):
    image = sitk.GetImageFromArray(np.pad(np.full((4, 5, 6), 800, np.int16), 3))
    plan = dict(center_lps=[5, 5, 5], axis_lps=[0, 0, 1], initial_direction_lps=[0, 1, 0],
                field_mm=40., angles_deg=[0., 180.], fill_percent=fill)
    if resolution:
        plan["vrt_resolution"] = resolution
    plan = prepare_vrt_framing(image, plan)
    expected = list(render_views(image, plan))
    job = vrt_gpu.sampling_job(image, plan)
    size = len(expected[0])
    assert job["size"] == size
    if fill == 0 and resolution is None:
        assert job["intervals"] == 2 * (size - 1)
    assert len(job["maps"]) == 2
    center = np.asarray(plan["view_center_lps"])
    pixel = np.array([(size-1)/2, (size-1)/2, job["intervals"]/2, 1])
    for matrix in job["maps"]:
        np.testing.assert_allclose(np.asarray(matrix) @ pixel,
                                   image.TransformPhysicalPointToContinuousIndex(center), atol=1e-9)

    def partial(command, image_path, pixels, job):
        pixels.write_bytes(bytes(size * size))
        return vrt_gpu.subprocess.CompletedProcess(command, 0, stdout=b"")
    with patch.object(vrt_gpu, "_run_gpu_worker", side_effect=partial):
        frames = list(vrt_gpu.render_formal_views(image, plan, "source.nii.gz", "python", tmp_path))
    np.testing.assert_array_equal(frames, expected)
    assert not list(tmp_path.iterdir())


def test_complete_gpu_frames_are_published_in_order(tmp_path):
    image = sitk.Image(8, 8, 8, sitk.sitkInt16)
    plan = dict(center_lps=[4, 4, 4], axis_lps=[0, 0, 1], initial_direction_lps=[0, 1, 0],
                field_mm=40., angles_deg=[0., 180.], vrt_resolution=32)

    def complete(command, image_path, pixels, job):
        pixels.write_bytes(bytes([51]) * 1024 + bytes([215]) * 1024)
        return vrt_gpu.subprocess.CompletedProcess(command, 0, stdout=b"GPU")

    with patch.object(vrt_gpu, "_run_gpu_worker", side_effect=complete):
        frames = list(vrt_gpu.render_formal_views(image, plan, "source.nii.gz", "python", tmp_path))
    np.testing.assert_array_equal(frames, np.broadcast_to(np.uint8([51, 215])[:, None, None], (2, 32, 32)))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("resolution,fill", [(None, 0), (80, 80)])
def test_cuda_matches_cpu_with_rotated_anisotropic_ct(tmp_path, resolution, fill):
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA 不可用: {exc}")
    if not devices:
        pytest.skip("当前环境无 CUDA 设备")

    z, y, x = np.indices((31, 28, 25))
    values = np.where((x-10)**2 + (y-15)**2 + (z-14)**2 < 85, 320 + 18*x + 9*y, -950)
    image = sitk.GetImageFromArray(values.astype(np.int16))
    image.SetSpacing((0.7, 1.1, 1.3))
    image.SetOrigin((-10., 32., -83.))
    image.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    path = tmp_path / "work.nrrd"
    sitk.WriteImage(image, str(path))
    plan = dict(center_lps=image.TransformIndexToPhysicalPoint((10, 15, 14)),
                axis_lps=[0., 0.6, 0.8], initial_direction_lps=[1., 0., 0.],
                field_mm=48., angles_deg=[0., 73., 211.], fill_percent=fill)
    if resolution:
        plan["vrt_resolution"] = resolution
    plan = prepare_vrt_framing(image, plan)
    expected = np.stack(list(render_views(image, plan)))
    with patch.object(vrt_gpu, "render_views", side_effect=AssertionError("GPU 执行失败")):
        actual = np.stack(list(vrt_gpu.render_formal_views(image, plan, path, sys.executable, tmp_path)))
    assert expected.max() > 100
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1)


@pytest.mark.parametrize("failure", ["create_directory", "open_pixels", "partial_crash"])
def test_gpu_failures_before_delivery_restart_whole_group(tmp_path, monkeypatch, failure):
    image = sitk.GetImageFromArray(np.pad(np.full((4, 5, 6), 800, np.int16), 3))
    plan = dict(center_lps=[5, 5, 5], axis_lps=[0, 0, 1], initial_direction_lps=[0, 1, 0],
                field_mm=40., angles_deg=[0., 180.], vrt_resolution=32)
    expected = list(render_views(image, plan))
    worker = tmp_path / "vrt_gpu_worker.py"
    worker.write_text(
        "import json, sys\nfrom pathlib import Path\njob = json.load(sys.stdin)\n"
        "pixels = Path(sys.argv[2])\n"
        + ("pixels.write_bytes(bytes([255]) * job['size'] ** 2)\nraise SystemExit(1)\n"
           if failure == "partial_crash" else
           "pixels.write_bytes(bytes([255]) * job['size'] ** 2 * len(job['maps']))\n")
    )
    monkeypatch.setattr(vrt_gpu, "gpu_adapter_path", lambda: worker)
    if failure == "create_directory":
        monkeypatch.setattr(vrt_gpu, "TemporaryDirectory", lambda **kwargs: _deny_access())
    elif failure == "open_pixels":
        original_open = Path.open

        def open_path(path, *args, **kwargs):
            if path.name == "frames.raw":
                _deny_access()
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_path)
    frames = list(vrt_gpu.render_formal_views(image, plan, "source.nii.gz", sys.executable, tmp_path))
    np.testing.assert_array_equal(frames, expected)
    assert not list(tmp_path.glob(".vrt-*"))


def _deny_access():
    raise PermissionError("拒绝访问 GPU 暂存")


@pytest.mark.parametrize("completed_before_stall", [0, 1, 4, None])
def test_gpu_idle_timeout_tracks_completed_frames(tmp_path, monkeypatch, completed_before_stall):
    import os

    image = sitk.GetImageFromArray(np.pad(np.full((4, 5, 6), 800, np.int16), 3))
    plan = dict(center_lps=[5, 5, 5], axis_lps=[0, 0, 1], initial_direction_lps=[0, 1, 0],
                field_mm=40., angles_deg=[0., 90., 180., 270.], vrt_resolution=32)
    expected = list(render_views(image, plan))
    worker = tmp_path / "vrt_gpu_worker.py"
    worker.write_text(
        "import json, os, sys, time\nfrom pathlib import Path\n"
        "job = json.load(sys.stdin)\n"
        "Path(__file__).with_suffix('.pid').write_text(str(os.getpid()))\n"
        f"stall = {completed_before_stall!r}\n"
        "with open(sys.argv[2], 'wb', buffering=0) as frames:\n"
        "    for count in range(len(job['maps']) + 1):\n"
        "        if count == stall:\n"
        "            time.sleep(2)\n"
        "            Path(__file__).with_suffix('.resumed').touch()\n"
        "        if count < len(job['maps']):\n"
        "            time.sleep(0.3)\n"
        "            frames.write(bytes([255]) * job['size']**2)\n"
    )
    monkeypatch.setattr(vrt_gpu, "gpu_adapter_path", lambda: worker)
    monkeypatch.setattr(vrt_gpu, "GPU_IDLE_TIMEOUT_SECONDS", 0.8)
    messages = []
    monkeypatch.setattr(vrt_gpu, "RunLog", messages.append)
    actual = list(vrt_gpu.render_formal_views(image, plan, "source.nii.gz", sys.executable, tmp_path))
    if completed_before_stall is None:
        assert np.all(np.stack(actual) == 255)
        assert any("VRT GPU 完成" in line for line in messages)
    else:
        np.testing.assert_array_equal(actual, expected)
        assert any("回退 CPU" in line and f"{completed_before_stall}/4" in line for line in messages)
        assert not worker.with_suffix(".resumed").exists()
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int(worker.with_suffix(".pid").read_text()), 0)
    assert not list(tmp_path.glob(".vrt-*"))
