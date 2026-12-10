"""正式骨骼灰度 VRT 的 GPU 调度，DICOM 写盘继续在主进程完成。"""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time

import numpy as np

from src.core.errors import DependencyError
from src.core.inference_process import stop_process_tree
from src.core.nnunet_command import gpu_adapter_path, nnunet_command_prefix
from src.runtime import external_process_environment
from src.utils import RunLog
from .vrt import camera_axes, formal_sampling_plan, projection_grid, render_views
from .vrt_framing import BONE_THRESHOLD_HU


GPU_IDLE_TIMEOUT_SECONDS = 60.0


def _run_gpu_worker(command, image_path, pixels, job):
    """按已写出的完整帧数监测进展，覆盖启动到进程退出的整个阶段。"""
    frame_bytes = job["size"] ** 2
    total = len(job["maps"])
    args = [*command, str(Path(image_path).absolute()), str(pixels)]
    # 用普通文件传计划和日志，即使子进程一直没有读 stdin 或持续打印也能检查超时。
    with TemporaryFile(dir=pixels.parent) as plan_file, TemporaryFile(dir=pixels.parent) as log:
        plan_file.write(json.dumps(job).encode())
        plan_file.seek(0)
        process = subprocess.Popen(
            args, stdin=plan_file, stdout=log, stderr=subprocess.STDOUT,
            env=external_process_environment(), start_new_session=(os.name == "posix"),
        )
        try:
            deadline = time.monotonic() + GPU_IDLE_TIMEOUT_SECONDS
            completed = 0
            while process.poll() is None:
                try:
                    frames = min(pixels.stat().st_size // frame_bytes, total)
                except FileNotFoundError:
                    frames = 0
                if frames > completed:
                    completed = frames
                    deadline = time.monotonic() + GPU_IDLE_TIMEOUT_SECONDS
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"GPU 连续 {GPU_IDLE_TIMEOUT_SECONDS:g} 秒无进展，已完成 {completed}/{total} 帧"
                    )
                try:
                    process.wait(timeout=min(0.25, remaining))
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            if not stop_process_tree(process):
                RunLog("VRT GPU 已请求终止，未能确认整个进程树退出")
            raise

        length = log.seek(0, os.SEEK_END)
        log.seek(max(0, length - 4096))
        result = subprocess.CompletedProcess(args, process.returncode, stdout=log.read())
        result.check_returncode()
        return result


def sampling_job(image, plan):
    """把每个相机的输出网格换算为源 CT 连续体素坐标，工作 CT 已在源患者物理空间。"""
    formal, resolution = formal_sampling_plan(plan)
    size, pixel_step, intervals, depth_step = projection_grid(image, formal, resolution)
    width = formal["field_mm"]
    half_extent = np.array([width, width, formal.get("depth_mm", width)]) / 2
    center = np.asarray(formal.get("view_center_lps", formal["center_lps"]))
    basis = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    inverse = np.linalg.inv(basis)
    maps = []
    for angle in formal["angles_deg"]:
        axes = camera_axes(formal, angle)
        first = center - axes @ half_extent
        directions = (inverse @ axes) * [pixel_step, pixel_step, depth_step]
        maps.append(np.column_stack((directions, inverse @ (first - image.GetOrigin()))).tolist())
    return dict(size=size, intervals=intervals, depth_step=depth_step,
                gradient_scale=2 * depth_step / pixel_step, threshold=BONE_THRESHOLD_HU, maps=maps)


def render_formal_views(image, plan, image_path, python, output_root):
    """每组独立启动外部 GPU 程序；完整像素通过长度检查后才送入 DICOM 写盘。"""
    if python:
        job = sampling_job(image, plan)
        size = job["size"]
        with ExitStack() as resources:
            try:
                temporary = resources.enter_context(TemporaryDirectory(prefix=".vrt-", dir=output_root))
                pixels = Path(temporary) / "frames.raw"
                script = gpu_adapter_path().with_name("vrt_gpu_worker.py")
                command = nnunet_command_prefix(str(script), python)
                result = _run_gpu_worker(command, image_path, pixels, job)
                stream = resources.enter_context(pixels.open("rb"))
                if os.fstat(stream.fileno()).st_size != size * size * len(job["maps"]):
                    raise OSError("GPU 输出帧长度与计划不一致")
            except (DependencyError, OSError, subprocess.CalledProcessError) as exc:
                detail = exc.stdout if isinstance(exc, subprocess.CalledProcessError) else None
                reason = detail.decode("utf-8", errors="replace").strip()[-1000:] if detail else str(exc)
                RunLog(f"VRT GPU 未完成，整组回退 CPU：{reason}")
            else:
                RunLog(f"VRT GPU 完成：{result.stdout.decode('utf-8', errors='replace').strip()}")
                for _ in job["maps"]:
                    yield np.frombuffer(stream.read(size * size), dtype=np.uint8).reshape(size, size)
                return
    else:
        RunLog("VRT 使用 CPU：未配置外部 nnUNet_python")
    yield from render_views(image, plan)
