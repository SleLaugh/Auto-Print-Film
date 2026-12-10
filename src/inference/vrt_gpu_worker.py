"""外部 Python 进程使用 CuPy/CUDA 渲染正式 VRT，逐帧写入调用方私有文件。"""

import ctypes
from importlib import metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk


def load_cupy():
    dependency_path = os.environ.get("GPU_INPUT_CUPY_PATH")
    if dependency_path:
        sys.path.insert(0, str(Path(dependency_path).expanduser()))
    import cupy as cp

    # Linux 的 NVIDIA pip 环境可把 NVRTC 安装在私有目录，动态加载器默认找不到。
    if sys.platform.startswith("linux"):
        major = cp.cuda.runtime.runtimeGetVersion() // 1000
        try:
            package = metadata.distribution(f"nvidia-cuda-nvrtc-cu{major}")
        except metadata.PackageNotFoundError:
            pass
        else:
            library = package.locate_file(f"nvidia/cuda_nvrtc/lib/libnvrtc.so.{major}")
            if library.is_file():
                ctypes.CDLL(str(library))
    return cp


def write_frames(image_path, job, destination):
    cp = load_cupy()
    code = Path(__file__).with_name("vrt_bone.cu").read_text(encoding="utf-8")
    module = cp.RawModule(code=code, options=("--fmad=false",))
    sample = module.get_function("sample_grid")
    composite = module.get_function("composite")
    image = sitk.ReadImage(image_path)
    volume = cp.asarray(sitk.GetArrayViewFromImage(image), dtype=cp.float32)
    dimensions = tuple(np.int32(value) for value in image.GetSize())
    size, intervals = job["size"], job["intervals"]
    layer_count = intervals + 1
    slab = min(32, layer_count)
    shape = (size, size)
    layers = cp.empty((slab + 2, *shape), dtype=cp.float32)
    intensities = cp.empty(shape, dtype=cp.float32)
    remaining = cp.empty_like(intensities)
    coefficients = tuple(np.float32(job[k]) for k in ("depth_step", "gradient_scale", "threshold"))
    threads = 256
    plane = size * size
    with open(destination, "wb") as stream:
        for matrix in job["maps"]:
            transform = cp.asarray(matrix, dtype=cp.float64)
            intensities.fill(0)
            remaining.fill(1)
            for start in range(0, layer_count, slab):
                end = min(start + slab, layer_count)
                first = max(start - 1, 0)
                count = min(end + 1, layer_count) - first
                sample(((plane * count + threads - 1) // threads,), (threads,),
                       (volume, *dimensions, transform, np.int32(size), np.int32(first), np.int32(count), layers))
                composite(((plane + threads - 1) // threads,), (threads,),
                          (layers, np.int32(size), np.int32(count), np.int32(start - first),
                           np.int32(end - first), *coefficients, intensities, remaining))
            pixels = cp.clip(cp.rint(intensities), 0, 255).astype(cp.uint8).get()
            stream.write(pixels)
            stream.flush()  # 让父进程能立即看到小矩阵也已完成一帧。
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    print(f"{device.decode()}，{len(job['maps'])} 张，{size} × {size}")


if __name__ == "__main__":
    write_frames(sys.argv[1], json.load(sys.stdin), sys.argv[2])
