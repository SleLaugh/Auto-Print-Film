"""供本机 VS Code 启动 main.py，每次调试分配独立的缓存和输出。"""

import runpy
import sys
import tempfile
from datetime import datetime
from pathlib import Path


def new_run_dirs() -> tuple[Path, Path]:
    """在个人数据盘创建同名的结果和缓存目录，避免并发调试相互清理。"""
    home = Path.home()
    results = home / "result/AutoPrintFilm/debug"
    results.mkdir(parents=True, exist_ok=True, mode=0o700)
    prefix = datetime.now().strftime("%Y%m%d-%H%M%S-")
    output = Path(tempfile.mkdtemp(dir=results, prefix=prefix))
    cache = home / "cache/AutoPrintFilm/debug" / output.name
    cache.mkdir(parents=True, mode=0o700)
    return output, cache


if __name__ == "__main__":
    output, cache = new_run_dirs()
    print(f"本次结果 {output}\n本次缓存 {cache}", flush=True)
    sys.argv.extend(["-o", str(output), "-c", str(cache)])
    # 在当前调试进程执行原入口，保留断点、原生线程初始化和退出状态。
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "main.py"), run_name="__main__")
