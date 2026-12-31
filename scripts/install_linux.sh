#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# 受管工作站保留旧安装入口的管理员限制，个人副本使用 ./dev init。
if [[ -e /data/.apf-software-admin && ! -O /data/.apf-software-admin ]]; then
    echo "本机仅管理员可运行此脚本，请在个人项目根目录执行 ./dev init。" >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"

# 创建项目专用虚拟环境，避免污染系统 Python 环境
"$PYTHON_BIN" -m venv .venv
. .venv/bin/activate

# 先升级安装工具，再根据 requirements.txt 安装项目依赖
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

echo "依赖已安装到 .venv"
echo "激活虚拟环境命令: source .venv/bin/activate"
