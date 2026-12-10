"""Build the application as an executable folder; JSON stays outside the archive."""

from pathlib import Path

root = Path(SPECPATH)
a = Analysis(
    [str(root / "scripts/frozen_entry.py")],
    pathex=[str(root)],
    binaries=[],
    datas=[
        (str(root / "src/inference" / name), "nnunet_adapter")
        for name in (
            "nnunet_export.py", "nnunet_gpu_export.py", "nnunet_gpu_resampling.py",
            "nnunet_s6_adapter.py", "nnunet_s6_input.py", "nnunet_s6_preprocess.py",
            "nnunet_s6_merge.py", "vrt_gpu_worker.py", "vrt_bone.cu",
        )
    ],
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=["torch", "nnunetv2", "tkinter", "IPython", "pytest", "matplotlib"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [("u", None, "OPTION"), ("X utf8", None, "OPTION")],
    exclude_binaries=True,
    name="AutoPrintFilm",
    console=True,
    strip=False,
    upx=False,
    contents_directory="_internal",
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="AutoPrintFilm")
