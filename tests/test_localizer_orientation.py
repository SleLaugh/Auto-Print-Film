"""验证普通定位图写盘后的实际字形、阅片朝向与最终 IOP。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pydicom
import pytest
import SimpleITK as sitk

from src.models import WindowPreset
from src.reconstruction.dicom import write_localizer_dicom
from src.stages.stage_reconstruction import ReconstructionStage, _LocalizerRender


def _tight_mask(image):
    rows, columns = np.nonzero(image)
    assert len(rows), "定位图边缘缺少可见方向字母"
    return Image.fromarray(np.uint8(image[rows.min():rows.max()+1, columns.min():columns.max()+1]) * 255)


def _read_letter(region):
    # 用独立的大号正向字模识别，倒字、镜像或标错边会改变匹配分数。
    observed = np.asarray(_tight_mask(region).resize((20, 24))) / 255.
    scores = {}
    for letter in "LPHRAF":
        ref = Image.new("L", (52, 52))
        ImageDraw.Draw(ref).text((2, 2), letter, font=ImageFont.load_default(size=43), fill=255)
        shape = np.asarray(_tight_mask(np.asarray(ref) > 127).resize((20, 24))) / 255.
        scores[letter] = np.mean(np.abs(shape - observed))
    return min(scores, key=scores.get)


def _edge_letters(pixels):
    h, w = pixels.shape
    return "".join(_read_letter(cut) for cut in (
        pixels[:h//4, w//4:3*w//4], pixels[h//4:3*h//4, 3*w//4:],
        pixels[3*h//4:, w//4:3*w//4], pixels[h//4:3*h//4, :w//4],
    ))


@pytest.mark.parametrize("iop,edges", [
    ([1, 0, 0, 0, 1, 0], "ALPR"),
    ([1, 0, 0, 0, 0, -1], "HLFR"),
    ([0, 1, 0, 0, 0, -1], "HPFA"),
])
def test_dicom_four_edges_follow_final_orientation(tmp_path, iop, edges):
    source = np.zeros((256, 320), dtype=np.uint16)
    source[120:125, 117:177] = 45918
    image = sitk.GetImageFromArray(source)
    image.SetSpacing((0.9, 1.1))
    # 源扫描标签与传入的实际派生参考系可以不同。
    image.SetMetaData("0020|0037", "0\\1\\0\\0\\0\\1")
    path = tmp_path / "Localizer.dcm"
    write_localizer_dicom(
        image, path, WindowPreset(name="骨窗", window_width=1500, window_center=100),
        "1.2.3", "1.2.4", geometry_metadata={"0020|0032": "10\\20\\30",
                                            "0020|0037": "\\".join(map(str, iop))},
    )
    ds = pydicom.dcmread(path)
    assert _edge_letters(ds.pixel_array > 32767) == edges
    np.testing.assert_array_equal(ds.pixel_array[60:-60, 60:-60], source[60:-60, 60:-60])
    np.testing.assert_allclose(ds.ImageOrientationPatient, iop)
    np.testing.assert_allclose(ds.ImagePositionPatient, [10, 20, 30])
    np.testing.assert_allclose(ds.PixelSpacing, [1.1, 0.9])


@pytest.mark.parametrize("singleton_axis", [False, True])
def test_transposed_mirrored_localizer_has_upright_dicom_and_debug_letters(tmp_path, monkeypatch, singleton_axis):
    # 存储图向右为头、向下为左；阅片冠状位须先转置再上下翻转。
    import src.stages.stage_reconstruction as stage_module
    monkeypatch.setattr(stage_module, "is_debug_file_enabled", lambda: True)
    source = np.full((320, 256), -1000, np.float32)
    line = np.zeros_like(source)
    line[145:151, 125] = 1
    image = sitk.GetImageFromArray(source[:, None, :] if singleton_axis else source)
    image.SetSpacing((1.1, 4., 0.9) if singleton_axis else (1.1, 0.9))
    for name, width in (("软组织窗", 400), ("骨窗", 1500)):
        directory = tmp_path / name
        ReconstructionStage._write_window_localizer(
            localizer_render=_LocalizerRender(image, line, 1),
            geometry_metadata={"0020|0032": "10\\20\\30", "0020|0037": "0\\0\\1\\1\\0\\0"},
            window=WindowPreset(name=name, window_width=width, window_center=50),
            output_dir=directory, series_uid="1.2.3", study_uid="1.2.4", source_metadata={}, plan={},
        )
        raw = pydicom.dcmread(directory / "Localizer.dcm").pixel_array
        assert raw.shape == source.shape
        upright = raw.T[::-1]
        assert _edge_letters(upright > 32767) == "HLFR"
        png = np.asarray(Image.open(directory / "Localizer.png"))
        assert png.shape[:2] == upright.shape
        assert _edge_letters(png[:, :, 1] > 127) == "HLFR"
        np.testing.assert_array_equal(png[130, 145], [255, 0, 0])


def test_undersized_matrix_keeps_pixels_and_documents_raw_pixel_edge_directions(tmp_path):
    source = np.arange(6, dtype=np.uint16).reshape(2, 3)
    image = sitk.GetImageFromArray(source)
    path = tmp_path / "Localizer.dcm"
    write_localizer_dicom(
        image, path, WindowPreset(name="骨窗", window_width=1500, window_center=100),
        "1.2.3", "1.2.4", geometry_metadata={
            "0020|0032": "10\\20\\30", "0020|0037": "0\\0\\1\\1\\0\\0",
            "0008|2111": "Rigid anatomical display frame.",
        },
    )
    ds = pydicom.dcmread(path)
    np.testing.assert_array_equal(ds.pixel_array, source)
    assert "Std view top/right/bottom/left: H/L/F/R" in ds.SeriesDescription
    assert "Rigid anatomical display frame." in ds.DerivationDescription
    assert "Stored pixel edges (top/right/bottom/left): R/H/L/F" in ds.DerivationDescription
