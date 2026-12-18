"""躯干 CT 正式片仅尝试清除多层证据充分、远离人体的床板。"""

import numpy as np
import pytest
import SimpleITK as sitk

from src.reconstruction.abdomen_table import abdomen_sampling_image
from src.reconstruction.table_removal import table_sampling_image


def _scan():
    a = np.full((24, 224, 300), -1024, dtype=np.int16)
    a[:, 32:146, 50:250] = 35
    a[:, 185:188, 20:280] = 420
    labels = np.zeros_like(a, dtype=np.uint8)
    labels[:, 50:110, 100:200] = 1
    return a, labels


def test_legacy_abdomen_entry_point_matches_default_table_removal():
    a, labels = _scan()
    raw, seg = (sitk.GetImageFromArray(value) for value in (a, labels))

    expected = table_sampling_image(raw, seg)
    actual = abdomen_sampling_image(raw, seg)

    assert actual.IsSameImageGeometryAs(expected)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(expected),
    )


@pytest.mark.parametrize("mode", ["normal", "flip", "swap"])
def test_only_confirmed_table_pixels_change_on_sampling_copy(mode):
    a, labels = _scan()
    a[:, 12:15, 20:280] = 420  # 前侧线状物
    a[2, 145:185, 70:120] = 30  # 局部身体贴床，保留接触带
    labels[3, 186, 180] = 2
    original = a.copy()
    raw, seg = (sitk.GetImageFromArray(v) for v in (a, labels))
    if mode == "flip":
        raw, seg = (sitk.Flip(v, [True, True, False]) for v in (raw, seg))
    if mode == "swap":
        raw, seg = (sitk.PermuteAxes(v, [1, 0, 2]) for v in (raw, seg))
    result = table_sampling_image(raw, seg)
    assert result.IsSameImageGeometryAs(raw)
    assert result.GetPixelID() == raw.GetPixelID()
    if mode == "flip":
        result, raw = (sitk.Flip(v, [True, True, False]) for v in (result, raw))
    if mode == "swap":
        result, raw = (sitk.PermuteAxes(v, [1, 0, 2]) for v in (result, raw))
    cleaned = sitk.GetArrayFromImage(result)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(raw), original)
    assert np.all(cleaned[4:, 185:188, 20:280] <= -1000)
    assert cleaned[2, 186, 90] == cleaned[3, 186, 180] == 420
    np.testing.assert_array_equal(cleaned[:, :185], original[:, :185])


@pytest.mark.parametrize("case", ["moving", "thick", "short", "no_body", "near", "no_labels"])
def test_skip_uncertain_posterior_objects(case):
    a, labels = _scan()
    a[:, 185:188] = -1024
    if case == "moving":
        for z, layer in enumerate(a):
            layer[165 + z:168 + z, 20:280] = 420
    if case == "thick":
        a[:, 180:204, 20:280] = 420
    if case == "short":
        a[:, 185:188, 175:220] = 420
    if case == "near":
        a[:, 147:150, 60:240] = 420
    if case in ("no_body", "no_labels"):
        a[:, 185:188, 20:280] = 420
        if case == "no_body":
            a[:, 32:146] = -1024
        else:
            labels.fill(0)
    image = sitk.GetImageFromArray(a)
    assert table_sampling_image(image, sitk.GetImageFromArray(labels)) is image


def test_spine_faint_bridge_requires_stable_dense_support_on_both_sides():
    a, labels = _scan()
    a[:, 185:188, 70:230] = -710
    seg = sitk.GetImageFromArray(labels)
    raw = sitk.GetImageFromArray(a)
    assert table_sampling_image(raw, seg) is raw
    cleaned = table_sampling_image(raw, seg, spine=True)
    assert (sitk.GetArrayViewFromImage(cleaned)[:, 185:188, 20:280] == -1024).all()
    for incomplete in (slice(20, 70), slice(230, 280)):
        weak = a.copy()
        weak[:, 185:188, incomplete] = -710
        image = sitk.GetImageFromArray(weak)
        assert table_sampling_image(image, seg, spine=True) is image


@pytest.mark.parametrize("case", ["too_few", "origin", "spacing", "direction", "oblique", "unsigned", "vector"])
def test_unusable_table_evidence_keeps_work_image(case):
    a, labels = _scan()
    if case == "too_few":
        a, labels = a[:11], labels[:11]
    if case == "unsigned":
        a = (a + 1024).astype(np.uint16)
    image, seg = (sitk.GetImageFromArray(v) for v in (a, labels))
    if case == "origin":
        seg.SetOrigin((0., 2., 0.))
    if case == "spacing":
        seg.SetSpacing((1., 1., 1.05))
    if case == "direction":
        seg.SetDirection((-1., 0., 0., 0., 1., 0., 0., 0., 1.))
    if case == "oblique":
        for v in (image, seg):
            v.SetDirection((.8, -.6, 0., .6, .8, 0., 0., 0., 1.))
    if case == "vector":
        seg = sitk.Compose(seg, seg)
    assert table_sampling_image(image, seg, spine=True) is image


def test_spine_keeps_marked_and_touching_tissue_on_faint_table():
    a, labels = _scan()
    a[:, 185:188, 70:230] = -710
    a[2, 140:191, 100:151] = 35
    labels[3, 186, 170] = 7
    raw, seg = (sitk.GetImageFromArray(v) for v in (a, labels))
    cleaned = sitk.GetArrayFromImage(table_sampling_image(raw, seg, spine=True))
    assert cleaned[2, 186, 120] == 35
    assert cleaned[3, 186, 170] == -710
    assert cleaned[4, 186, 170] == -1024
    assert np.array_equal(cleaned[labels > 0], a[labels > 0])


@pytest.mark.parametrize("spine", [False, True])
def test_short_disjoint_strips_do_not_make_a_table_across_slices(spine):
    ct, labels = _scan()
    ct[:, 185:188] = -1024
    columns = np.arange(45, 255)
    for z, slab in enumerate(ct):
        # 每个位置在 2/3 层有信号，但单层连通宽度最多 28 mm。
        slab[185:188, columns[(columns - 45) // 14 % 3 != z % 3]] = 40
    raw, seg = map(sitk.GetImageFromArray, (ct, labels))
    assert table_sampling_image(raw, seg, spine=spine) is raw


@pytest.mark.parametrize("whole_layers", [14, 15])
def test_clear_only_slices_with_continuous_table_support(whole_layers):
    ct, labels = _scan()
    # 同一候选在 24 层都可见，两端偶尔断开，仅整段有足量单层支撑时允许清理。
    for slab in ct[whole_layers:]:
        slab[185:188, 95:205] = -1024
    raw, seg = map(sitk.GetImageFromArray, (ct, labels))
    work = table_sampling_image(raw, seg)
    if whole_layers == 14:
        assert work is raw
    else:
        values = sitk.GetArrayFromImage(work)
        assert np.all(values[:whole_layers, 185:188, 20:280] == -1024)
        np.testing.assert_array_equal(values[whole_layers:], ct[whole_layers:])


@pytest.mark.parametrize("spine,bridge_hu", [(False, 40), (True, 40), (True, -700)])
def test_keep_unmarked_thin_contact_but_clear_separate_table(spine, bridge_hu):
    ct, labels = _scan()
    ct[:, 185:188, 20:280] = -150
    # 仅本层有 6 mm 宽的细组织从躯干伸向床面，末端在床面上铺开。
    ct[10, 140:188, 147:153] = bridge_hu
    ct[10, 185:188, 130:170] = 40
    # 远端有悬空的同密度短条，和躯干之间仍有空气间隙。
    ct[10, 175:185, 230:236] = 40
    ct[:, 208:211, 20:280] = 420  # 隔着空气的第二条床架也横跨接触列。
    raw, seg = map(sitk.GetImageFromArray, (ct, labels))
    cleaned = sitk.GetArrayFromImage(table_sampling_image(raw, seg, spine=spine))
    np.testing.assert_array_equal(cleaned[10, 185:188, 130:170], ct[10, 185:188, 130:170])
    assert np.all(cleaned[10, 185:188, 225:245] == -1024)
    assert np.all(cleaned[10, 208:211, 20:280] == -1024)
    assert np.all(cleaned[9, 185:188, 20:280] == -1024)


@pytest.mark.parametrize("width,spine,extra,should_clean", [
    (300, False, 0, False), (300, False, 1, True),
    (301, True, 0, False), (301, True, 1, True),
])
def test_midline_and_spine_wings_are_mirror_invariant(width, spine, extra, should_clean):
    ct, labels = _scan()
    if width == 301:
        ct = np.pad(ct, ((0, 0), (0, 0), (0, 1)), constant_values=-1024)
        labels = np.pad(labels, ((0, 0), (0, 0), (0, 1)))
    ct[:, 185:188] = -1024
    if spine:
        ct[:, 185:188, 20:270] = -650
        ct[:, 185:188, 40:60] = 180
        ct[:, 185:188, 150:170 + extra] = 180
    else:
        ct[:, 185:188, 20:150 + extra] = 40
    raw, seg = map(sitk.GetImageFromArray, (ct, labels))
    flip = (True, False, False)
    normal = table_sampling_image(raw, seg, spine=spine)
    reversed_image = table_sampling_image(sitk.Flip(raw, flip), sitk.Flip(seg, flip), spine=spine)
    values = sitk.GetArrayFromImage(normal)
    np.testing.assert_array_equal(values, sitk.GetArrayFromImage(sitk.Flip(reversed_image, flip)))
    assert bool(np.any(values != ct)) == should_clean


def test_contact_margin_stops_at_air_gap_in_current_slice():
    ct, labels = _scan()
    ct[10, 140:185, 101:107] = 40
    ct[10, 185:188, 113:117] = -1024
    raw, seg = map(sitk.GetImageFromArray, (ct, labels))
    cleaned = sitk.GetArrayFromImage(table_sampling_image(raw, seg))
    assert np.all(cleaned[10, 185:188, 118:124] == -1024)
