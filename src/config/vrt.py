"""按回正后的解剖帧解释各部位 VRT 规则。三轴正向依次为患者左、后、头。"""

# 状位确定旋转轴。首张观察者所在侧必须在垂直于该轴的轨道上。
PLANE_CAMERAS = {"横状位": (2, "anterior"), "冠状位": (1, "head"), "矢状位": (0, "head")}
VIEW_SIDES = {
    "left": (0, 1), "right": (0, -1), "posterior": (1, 1),
    "anterior": (1, -1), "head": (2, 1), "foot": (2, -1),
}
DEFAULT_LOCALIZER_ENTRY = "from_positive_axis"


def validate_vrt_resolution(value, frame_count=1):
    """显式边长按整像素配置，限制单帧采样内存与多帧预览体量。"""
    if type(value) is not int or not 32 <= value <= 1024:
        raise ValueError("vrt_resolution 必须是 32～1024 的整数像素")
    # 未压缩 8 位多帧 Pixel Data 的显式长度最大为 0xFFFFFFFE，含末尾偶数字节补齐。
    if value * value * frame_count > 0xFFFFFFFE:
        raise ValueError("VRT 多帧预览像素超过 DICOM 长度上限，请减小 vrt_resolution 或视角数量")


def localizer_ray_sign(settings):
    """返回沿正式旋转轴的射线符号；从正侧观察时，射线指向负侧。"""
    entry = settings.get("localizer_entry", DEFAULT_LOCALIZER_ENTRY)
    if entry == "from_positive_axis":
        return -1
    if entry == "from_negative_axis":
        return 1
    raise ValueError("VRT localizer_entry 必须是 from_positive_axis 或 from_negative_axis")


def camera_settings(plane, rule):
    """校验配置并给出旋转轴、首图观察者侧、物理旋转符号与定位图进入端。"""
    orbit_axis, default_side = PLANE_CAMERAS[plane]
    side = rule.get("first_view_from", default_side)
    if not isinstance(side, str) or side not in VIEW_SIDES or VIEW_SIDES[side][0] == orbit_axis:
        raise ValueError(f"{plane} VRT first_view_from 必须是垂直于旋转轴的一侧")
    turn = rule.get("rotation_direction", "right_hand")
    if turn not in ("right_hand", "left_hand"):
        raise ValueError("VRT rotation_direction 必须是 right_hand 或 left_hand")
    localizer_ray_sign(rule)
    return orbit_axis, VIEW_SIDES[side], (1 if turn == "right_hand" else -1), rule.get(
        "localizer_entry", DEFAULT_LOCALIZER_ENTRY
    )
