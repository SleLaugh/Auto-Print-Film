"""
枚举定义模块
定义系统中使用的所有枚举类型
"""

from enum import Enum


class SlicePartEnum(Enum):
    """切割部位枚举。"""
    颅脑 = "颅脑"
    颈椎 = "颈椎"
    胸椎 = "胸椎"
    腰椎 = "腰椎"
    胸腰椎 = "胸腰椎"
    全脊柱 = "全脊柱"
    左肩关节带肱骨 = "左肩关节带肱骨"
    左肩关节不带肱骨 = "左肩关节不带肱骨"
    右肩关节带肱骨 = "右肩关节带肱骨"
    右肩关节不带肱骨 = "右肩关节不带肱骨"
    左膝关节 = "左膝关节"
    右膝关节 = "右膝关节"
    肺部 = "肺部"
    骶骨 = "骶骨"
    髋骨 = "髋骨"
    上腹部 = "上腹部"
    下腹部 = "下腹部"
    全腹部 = "全腹部"


# 已接入的四肢切割部位。左右前缀或启用标准解剖显示本身都不能决定定位图居中。
SHOULDER_SLICE_PARTS = frozenset({
    SlicePartEnum.左肩关节带肱骨.value,
    SlicePartEnum.左肩关节不带肱骨.value,
    SlicePartEnum.右肩关节带肱骨.value,
    SlicePartEnum.右肩关节不带肱骨.value,
})
LIMB_SLICE_PARTS = SHOULDER_SLICE_PARTS | {SlicePartEnum.左膝关节.value, SlicePartEnum.右膝关节.value}


class StudyTypeEnum(Enum):
    """检查类型枚举"""
    CT = "CT"
    MR = "MR"


class SliceType(Enum):
    """外部请求可选择的切片方式。"""

    MPR = "MPR"
    CPR = "CPR"
    椎间隙 = "椎间隙"
    VRT = "VRT"


class VRTRenderMode(Enum):
    """跨部位共用的显示方式；中文名称同时用于协议、报告和示例文件。"""

    骨骼灰度 = "骨骼灰度"
    骨骼半透明 = "骨骼半透明"
    高密度骨强调 = "高密度骨强调"
    骨与软组织叠加 = "骨与软组织叠加"
    体表轮廓 = "体表轮廓"
    多结构分色 = "多结构分色"
    剖切体渲染 = "剖切体渲染"
    最大密度投影 = "最大密度投影"
    平均密度投影 = "平均密度投影"
    最小密度投影 = "最小密度投影"
    阈值表面显示 = "阈值表面显示"
    电影级体渲染 = "电影级体渲染"
    去骨血管显示 = "去骨血管显示"
    尿酸盐着色 = "尿酸盐着色"

    @classmethod
    def require_available(cls, value):
        """预检与内部计划共用执行门禁，避免待实现方式误用骨骼渲染器。"""
        if value is None:
            raise ValueError("VRT 缺少 RenderMode")
        mode = cls(value)
        if mode is not cls.骨骼灰度:
            raise ValueError(f"VRT 渲染方式「{mode.value}」尚未实现")
        return mode


class PlaneTypeEnum(Enum):
    """重建平面类型枚举"""
    # 横状位、矢状位、冠状位会直接对应后续输出目录和 MPR 采样方向。
    横状位 = "横状位"
    矢状位 = "矢状位"
    冠状位 = "冠状位"


class ProcessingStatusEnum(Enum):
    """处理状态枚举"""
    待处理 = "pending"
    处理中 = "running"
    成功 = "success"
    失败 = "failed"
