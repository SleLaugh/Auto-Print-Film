"""失败消息统一带当前请求部位的格式测试。"""

from src.core.delivery_report import build_status_report, format_error_message
from src.models import Request


def test_format_error_message_adds_slice_part_once():
    assert format_error_message("右尺桡骨", "请求侧别与模型标签冲突") == (
        "右尺桡骨：请求侧别与模型标签冲突"
    )
    assert format_error_message("右尺桡骨", "右尺桡骨 请求侧别与模型标签冲突") == (
        "右尺桡骨：请求侧别与模型标签冲突"
    )
    assert format_error_message("右尺桡骨", "右尺桡骨：请求侧别与模型标签冲突") == (
        "右尺桡骨：请求侧别与模型标签冲突"
    )
    assert format_error_message("腰椎", "腰椎病变提示") == "腰椎：腰椎病变提示"


def test_build_failure_report_formats_message_without_changing_success_message():
    request = Request("/tmp/dicom", "/tmp/output")

    failure = build_status_report(
        success=False,
        message="未找到目标 Label",
        request=request,
    )
    success = build_status_report(
        success=True,
        message="跳过脊柱区间 L1_L2",
        request=request,
    )

    assert failure["Message"] == "腰椎：未找到目标 Label"
    assert success["Message"] == "跳过脊柱区间 L1_L2"
