"""直接从原 DICOM 生成正式片，混合任务与模型链共用最终校验及报告。"""

from pathlib import Path

from src.core.base_stage import BaseStage
from src.models import PlanningStageResult, ReconstructionStageResult, SliceType
from src.planning.original import read_stack, plan_original
from src.reconstruction.original import render_original
from src.reconstruction.windowing import resolve_request_windows
from src.stages.stage_planning import PlanningStage
from src.stages.stage_reconstruction import ReconstructionStage


class OriginalStage(BaseStage):
    def __init__(self):
        super().__init__("original")

    def execute(self, context):
        request = context.request
        PlanningStage._assign_plane_config_ids(request.plane_configs)
        stack = read_stack(request.dicom_dir, request.scan_thickness)
        presets = resolve_request_windows(request, stack.headers)
        new_plans = [
            plan_original(stack, cfg) for cfg in request.plane_configs if cfg.slice_type == SliceType.ORIGINAL
        ]
        previous = context.get_result("planning") or {}
        plans = [*previous.get("plans", []), *new_plans]
        order = {cfg.config_id: i for i, cfg in enumerate(request.plane_configs)}
        plans.sort(key=lambda item: order[item["config_id"]])
        context.set_stage_result(PlanningStageResult(payload={
            **previous, "plans": plans, "plan_count": len(plans),
            "planner": "+".join(filter(None, (previous.get("planner"), "ORIGINAL"))),
        }))
        root = Path(request.output_dir)
        outputs = list((context.get_result("reconstruction") or {}).get("outputs", []))
        outputs.extend(render_original(stack, new_plans, presets, root))
        outputs.sort(key=lambda item: order[item["config_id"]])
        summary = ReconstructionStage._build_plan_summary(outputs, root)
        context.set_stage_result(ReconstructionStageResult(payload={**summary, "outputs": outputs}))
        return context
