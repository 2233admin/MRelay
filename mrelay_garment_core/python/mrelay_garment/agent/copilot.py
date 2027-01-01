"""End-to-end natural-language GarmentCopilot orchestrating NL parsing, 7-stage compilation, Rust execution, and fit coaching.

Strict DAG Layer L3 (`agent`): imports only from `document/`, sibling `agent/` modules, and stdlib.
Zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from ..document.commands import CommandBus, CommandResult
from ..document.project import GarmentProject
from .image_to_pattern import ImageToPatternEngine, ImageToPatternResult
from .intent_compiler import CompiledPlan, STAGE_NAMES, compile_intent
from .nl_parser import DesignIntent, parse_nl_prompt
from .tools import dispatch_tool_call, get_tool_definitions


@dataclass
class CopilotTurnResult:
    """Structured result for one natural-language or image-to-pattern copilot turn."""

    ok: bool
    prompt: str
    reply: str
    plan: CompiledPlan
    steps: list[CommandResult] = field(default_factory=list)
    stages_touched: list[int] = field(default_factory=list)
    project_summary: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] | None = None
    suggestions: list[str] = field(default_factory=list)
    turn_start_history_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    image_result: ImageToPatternResult | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "prompt": self.prompt,
            "reply": self.reply,
            "plan": self.plan.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "stages_touched": list(self.stages_touched),
            "project_summary": copy.deepcopy(self.project_summary),
            "diagnostics": copy.deepcopy(self.diagnostics),
            "suggestions": list(self.suggestions),
            "turn_start_history_index": self.turn_start_history_index,
            "metadata": copy.deepcopy(self.metadata),
        }
        if self.image_result is not None:
            out["image_result"] = self.image_result.to_dict(include_spec=False)
            out["detected_mode"] = self.image_result.detected_mode
        return out


_QUICK_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "zh_tailored_jacket_full",
        "title": "女装收腰西装外套（全流程 1-7 阶段）",
        "language": "zh",
        "template": "tailored_jacket",
        "stages": [1, 2, 3, 5, 7],
        "prompt": "按 165/84A 女装做一件收腰西装外套，腰围收紧 2cm，左胸加一个 11×13cm 贴袋，放 10mm 缝份，换成羊毛呢，做 S/M/L 三码并 3D 试穿",
    },
    {
        "id": "en_mens_tailored_shirt",
        "title": "Men's Tailored Poplin Shirt + Drape",
        "language": "en",
        "template": "bodice_shirt",
        "stages": [1, 2, 3, 5],
        "prompt": "Draft a men's tailored shirt size 175/92A, lengthen hem by 4cm, widen chest 3cm, add 12mm seam allowance, switch to cotton poplin, and drape",
    },
    {
        "id": "zh_pleated_skirt_export",
        "title": "真丝工字褶半裙 + 合体诊断 + DXF/RUL 交付",
        "language": "zh",
        "template": "pleated_skirt",
        "stages": [2, 3, 5, 6, 7],
        "prompt": "在裙子上加 6 个工字褶，换成真丝缎面，做合体诊断并导出 DXF 和 RUL",
    },
    {
        "id": "en_tailored_trousers_fit",
        "title": "Tailored Wool Trousers + Diagnostics",
        "language": "en",
        "template": "trousers",
        "stages": [1, 2, 3, 5, 6],
        "prompt": "Draft women's tailored trousers size 165/88A, tighten waist 2cm, lengthen hem by 3cm, add 10mm seam allowance, switch to wool melton, drape and run fit diagnostics",
    },
    {
        "id": "zh_collar_walk_true",
        "title": "前衣片加翻领 + 滚边验长修顺",
        "language": "zh",
        "template": "bodice_shirt",
        "stages": [3],
        "prompt": "给前衣片加领口翻领，做滚边验长并修顺长度",
    },
    {
        "id": "en_a_line_dress_grade",
        "title": "Silk A-Line Dress + XS-XL Grading & Export",
        "language": "en",
        "template": "a_line_dress",
        "stages": [1, 2, 3, 5, 7],
        "prompt": "Create an A-line dress size M in silk satin, slash and spread hem 18 deg, add 10mm seam allowance, drape, and grade XS-XL exporting DXF and OBJ",
    },
)


def _build_fit_suggestions(
    project: GarmentProject,
    diagnostics: dict[str, Any] | None,
    stages_touched: list[int],
    language: str,
) -> list[str]:
    """Generate actionable tailoring and workflow suggestions grounded in live project & diagnostic metrics."""
    is_zh = language == "zh"
    suggestions: list[str] = []

    if isinstance(diagnostics, dict):
        wear = diagnostics.get("wearability") or {}
        if not wear.get("passed", True):
            issues = wear.get("issues") or []
            for issue in issues[:2]:
                msg = issue.get("message") if isinstance(issue, dict) else str(issue)
                suggestions.append(
                    f"可穿性告警: {msg} — 建议通过 adjust_garment_fit 调整胸/腰/领围松量。"
                    if is_zh
                    else f"Wearability warning: {msg} — adjust ease via adjust_garment_fit."
                )

        mq = diagnostics.get("mesh_quality") or {}
        slivers = int(mq.get("total_sliver_count_lt_10deg", 0) or 0)
        if slivers > 0:
            suggestions.append(
                f"检测到 {slivers} 个狭长三角面 (<10°)，建议细化粒子间距或对尖角执行 round_corner。"
                if is_zh
                else f"Detected {slivers} sliver triangle(s) (<10 deg); consider refining particle distance or rounding corners."
            )

        drape_block = diagnostics.get("drape") or {}
        ddiag = drape_block.get("diagnostics") if isinstance(drape_block, dict) else None
        if isinstance(ddiag, dict):
            seam_gap = float(ddiag.get("max_seam_gap_mm", 0.0) or 0.0)
            pen_mm = float(ddiag.get("max_penetration_mm", 0.0) or 0.0)
            strain_pct = float(ddiag.get("max_strain_pct", 0.0) or 0.0)
            tight_ratio = float(ddiag.get("fit_tight_ratio", 0.0) or 0.0)

            if seam_gap > 5.0:
                suggestions.append(
                    f"最大拼缝间隙 {seam_gap:.2f}mm 偏大，建议执行滚边验长 (walk_edges) 或增加模拟帧数。"
                    if is_zh
                    else f"Max seam gap is {seam_gap:.2f}mm; run walk_and_true_edges or increase drape steps."
                )
            if pen_mm > 2.0:
                suggestions.append(
                    f"检测到最大穿模深度 {pen_mm:.2f}mm，建议适当增加胸/腰围松量或调大排片偏移 (offset_mm)。"
                    if is_zh
                    else f"Max avatar penetration is {pen_mm:.2f}mm; add ease via adjust_garment_fit or increase arrange offset_mm."
                )
            if strain_pct > 25.0 or tight_ratio > 0.35:
                suggestions.append(
                    f"局部峰值应变 {strain_pct:.1f}% (偏紧占比 {tight_ratio * 100:.1f}%)，建议放宽紧绷部位或切换针织面料 (jersey_knit)。"
                    if is_zh
                    else f"Peak local strain is {strain_pct:.1f}% (tight ratio {tight_ratio * 100:.1f}%); consider adding ease or switching to jersey_knit."
                )

    # Next MD/CLO stage guidance
    panels = project.spec.get("panels") or []
    has_sa = any(float(p.get("seam_allowance_default_mm", 0.0) or 0.0) > 0.0 for p in panels)
    if not has_sa:
        suggestions.append(
            "下一步建议 (Stage 3): 添加 10mm 标准缝份与对位剪口以生成生产裁片轮廓。"
            if is_zh
            else "Next step (Stage 3): Add 10mm seam allowance and alignment notches for production cut loops."
        )
    if project.last_drape is None:
        suggestions.append(
            "下一步建议 (Stage 5): 执行 3D 物理试穿 (simulate_drape) 验证版型垂坠与合体度。"
            if is_zh
            else "Next step (Stage 5): Run 3D physics drape simulation to verify silhouette and fit."
        )
    elif 6 not in stages_touched:
        suggestions.append(
            "下一步建议 (Stage 6): 运行合体诊断 (inspect_fit_diagnostics) 查看网格与可穿性报告。"
            if is_zh
            else "Next step (Stage 6): Run fit diagnostics to check wearability and mesh quality."
        )
    if 7 not in stages_touched:
        suggestions.append(
            "下一步建议 (Stage 7): 执行多尺码推码 (S/M/L) 并导出 AAMA DXF + RUL 生产文件。"
            if is_zh
            else "Next step (Stage 7): Grade across S/M/L and export AAMA DXF + RUL production files."
        )

    return suggestions


class GarmentCopilot:
    """High-level conversational drafting copilot backed by `GarmentProject` and `CommandBus`."""

    def __init__(
        self,
        project: GarmentProject | None = None,
        llm_parser: Callable[[str, dict[str, Any] | None], DesignIntent | dict[str, Any]] | None = None,
        bus: CommandBus | None = None,
    ) -> None:
        self.project: GarmentProject = (
            project if project is not None else GarmentProject.from_template("bodice_shirt")
        )
        self.llm_parser = llm_parser
        self.bus: CommandBus = bus if bus is not None else CommandBus()
        self._turn_history_indices: list[int] = []

    def tool_definitions(self, format: str = "json_schema") -> list[dict[str, Any]]:
        """Expose the 14 canonical MD/CLO agent tools in `json_schema`, `openai`, or `mcp` format."""
        return get_tool_definitions(format=format)

    @staticmethod
    def quick_prompts() -> list[dict[str, Any]]:
        """Return 6 curated bilingual starter prompts covering all 7 MD/CLO workflow stages."""
        return copy.deepcopy(list(_QUICK_PROMPTS))

    def run_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> CommandResult:
        """Execute one of the 14 semantic agent tools directly and record turn-level rollback point."""
        before_cursor = self.project.history.cursor
        res = dispatch_tool_call(self.project, tool_name, arguments, bus=self.bus)
        if self.project.history.cursor > before_cursor:
            self._turn_history_indices.append(before_cursor)
        return res

    def undo_last_turn(self) -> CommandResult:
        """Atomically roll back all mutations performed during the most recent mutating turn."""
        while self._turn_history_indices:
            target_idx = self._turn_history_indices.pop()
            if target_idx < self.project.history.cursor:
                return self.bus.execute(self.project, {"type": "rollback", "index": target_idx})
        if self.project.history.can_undo:
            return self.bus.execute(self.project, {"type": "undo"})
        return CommandResult(
            ok=False,
            command="rollback",
            stage=6,
            summary="Nothing to undo (already at initial project state).",
            data={"cursor": self.project.history.cursor},
            state_hash=self.project.state_hash(),
        )

    def run_prompt(
        self,
        prompt: str,
        auto_drape: bool = False,
        output_dir: str | None = None,
    ) -> CopilotTurnResult:
        """Parse a CN/EN natural-language instruction, compile to 7-stage commands, execute via Rust FFI, and return fit coaching."""
        turn_start_idx = self.project.history.cursor
        context = {
            "panel_ids": self.project.panel_ids(),
            "profile": self.project.profile,
            "size": self.project.spec.get("size", "M"),
            "template": self.project.metadata.get("template"),
        }
        intent = parse_nl_prompt(prompt, context=context, llm_parser=self.llm_parser)

        is_nav_only = (intent.undo_steps > 0 or intent.redo_steps > 0) and not any(
            (
                intent.template,
                intent.fit_adjustments,
                intent.components,
                intent.styling_ops,
                intent.seam_allowance_mm is not None,
                intent.notches,
                intent.fabric,
                intent.md_ops,
                intent.pack_uvs,
                intent.export_3d_assets,
                intent.neckline_style,
            )
        )
        if auto_drape and not is_nav_only and not intent.run_drape:
            intent.run_drape = True

        plan = compile_intent(intent, project=self.project, output_dir=output_dir)

        steps: list[CommandResult] = []
        stages_touched: list[int] = []
        ok = True
        diagnostics_data: dict[str, Any] | None = None
        error_msg: str | None = None

        for cmd, stage in zip(plan.commands, plan.stages):
            try:
                res = self.bus.execute(self.project, cmd)
                steps.append(res)
                if res.stage not in stages_touched:
                    stages_touched.append(res.stage)
                if res.command == "inspect_diagnostics":
                    diagnostics_data = copy.deepcopy(res.data)
            except Exception as exc:
                ok = False
                error_msg = str(exc)
                steps.append(
                    CommandResult(
                        ok=False,
                        command=str(cmd.get("type", "unknown")),
                        stage=int(stage),
                        summary=f"Failed: {exc}",
                        data={"error": str(exc), "command": copy.deepcopy(cmd)},
                        state_hash=self.project.state_hash(),
                    )
                )
                break

        if ok and self.project.history.cursor > turn_start_idx and not is_nav_only:
            self._turn_history_indices.append(turn_start_idx)

        # Collect lightweight diagnostics for actionable fit coaching if not already explicitly inspected
        if ok and diagnostics_data is None and not is_nav_only and self.project.panel_ids():
            try:
                diag_res = self.bus.execute(
                    self.project,
                    {
                        "type": "inspect_diagnostics",
                        "include_mesh_quality": False,
                        "include_wearability": True,
                    },
                )
                diagnostics_data = copy.deepcopy(diag_res.data)
            except Exception:
                diagnostics_data = None

        suggestions = _build_fit_suggestions(
            self.project,
            diagnostics=diagnostics_data,
            stages_touched=stages_touched,
            language=intent.language,
        )
        summary = self.project.summary()

        is_zh = intent.language == "zh"
        if not ok:
            reply = (
                f"执行失败 ({len(steps)} 步): {error_msg}"
                if is_zh
                else f"Turn failed at step {len(steps)}: {error_msg}"
            )
        elif not steps:
            reply = (
                "未解析到可执行的制版指令，请指定款式、改板尺寸、部件、面料或导出需求。"
                if is_zh
                else "No executable pattern commands parsed; please specify a template, fit edit, component, fabric, or export request."
            )
        else:
            stage_labels = ", ".join(f"S{s}({STAGE_NAMES.get(s, s)})" for s in stages_touched)
            if is_zh:
                reply = (
                    f"已完成 {len(steps)} 步操作，覆盖阶段: {stage_labels}。"
                    f"当前共 {summary['panel_count']} 片裁片、{summary['seam_count']} 条缝合线"
                    f"（面料: {', '.join(summary['fabrics']) or '默认'}）。"
                )
            else:
                reply = (
                    f"Executed {len(steps)} step(s) across {stage_labels}. "
                    f"Project now has {summary['panel_count']} panel(s) and {summary['seam_count']} seam(s) "
                    f"(fabrics: {', '.join(summary['fabrics']) or 'default'})."
                )

        return CopilotTurnResult(
            ok=ok,
            prompt=prompt,
            reply=reply,
            plan=plan,
            steps=steps,
            stages_touched=stages_touched,
            project_summary=summary,
            diagnostics=diagnostics_data,
            suggestions=suggestions,
            turn_start_history_index=turn_start_idx,
        )

    def run_turn(
        self,
        prompt: str,
        auto_drape: bool = False,
        output_dir: str | None = None,
    ) -> CopilotTurnResult:
        """Alias for `run_prompt` supporting both conversational entrypoints."""
        return self.run_prompt(prompt, auto_drape=auto_drape, output_dir=output_dir)

    def run_image_to_pattern(
        self,
        image_source: Any,
        *,
        prompt: str = "",
        mode: str = "auto",
        size: str | None = None,
        profile: str | None = None,
        fabric: str | None = None,
        auto_drape: bool = True,
        refine_silhouette: bool = True,
        max_refinement_iters: int = 4,
        calibration_square_cm: float = 10.0,
        vision_analyzer: Callable[[Any, str], dict[str, Any]] | None = None,
    ) -> CopilotTurnResult:
        """Reconstruct a 2D sewing pattern + 3D draped garment from an image (photo or 2D pattern sheet)."""
        turn_start_idx = self.project.history.cursor
        is_zh = bool(prompt and any("\u4e00" <= ch <= "\u9fff" for ch in prompt))
        lang = "zh" if is_zh else "en"
        engine = ImageToPatternEngine()

        try:
            img_res = engine.reconstruct(
                image_source,
                mode=mode,
                prompt=prompt,
                size=size,
                profile=profile,
                fabric=fabric,
                auto_drape=auto_drape,
                refine_silhouette=refine_silhouette,
                max_refinement_iters=max_refinement_iters,
                calibration_square_cm=calibration_square_cm,
                vision_analyzer=vision_analyzer,
                target_project=self.project,
                bus=self.bus,
            )
        except Exception as exc:
            plan = CompiledPlan(
                prompt=prompt or f"[image_to_pattern:{mode}]",
                intent=DesignIntent(language=lang, raw_prompt=prompt or ""),
            )
            return CopilotTurnResult(
                ok=False,
                prompt=prompt or f"[image_to_pattern:{mode}]",
                reply=(f"以图生版失败: {exc}" if is_zh else f"Image-to-pattern reconstruction failed: {exc}"),
                plan=plan,
                steps=[
                    CommandResult(
                        ok=False,
                        command="reconstruct_from_image",
                        stage=2,
                        summary=f"Failed: {exc}",
                        data={"error": str(exc)},
                        state_hash=self.project.state_hash(),
                    )
                ],
                stages_touched=[2],
                project_summary=self.project.summary(),
                diagnostics=None,
                suggestions=[],
                turn_start_history_index=turn_start_idx,
                metadata={"error": str(exc), "requested_mode": mode},
            )

        if self.project.history.cursor > turn_start_idx:
            self._turn_history_indices.append(turn_start_idx)

        # Build step log and CompiledPlan summary
        plan = CompiledPlan(
            prompt=prompt or f"[image_to_pattern:{img_res.detected_mode}]",
            intent=DesignIntent(
                language=lang,
                template=img_res.template_used,
                size_code=size,
                profile=profile,
                run_drape=auto_drape,
                raw_prompt=prompt or "",
            ),
        )
        steps: list[CommandResult] = []
        stages_touched: list[int] = []
        for ex in img_res.commands_executed:
            st = int(ex.get("stage", 2))
            cmd_name = str(ex.get("command", "reconstruct_from_image"))
            summ = str(ex.get("summary", ""))
            plan.add_step({"type": cmd_name}, stage=st, explanation=summ)
            steps.append(
                CommandResult(
                    ok=bool(ex.get("ok", True)),
                    command=cmd_name,
                    stage=st,
                    summary=summ,
                    data={},
                    state_hash=self.project.state_hash(),
                )
            )
            if st not in stages_touched:
                stages_touched.append(st)

        # Collect lightweight diagnostics
        diagnostics_data: dict[str, Any] | None = None
        if self.project.panel_ids():
            try:
                diag_res = self.bus.execute(
                    self.project,
                    {
                        "type": "inspect_diagnostics",
                        "include_mesh_quality": False,
                        "include_wearability": True,
                    },
                )
                diagnostics_data = copy.deepcopy(diag_res.data)
            except Exception:
                diagnostics_data = None

        suggestions = _build_fit_suggestions(
            self.project,
            diagnostics=diagnostics_data,
            stages_touched=stages_touched,
            language=lang,
        )
        summary = self.project.summary()

        vf = img_res.visual_features
        cat = vf.garment_category if vf is not None else "pattern_sheet"
        meta: dict[str, Any] = {
            "requested_mode": img_res.requested_mode,
            "detected_mode": img_res.detected_mode,
            "routing_reason": img_res.routing_reason,
            "garment_category": cat,
            "template_used": img_res.template_used,
            "initial_iou": img_res.initial_iou,
            "refined_iou": img_res.refined_iou,
            "iou_delta": img_res.iou_delta,
            "width_profile_mae": img_res.width_profile_mae,
            "profile_errors": copy.deepcopy(img_res.profile_errors),
            "refinement_steps": copy.deepcopy(img_res.refinement_steps),
            "visual_features": vf.to_dict() if vf is not None else None,
            "heal_report": copy.deepcopy(img_res.heal_report),
            "drape_qa": copy.deepcopy(img_res.drape_qa),
            "analyzer_source": vf.analyzer_source if vf is not None else "raster_ingest",
            "warnings": list(img_res.warnings),
        }

        if img_res.detected_mode == "pattern_sheet":
            if is_zh:
                reply = (
                    f"已识别为 2D 纸样图模式 (`pattern_sheet`)，提取并修复 {summary['panel_count']} 片裁片、"
                    f"{summary['seam_count']} 条自动缝合线。"
                )
            else:
                reply = (
                    f"Reconstructed 2D pattern sheet (`pattern_sheet`): extracted and healed "
                    f"{summary['panel_count']} panel(s) and {summary['seam_count']} auto-sewn seam(s)."
                )
        else:
            iou_txt = (
                f"Silhouette IoU {img_res.initial_iou:.3f} -> {img_res.refined_iou:.3f}"
                if (img_res.initial_iou is not None and img_res.refined_iou is not None)
                else ""
            )
            drape_txt = ""
            if isinstance(img_res.drape_qa, dict):
                drape_txt = (
                    f"3D 穿模 {img_res.drape_qa['max_penetration_mm']:.2f}mm / 拼缝间隙 {img_res.drape_qa['max_seam_gap_mm']:.2f}mm"
                    if is_zh
                    else f"drape max_pen={img_res.drape_qa['max_penetration_mm']:.2f}mm, seam_gap={img_res.drape_qa['max_seam_gap_mm']:.2f}mm"
                )
            if is_zh:
                reply = (
                    f"已识别服装品类 `{cat}` (模板 `{img_res.template_used}`, {summary['panel_count']} 片裁片)。"
                    f"{iou_txt}{('；' + drape_txt) if drape_txt else ''}。"
                )
            else:
                reply = (
                    f"Reconstructed `{cat}` via template `{img_res.template_used}` ({summary['panel_count']} panels). "
                    f"{iou_txt}{('; ' + drape_txt) if drape_txt else ''}."
                )

        return CopilotTurnResult(
            ok=img_res.ok,
            prompt=prompt or f"[image_to_pattern:{img_res.detected_mode}]",
            reply=reply,
            plan=plan,
            steps=steps,
            stages_touched=stages_touched,
            project_summary=summary,
            diagnostics=diagnostics_data,
            suggestions=suggestions,
            turn_start_history_index=turn_start_idx,
            metadata=meta,
            image_result=img_res,
        )


__all__ = [
    "CopilotTurnResult",
    "GarmentCopilot",
]
