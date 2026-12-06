"""
Anima 3D Production Analytics & Compute Cost Engine
Module 42: Render Durations, GPU/CPU Compute Hours, AI Token Ingestion, & Budget Alerting
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from models.schemas import AnalyticsMetricSummary, SceneCostItem
from services.project_service import ProjectService

# Unit pricing constants (USD)
GPU_HOURLY_RATE = 0.80       # Cloud GPU A10G / RTX 4090 ($/hr)
CPU_HOURLY_RATE = 0.15       # Cloud CPU Rendering ($/hr)
LLM_PER_1K_TOKENS = 0.0005   # Gemini / Claude input/output ($/1k tokens)
TTS_PER_1K_CHARS = 0.015     # Edge-TTS / Neural Voice ($/1k characters)

class AnalyticsService:
    _project_events: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def record_usage(
        cls,
        project_id: str,
        render_seconds: float = 0.0,
        is_gpu: bool = True,
        tokens_used: int = 0,
        scene_index: Optional[int] = None
    ) -> None:
        """Records compute and token usage for a production project."""
        if project_id not in cls._project_events:
            cls._project_events[project_id] = {
                "render_seconds": 0.0,
                "gpu_seconds": 0.0,
                "cpu_seconds": 0.0,
                "tokens_used": 0,
                "scenes": {}
            }

        data = cls._project_events[project_id]
        data["render_seconds"] += render_seconds
        if is_gpu:
            data["gpu_seconds"] += render_seconds
        else:
            data["cpu_seconds"] += render_seconds
        data["tokens_used"] += tokens_used

        if scene_index is not None:
            s_map = data["scenes"]
            if scene_index not in s_map:
                s_map[scene_index] = {"render_seconds": 0.0, "tokens": 0}
            s_map[scene_index]["render_seconds"] += render_seconds
            s_map[scene_index]["tokens"] += tokens_used

    @classmethod
    def get_project_analytics(cls, project_id: str, budget_limit_usd: float = 50.0) -> AnalyticsMetricSummary:
        """
        Calculates comprehensive production analytics, GPU/CPU hours,
        AI token expenditures, and budget status.
        """
        events = cls._project_events.get(project_id, {})
        project = ProjectService.get_project(project_id)

        scenes_count = len(project.scenes) if project and project.scenes else 1
        total_anim_seconds = sum(s.duration_seconds for s in project.scenes) if project and project.scenes else 30.0

        recorded_render_sec = events.get("render_seconds", 0.0)
        gpu_sec = events.get("gpu_seconds", 0.0)
        cpu_sec = events.get("cpu_seconds", 0.0)
        total_tokens = events.get("tokens_used", 0)

        # Baseline estimates if not fully rendered yet
        if recorded_render_sec == 0.0:
            gpu_sec = total_anim_seconds * 1.8  # ~1.8x real-time rendering
            cpu_sec = total_anim_seconds * 0.4
            recorded_render_sec = gpu_sec + cpu_sec
        if total_tokens == 0:
            total_tokens = scenes_count * 650  # ~650 tokens per screenplay scene

        gpu_hours = gpu_sec / 3600.0
        cpu_hours = cpu_sec / 3600.0

        gpu_cost = gpu_hours * GPU_HOURLY_RATE
        cpu_cost = cpu_hours * CPU_HOURLY_RATE
        token_cost = (total_tokens / 1000.0) * LLM_PER_1K_TOKENS
        total_cost = round(gpu_cost + cpu_cost + token_cost, 4)

        anim_minutes = max(total_anim_seconds / 60.0, 0.01)
        cost_per_minute = round(total_cost / anim_minutes, 4)

        # Per-scene breakdown
        breakdown: List[SceneCostItem] = []
        if project and project.scenes:
            for s in project.scenes:
                s_dur = s.duration_seconds or 5.0
                s_render = s_dur * 1.8
                s_tokens = 650
                s_cost = round(((s_render / 3600.0) * GPU_HOURLY_RATE) + ((s_tokens / 1000.0) * LLM_PER_1K_TOKENS), 4)
                breakdown.append(SceneCostItem(
                    scene_index=s.scene_index,
                    duration_seconds=round(s_dur, 2),
                    render_time_seconds=round(s_render, 2),
                    ai_tokens_used=s_tokens,
                    estimated_cost_usd=s_cost
                ))
        else:
            breakdown.append(SceneCostItem(
                scene_index=1,
                duration_seconds=round(total_anim_seconds, 2),
                render_time_seconds=round(recorded_render_sec, 2),
                ai_tokens_used=total_tokens,
                estimated_cost_usd=total_cost
            ))

        return AnalyticsMetricSummary(
            project_id=project_id,
            total_render_duration_seconds=round(recorded_render_sec, 2),
            gpu_compute_hours=round(gpu_hours, 4),
            cpu_compute_hours=round(cpu_hours, 4),
            total_ai_tokens=total_tokens,
            estimated_cost_usd=total_cost,
            cost_per_animation_minute=cost_per_minute,
            budget_limit_usd=budget_limit_usd,
            is_budget_exceeded=total_cost > budget_limit_usd,
            scene_cost_breakdown=breakdown
        )
