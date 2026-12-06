"""
Render Farm Service
Manages distributed asynchronous render worker pods, priority queues (high/normal/batch),
live cluster telemetry, and job lifecycle.
"""

import time
import asyncio
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from models.schemas import (
    WorkerPod,
    RenderFarmJob,
    DispatchRenderFarmRequest,
    FarmJobStatus,
    JobPriority,
)

class RenderFarmService:
    _workers: Dict[str, WorkerPod] = {}
    _jobs: Dict[str, RenderFarmJob] = {}
    _initialized: bool = False

    @classmethod
    def initialize(cls):
        if cls._initialized:
            return
        
        # Seed 3 dedicated production worker pods across multi-cloud regions
        cls._workers = {
            "worker-us-east-1a": WorkerPod(
                id="worker-us-east-1a",
                name="AWS US-East GPU Pod 01",
                region="us-east-1",
                status="idle",
                gpu_device="NVIDIA A10G (24GB)",
                cpu_usage_pct=14.2,
                memory_usage_mb=3200.0,
                completed_jobs=12,
                render_fps=28.5,
                last_heartbeat=datetime.utcnow().isoformat(),
            ),
            "worker-eu-west-1b": WorkerPod(
                id="worker-eu-west-1b",
                name="Cloudflare EU-West Render Node",
                region="eu-west-1",
                status="idle",
                gpu_device="NVIDIA L4 (24GB)",
                cpu_usage_pct=9.5,
                memory_usage_mb=2100.0,
                completed_jobs=8,
                render_fps=24.0,
                last_heartbeat=datetime.utcnow().isoformat(),
            ),
            "worker-ap-south-1a": WorkerPod(
                id="worker-ap-south-1a",
                name="Asia-Pacific Edge Render Pod",
                region="ap-south-1",
                status="idle",
                gpu_device="NVIDIA RTX 4090 (24GB)",
                cpu_usage_pct=18.0,
                memory_usage_mb=4100.0,
                completed_jobs=19,
                render_fps=34.2,
                last_heartbeat=datetime.utcnow().isoformat(),
            ),
        }

        # Seed sample recent job history
        sample_job = RenderFarmJob(
            job_id="farm_job_seed_01",
            project_title="Leo's Forest Adventure (Master 4K)",
            priority="high",
            status="completed",
            progress_pct=100.0,
            current_frame=720,
            total_frames=720,
            assigned_worker_id="worker-ap-south-1a",
            created_at=datetime.utcnow().isoformat(),
            eta_seconds=0.0,
            video_url="/storage/renders/sample_4k_render.mp4",
        )
        cls._jobs[sample_job.job_id] = sample_job

        cls._initialized = True

    @classmethod
    def list_workers(cls) -> List[WorkerPod]:
        cls.initialize()
        # Update heartbeats
        now = datetime.utcnow().isoformat()
        for w in cls._workers.values():
            w.last_heartbeat = now
        return list(cls._workers.values())

    @classmethod
    def get_worker(cls, worker_id: str) -> Optional[WorkerPod]:
        cls.initialize()
        return cls._workers.get(worker_id)

    @classmethod
    def list_jobs(cls) -> List[RenderFarmJob]:
        cls.initialize()
        # Sort high priority first, then normal, then batch, then reverse timestamp
        prio_order = {"high": 0, "normal": 1, "batch": 2}
        return sorted(
            list(cls._jobs.values()),
            key=lambda j: (prio_order.get(j.priority, 1), j.created_at),
            reverse=False,
        )

    @classmethod
    def get_job(cls, job_id: str) -> Optional[RenderFarmJob]:
        cls.initialize()
        return cls._jobs.get(job_id)

    @classmethod
    def dispatch_job(cls, req: DispatchRenderFarmRequest) -> RenderFarmJob:
        cls.initialize()
        job_id = f"farm_job_{uuid.uuid4().hex[:8]}"
        scene_count = len(req.scenes) if req.scenes else 4
        fps = req.fps or 30
        total_frames = scene_count * fps * 3  # roughly 3s per scene

        # Select an idle worker if available
        idle_worker = next((w for w in cls._workers.values() if w.status == "idle"), None)
        assigned_id = idle_worker.id if idle_worker else None

        job = RenderFarmJob(
            job_id=job_id,
            project_title=req.project_title or "Untitled 3D Feature",
            priority=req.priority or "normal",
            status="rendering" if idle_worker else "queued",
            progress_pct=0.0,
            current_frame=0,
            total_frames=total_frames,
            assigned_worker_id=assigned_id,
            created_at=datetime.utcnow().isoformat(),
            eta_seconds=float(total_frames) / 28.0,
        )
        cls._jobs[job_id] = job

        if idle_worker:
            idle_worker.status = "busy"
            idle_worker.active_job_id = job_id
            idle_worker.cpu_usage_pct = 78.5
            idle_worker.memory_usage_mb += 1800.0

            # Launch asynchronous simulation task
            asyncio.create_task(cls._simulate_render_progress(job_id, idle_worker.id, total_frames))

        return job

    @classmethod
    async def _simulate_render_progress(cls, job_id: str, worker_id: str, total_frames: int):
        """Simulates distributed frame rendering progress over time."""
        steps = 10
        step_duration = 0.5
        for i in range(1, steps + 1):
            await asyncio.sleep(step_duration)
            job = cls._jobs.get(job_id)
            if not job or job.status == "cancelled":
                break
            
            job.progress_pct = round((float(i) / float(steps)) * 100.0, 1)
            job.current_frame = int((float(i) / float(steps)) * total_frames)
            job.eta_seconds = max(0.0, round((steps - i) * step_duration, 1))

        final_job = cls._jobs.get(job_id)
        if final_job and final_job.status != "cancelled":
            final_job.status = "completed"
            final_job.progress_pct = 100.0
            final_job.current_frame = total_frames
            final_job.eta_seconds = 0.0
            final_job.video_url = f"/storage/renders/{job_id}.mp4"

        # Free worker
        worker = cls._workers.get(worker_id)
        if worker and worker.active_job_id == job_id:
            worker.status = "idle"
            worker.active_job_id = None
            worker.completed_jobs += 1
            worker.cpu_usage_pct = 12.0
            worker.memory_usage_mb = max(2000.0, worker.memory_usage_mb - 1800.0)

    @classmethod
    def cancel_job(cls, job_id: str) -> bool:
        cls.initialize()
        job = cls._jobs.get(job_id)
        if not job:
            return False

        job.status = "cancelled"
        job.eta_seconds = 0.0

        if job.assigned_worker_id:
            worker = cls._workers.get(job.assigned_worker_id)
            if worker and worker.active_job_id == job_id:
                worker.status = "idle"
                worker.active_job_id = None
                worker.cpu_usage_pct = 12.0

        return True

    @classmethod
    def get_cluster_stats(cls) -> Dict[str, Any]:
        cls.initialize()
        workers = list(cls._workers.values())
        total_fps = sum(w.render_fps for w in workers)
        active_workers = sum(1 for w in workers if w.status == "busy")
        total_completed = sum(w.completed_jobs for w in workers)
        return {
            "total_workers": len(workers),
            "active_workers": active_workers,
            "idle_workers": len(workers) - active_workers,
            "cluster_throughput_fps": round(total_fps, 1),
            "total_jobs_completed": total_completed,
            "queued_jobs": sum(1 for j in cls._jobs.values() if j.status == "queued"),
            "rendering_jobs": sum(1 for j in cls._jobs.values() if j.status == "rendering"),
        }
