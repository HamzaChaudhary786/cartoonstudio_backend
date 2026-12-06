import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from models.schemas import DistributedTask

"""
Anima 3D Distributed Task Queue & Worker Coordination Engine
Module 39: 10s Heartbeat Tracking, Task Reassignment on Timeout, & Idempotent Keys
"""

class JobQueueService:
    _tasks: Dict[str, DistributedTask] = {}
    _idempotent_index: Dict[str, str] = {}  # idempotent_key -> task_id
    _worker_heartbeats: Dict[str, float] = {}  # worker_id -> timestamp

    @classmethod
    def record_worker_heartbeat(cls, worker_id: str) -> None:
        """Records a heartbeat ping from a worker pod."""
        cls._worker_heartbeats[worker_id] = time.time()

    @classmethod
    def enqueue_task(cls, task_type: str, payload: Dict[str, Any], idempotent_key: str) -> DistributedTask:
        """Enqueues a task or returns existing task if idempotent_key exists."""
        if idempotent_key in cls._idempotent_index:
            existing_id = cls._idempotent_index[idempotent_key]
            if existing_id in cls._tasks:
                return cls._tasks[existing_id]

        task_id = f"task_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.utcnow().isoformat() + "Z"
        task = DistributedTask(
            task_id=task_id,
            idempotent_key=idempotent_key,
            task_type=task_type,
            payload=payload,
            status="queued",
            created_at=now_iso,
            updated_at=now_iso,
            retry_count=0
        )
        cls._tasks[task_id] = task
        cls._idempotent_index[idempotent_key] = task_id
        return task

    @classmethod
    def claim_task(cls, worker_id: str, supported_types: Optional[List[str]] = None) -> Optional[DistributedTask]:
        """Worker claims the oldest queued task matching supported types."""
        cls.record_worker_heartbeat(worker_id)
        now_iso = datetime.utcnow().isoformat() + "Z"

        for task in cls._tasks.values():
            if task.status == "queued":
                if not supported_types or task.task_type in supported_types:
                    task.status = "running"
                    task.assigned_worker_id = worker_id
                    task.updated_at = now_iso
                    return task
        return None

    @classmethod
    def complete_task(cls, task_id: str) -> bool:
        """Marks a running task as completed."""
        task = cls._tasks.get(task_id)
        if task:
            task.status = "completed"
            task.updated_at = datetime.utcnow().isoformat() + "Z"
            return True
        return False

    @classmethod
    def reassign_dead_worker_tasks(cls, timeout_seconds: float = 30.0) -> List[str]:
        """
        Reassigns tasks assigned to workers whose heartbeat timed out (>30s)
        back to 'queued' state with incremented retry count.
        """
        now = time.time()
        dead_workers = set()
        for w_id, last_hb in cls._worker_heartbeats.items():
            if now - last_hb > timeout_seconds:
                dead_workers.add(w_id)

        reassigned_task_ids: List[str] = []
        now_iso = datetime.utcnow().isoformat() + "Z"

        for task in cls._tasks.values():
            if task.status == "running" and task.assigned_worker_id in dead_workers:
                task.status = "queued"
                task.assigned_worker_id = None
                task.retry_count += 1
                task.updated_at = now_iso
                reassigned_task_ids.append(task.task_id)

        return reassigned_task_ids
