import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional
from models.schemas import UserRoleType, AuditLogEntry

"""
Anima 3D Enterprise Security & Access Control
Module 38: Role-Based Access Control (RBAC), Rate Limiting, and Audit Logging
"""

ROLE_PERMISSIONS: Dict[UserRoleType, List[str]] = {
  "Owner": ["*"],
  "Director": ["project:read", "project:write", "scene:edit", "audio:generate", "render:dispatch", "qa:audit"],
  "Animator": ["project:read", "scene:edit", "animation:pose", "curve:edit"],
  "Viewer": ["project:read", "render:view"],
}

class SecurityService:
    _audit_logs: List[AuditLogEntry] = []
    _rate_limit_buckets: Dict[str, Dict[str, float]] = {}

    @classmethod
    def check_permission(cls, role: UserRoleType, action: str) -> bool:
        """Verifies if the specified role is authorized for the action."""
        perms = ROLE_PERMISSIONS.get(role, [])
        if "*" in perms:
            return True
        return action in perms

    @classmethod
    def check_rate_limit(cls, client_ip: str, max_requests: int = 60, window_seconds: float = 60.0) -> bool:
        """Token-bucket rate limiter per IP address."""
        now = time.time()
        bucket = cls._rate_limit_buckets.get(client_ip)
        if not bucket or now - bucket["start"] > window_seconds:
            cls._rate_limit_buckets[client_ip] = {"start": now, "count": 1}
            return True

        if bucket["count"] < max_requests:
            bucket["count"] += 1
            return True
        return False

    @classmethod
    def log_audit(
        cls,
        user_id: str,
        user_role: UserRoleType,
        action: str,
        resource_type: str,
        resource_id: str,
        ip_address: str = "127.0.0.1",
        status: str = "success"
    ) -> AuditLogEntry:
        """Records an immutable security audit event."""
        entry = AuditLogEntry(
            log_id=f"audit_{uuid.uuid4().hex[:12]}",
            timestamp=datetime.utcnow().isoformat() + "Z",
            user_id=user_id,
            user_role=user_role,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=ip_address,
            status=status  # type: ignore
        )
        cls._audit_logs.append(entry)
        return entry

    @classmethod
    def get_audit_logs(cls, limit: int = 50) -> List[AuditLogEntry]:
        """Returns recent audit events, newest first."""
        return sorted(cls._audit_logs, key=lambda x: x.timestamp, reverse=True)[:limit]
