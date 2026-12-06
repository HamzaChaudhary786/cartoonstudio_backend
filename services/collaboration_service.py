import asyncio
import json
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any
from fastapi import WebSocket

from models.schemas import (
    Collaborator,
    SceneLock,
    ReviewComment,
    CollaborationMessage,
    CollaborationRoomState
)

class CollaborationManager:
    """
    Manages in-memory real-time WebSockets rooms, collaborator presence,
    soft scene locks, and directorial review comments.
    """
    def __init__(self):
        # project_id -> room dict
        self._rooms: Dict[str, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    def _ensure_room(self, project_id: str) -> Dict[str, Any]:
        if project_id not in self._rooms:
            self._rooms[project_id] = {
                "connections": {},     # user_id -> WebSocket
                "collaborators": {},   # user_id -> Collaborator
                "locks": {},           # scene_index (int) -> SceneLock
                "comments": [],        # List[ReviewComment]
            }
        return self._rooms[project_id]

    async def register_connection(
        self,
        project_id: str,
        user_id: str,
        collaborator: Collaborator,
        websocket: WebSocket
    ) -> CollaborationRoomState:
        async with self._lock:
            room = self._ensure_room(project_id)
            room["connections"][user_id] = websocket
            collaborator.connected_at = datetime.now(timezone.utc).isoformat()
            collaborator.last_active = collaborator.connected_at
            room["collaborators"][user_id] = collaborator

        # Broadcast new user to all peers in room
        await self.broadcast_to_room(
            project_id=project_id,
            message=CollaborationMessage(
                type="user_joined",
                payload={"collaborator": collaborator.dict()},
                sender_id=user_id,
                timestamp=datetime.now(timezone.utc).isoformat()
            ),
            exclude_user_id=user_id
        )

        return self.get_room_state(project_id)

    async def unregister_connection(self, project_id: str, user_id: str):
        released_locks: List[int] = []
        async with self._lock:
            room = self._rooms.get(project_id)
            if not room:
                return

            if user_id in room["connections"]:
                del room["connections"][user_id]
            if user_id in room["collaborators"]:
                del room["collaborators"][user_id]

            # Automatically release all locks held by this user
            current_locks = list(room["locks"].items())
            for sc_idx, lock in current_locks:
                if lock.user_id == user_id:
                    del room["locks"][sc_idx]
                    released_locks.append(sc_idx)

        # Broadcast user departure and unlocked scenes
        now_iso = datetime.now(timezone.utc).isoformat()
        await self.broadcast_to_room(
            project_id=project_id,
            message=CollaborationMessage(
                type="user_left",
                payload={"user_id": user_id, "released_scene_indices": released_locks},
                sender_id=user_id,
                timestamp=now_iso
            )
        )

    async def claim_scene_lock(
        self,
        project_id: str,
        user_id: str,
        scene_index: int,
        duration_seconds: int = 300
    ) -> Optional[SceneLock]:
        now = datetime.now(timezone.utc)
        async with self._lock:
            room = self._ensure_room(project_id)
            self._clean_expired_locks_sync(room, now)

            existing = room["locks"].get(scene_index)
            if existing and existing.user_id != user_id:
                # Scene is locked by someone else
                return None

            collab = room["collaborators"].get(user_id)
            user_name = collab.name if collab else f"User {user_id[:4]}"
            avatar_color = collab.avatar_color if collab else "#4F46E5"

            expires_at = (now + timedelta(seconds=duration_seconds)).isoformat()
            lock = SceneLock(
                scene_index=scene_index,
                user_id=user_id,
                user_name=user_name,
                avatar_color=avatar_color,
                locked_at=now.isoformat(),
                expires_at=expires_at
            )
            room["locks"][scene_index] = lock

        # Broadcast lock claimed
        await self.broadcast_to_room(
            project_id=project_id,
            message=CollaborationMessage(
                type="scene_locked",
                payload={"lock": lock.dict()},
                sender_id=user_id,
                timestamp=now.isoformat()
            )
        )
        return lock

    async def release_scene_lock(
        self,
        project_id: str,
        user_id: str,
        scene_index: int
    ) -> bool:
        async with self._lock:
            room = self._rooms.get(project_id)
            if not room or scene_index not in room["locks"]:
                return False

            lock = room["locks"][scene_index]
            if lock.user_id != user_id:
                # Cannot release another user's lock unless admin/director
                collab = room["collaborators"].get(user_id)
                if not collab or collab.role != "director":
                    return False

            del room["locks"][scene_index]

        now_iso = datetime.now(timezone.utc).isoformat()
        await self.broadcast_to_room(
            project_id=project_id,
            message=CollaborationMessage(
                type="scene_unlocked",
                payload={"scene_index": scene_index, "released_by": user_id},
                sender_id=user_id,
                timestamp=now_iso
            )
        )
        return True

    def _clean_expired_locks_sync(self, room: Dict[str, Any], now: datetime):
        expired = []
        for sc_idx, lock in room["locks"].items():
            try:
                exp_dt = datetime.fromisoformat(lock.expires_at)
                if exp_dt <= now:
                    expired.append(sc_idx)
            except Exception:
                expired.append(sc_idx)
        for sc_idx in expired:
            del room["locks"][sc_idx]

    async def add_review_comment(
        self,
        project_id: str,
        comment: ReviewComment
    ) -> ReviewComment:
        if not comment.comment_id:
            comment.comment_id = f"rev_{uuid.uuid4().hex[:8]}"
        if not comment.created_at:
            comment.created_at = datetime.now(timezone.utc).isoformat()

        async with self._lock:
            room = self._ensure_room(project_id)
            room["comments"].append(comment)

        await self.broadcast_to_room(
            project_id=project_id,
            message=CollaborationMessage(
                type="comment_added",
                payload={"comment": comment.dict()},
                sender_id=comment.user_id,
                timestamp=comment.created_at
            )
        )
        return comment

    def get_room_state(self, project_id: str) -> CollaborationRoomState:
        now = datetime.now(timezone.utc)
        room = self._ensure_room(project_id)
        self._clean_expired_locks_sync(room, now)

        return CollaborationRoomState(
            project_id=project_id,
            collaborators=list(room["collaborators"].values()),
            locks=list(room["locks"].values()),
            comments=list(room["comments"])
        )

    async def broadcast_to_room(
        self,
        project_id: str,
        message: CollaborationMessage,
        exclude_user_id: Optional[str] = None
    ):
        room = self._rooms.get(project_id)
        if not room:
            return

        payload_json = json.dumps(message.dict())
        stale_users: List[str] = []

        for uid, ws in list(room["connections"].items()):
            if exclude_user_id and uid == exclude_user_id:
                continue
            try:
                await ws.send_text(payload_json)
            except Exception:
                stale_users.append(uid)

        # Clean any silently dropped sockets
        if stale_users:
            for uid in stale_users:
                if uid in room["connections"]:
                    del room["connections"][uid]

# Global singleton collaboration manager
collaboration_service = CollaborationManager()
