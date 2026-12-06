import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from config import PROJECTS_DIR
from models.schemas import Project, ProjectMetadata, ProjectBundle, ProjectSnapshot, SceneDiffResult, Scene

SNAPSHOTS_DIR = PROJECTS_DIR / "snapshots"

class ProjectService:
    @staticmethod
    def _get_project_path(project_id: str) -> Path:
        # Sanitize project_id
        safe_id = "".join(c for c in project_id if c.isalnum() or c in ("-", "_"))
        return PROJECTS_DIR / f"{safe_id}.json"

    @classmethod
    def list_projects(cls) -> List[ProjectMetadata]:
        projects_meta: List[ProjectMetadata] = []
        if not PROJECTS_DIR.exists():
            PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
            return projects_meta

        for file_path in PROJECTS_DIR.glob("*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                meta_data = data.get("metadata", {})
                if not meta_data:
                    meta_data = {
                        "project_id": data.get("project_id", file_path.stem),
                        "title": data.get("title", file_path.stem),
                        "scenes_count": len(data.get("scenes", [])),
                        "created_at": datetime.utcnow().isoformat() + "Z",
                        "updated_at": datetime.utcnow().isoformat() + "Z"
                    }
                meta = ProjectMetadata(**meta_data)
                projects_meta.append(meta)
            except Exception as e:
                print(f"[ProjectService] Warning: Failed to load project {file_path.name}: {e}")

        # Sort by updated_at descending
        projects_meta.sort(key=lambda p: p.updated_at, reverse=True)
        return projects_meta

    @classmethod
    def get_project(cls, project_id: str) -> Optional[Project]:
        path = cls._get_project_path(project_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Project(**data)
        except Exception as e:
            print(f"[ProjectService] Error reading project {project_id}: {e}")
            return None

    @classmethod
    def save_project(cls, project: Project) -> Project:
        if not PROJECTS_DIR.exists():
            PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

        now_iso = datetime.utcnow().isoformat() + "Z"
        if not project.project_id:
            project.project_id = f"proj_{uuid.uuid4().hex[:10]}"

        # Sync metadata
        if not project.metadata.project_id:
            project.metadata.project_id = project.project_id
        if not project.metadata.created_at:
            project.metadata.created_at = now_iso
        project.metadata.updated_at = now_iso
        project.metadata.scenes_count = len(project.scenes)
        project.metadata.total_duration = sum(s.duration_seconds for s in project.scenes)

        path = cls._get_project_path(project.project_id)
        path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
        return project

    @classmethod
    def delete_project(cls, project_id: str) -> bool:
        path = cls._get_project_path(project_id)
        if path.exists():
            try:
                path.unlink()
                return True
            except Exception as e:
                print(f"[ProjectService] Error deleting project {project_id}: {e}")
                return False
        return False

    @classmethod
    def export_project_bundle(cls, project_id: str) -> Optional[ProjectBundle]:
        project = cls.get_project(project_id)
        if not project:
            return None
        return ProjectBundle(
            version="2.0",
            project=project,
            exported_at=datetime.utcnow().isoformat() + "Z",
            client_version="1.0.0"
        )

    @classmethod
    def import_project_bundle(cls, bundle_data: Dict[str, Any]) -> Project:
        if "project" in bundle_data:
            proj_data = bundle_data["project"]
        else:
            proj_data = bundle_data

        project = Project(**proj_data)
        # Ensure it has a valid ID
        if not project.project_id:
            project.project_id = f"proj_{uuid.uuid4().hex[:10]}"
        return cls.save_project(project)

    # -------------------------------------------------------------
    # Module 35: Version Control, Scene Diffing & Snapshotting
    # -------------------------------------------------------------

    @classmethod
    def create_snapshot(cls, project_id: str, tag: str, description: str = "") -> Optional[ProjectSnapshot]:
        """Creates a non-destructive versioned recovery point snapshot of the project."""
        project = cls.get_project(project_id)
        if not project:
            return None

        if not SNAPSHOTS_DIR.exists():
            SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

        snapshot_id = f"snap_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.utcnow().isoformat() + "Z"
        data_str = project.model_dump_json()

        snapshot = ProjectSnapshot(
            snapshot_id=snapshot_id,
            project_id=project_id,
            tag=tag,
            description=description,
            created_at=now_iso,
            scenes_count=len(project.scenes),
            data_json=data_str
        )

        snap_file = SNAPSHOTS_DIR / f"{project_id}_{snapshot_id}.json"
        snap_file.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
        return snapshot

    @classmethod
    def list_snapshots(cls, project_id: str) -> List[ProjectSnapshot]:
        """Lists all snapshots for a given project sorted newest first."""
        if not SNAPSHOTS_DIR.exists():
            return []
        snapshots: List[ProjectSnapshot] = []
        for f in SNAPSHOTS_DIR.glob(f"{project_id}_*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                snapshots.append(ProjectSnapshot(**data))
            except Exception as e:
                print(f"[ProjectService] Warning reading snapshot {f.name}: {e}")
        snapshots.sort(key=lambda s: s.created_at, reverse=True)
        return snapshots

    @classmethod
    def restore_snapshot(cls, project_id: str, snapshot_id: str) -> Optional[Project]:
        """Restores a project to a previous snapshot state."""
        snap_file = SNAPSHOTS_DIR / f"{project_id}_{snapshot_id}.json"
        if not snap_file.exists():
            return None
        try:
            snap_data = json.loads(snap_file.read_text(encoding="utf-8"))
            project_data = json.loads(snap_data["data_json"])
            restored_project = Project(**project_data)
            return cls.save_project(restored_project)
        except Exception as e:
            print(f"[ProjectService] Error restoring snapshot {snapshot_id}: {e}")
            return None

    @classmethod
    def diff_scenes(cls, scene_a: Scene, scene_b: Scene) -> SceneDiffResult:
        """Compares two scene versions and returns list of changed fields."""
        changed: List[str] = []
        details: Dict[str, Any] = {}

        fields_to_check = [
            "narration_text", "visual_prompt", "camera_movement", "action",
            "environment", "character_id", "character_emotion", "duration_seconds"
        ]

        for f in fields_to_check:
            val_a = getattr(scene_a, f, None)
            val_b = getattr(scene_b, f, None)
            if val_a != val_b:
                changed.append(f)
                details[f] = {"from": val_a, "to": val_b}

        # Check dialogue lines length or text
        d_a = [d.text for d in (scene_a.dialogue_lines or [])]
        d_b = [d.text for d in (scene_b.dialogue_lines or [])]
        if d_a != d_b:
            changed.append("dialogue_lines")
            details["dialogue_lines"] = {"count_a": len(d_a), "count_b": len(d_b)}

        return SceneDiffResult(
            scene_index=scene_a.scene_index,
            has_changes=len(changed) > 0,
            changed_fields=changed,
            details=details
        )

