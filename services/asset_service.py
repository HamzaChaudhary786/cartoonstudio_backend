import json
import uuid
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

from config import ASSETS_DIR, STORAGE_DIR
from models.schemas import AssetItem, AssetCategoryType

CATALOG_PATH = ASSETS_DIR / "catalog.json"

DEFAULT_SYSTEM_ASSETS: List[Dict[str, Any]] = [
    {
        "asset_id": "asset_char_leo",
        "name": "Leo The Lion Cub",
        "category": "character",
        "file_path": "procedural://character/lion_cub",
        "file_size": 20480,
        "format": "procedural_3d",
        "tags": ["hero", "lion", "animal", "cub", "gold"],
        "dependencies": [],
        "metadata": {"type": "animal", "body_type": "lion_cub", "is_builtin": True},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z"
    },
    {
        "asset_id": "asset_char_benny",
        "name": "Benny The Rabbit",
        "category": "character",
        "file_path": "procedural://character/bunny",
        "file_size": 18400,
        "format": "procedural_3d",
        "tags": ["rabbit", "animal", "bunny", "friend"],
        "dependencies": [],
        "metadata": {"type": "animal", "body_type": "bunny", "is_builtin": True},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z"
    },
    {
        "asset_id": "asset_char_coco",
        "name": "Coco The Blue Bird",
        "category": "character",
        "file_path": "procedural://character/bird",
        "file_size": 15200,
        "format": "procedural_3d",
        "tags": ["bird", "animal", "blue", "flying"],
        "dependencies": [],
        "metadata": {"type": "animal", "body_type": "bird", "is_builtin": True},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z"
    },
    {
        "asset_id": "asset_env_enchanted_forest",
        "name": "Enchanted Forest Biome",
        "category": "environment",
        "file_path": "procedural://environment/enchanted_forest",
        "file_size": 45000,
        "format": "procedural_3d",
        "tags": ["forest", "trees", "magic", "nature"],
        "dependencies": [],
        "metadata": {"time_of_day": "day", "is_builtin": True},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z"
    },
    {
        "asset_id": "asset_audio_foley_footsteps",
        "name": "Procedural Footstep Foley Suite",
        "category": "audio",
        "file_path": "procedural://audio/foley_footsteps",
        "file_size": 32000,
        "format": "webaudio",
        "tags": ["foley", "footsteps", "grass", "stone", "dirt"],
        "dependencies": [],
        "metadata": {"surfaces": ["grass", "stone", "dirt", "snow"], "is_builtin": True},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z"
    }
]

class AssetService:
    @classmethod
    def _ensure_catalog(cls) -> Dict[str, AssetItem]:
        if not ASSETS_DIR.exists():
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)

        catalog: Dict[str, AssetItem] = {}
        if CATALOG_PATH.exists():
            try:
                data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
                for item_dict in data:
                    item = AssetItem(**item_dict)
                    catalog[item.asset_id] = item
                return catalog
            except Exception as e:
                print(f"[AssetService] Error reading catalog: {e}")

        # Seed with default system assets
        for item_dict in DEFAULT_SYSTEM_ASSETS:
            item = AssetItem(**item_dict)
            catalog[item.asset_id] = item
        cls._save_catalog(catalog)
        return catalog

    @classmethod
    def _save_catalog(cls, catalog: Dict[str, AssetItem]):
        if not ASSETS_DIR.exists():
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        items_data = [item.model_dump() for item in catalog.values()]
        CATALOG_PATH.write_text(json.dumps(items_data, indent=2), encoding="utf-8")

    @classmethod
    def list_assets(
        cls, category: Optional[str] = None, search: Optional[str] = None
    ) -> List[AssetItem]:
        catalog = cls._ensure_catalog()
        assets = list(catalog.values())

        if category and category != "all":
            assets = [a for a in assets if a.category == category]

        if search:
            s = search.lower().strip()
            assets = [
                a for a in assets
                if s in a.name.lower() or any(s in tag.lower() for tag in a.tags)
            ]

        # Sort by updated_at descending
        assets.sort(key=lambda a: a.updated_at, reverse=True)
        return assets

    @classmethod
    def get_asset(cls, asset_id: str) -> Optional[AssetItem]:
        catalog = cls._ensure_catalog()
        return catalog.get(asset_id)

    @classmethod
    def register_asset(cls, asset: AssetItem) -> AssetItem:
        catalog = cls._ensure_catalog()
        now_iso = datetime.utcnow().isoformat() + "Z"
        if not asset.asset_id:
            asset.asset_id = f"asset_{uuid.uuid4().hex[:10]}"
        if not asset.created_at:
            asset.created_at = now_iso
        asset.updated_at = now_iso

        catalog[asset.asset_id] = asset
        cls._save_catalog(catalog)
        return asset

    @classmethod
    def upload_asset_file(
        cls,
        filename: str,
        category: AssetCategoryType,
        content: bytes,
        name: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> AssetItem:
        catalog = cls._ensure_catalog()
        cat_dir = ASSETS_DIR / category
        cat_dir.mkdir(parents=True, exist_ok=True)

        asset_id = f"asset_{category[:4]}_{uuid.uuid4().hex[:8]}"
        ext = Path(filename).suffix.lstrip(".").lower()
        safe_filename = f"{asset_id}_{Path(filename).name}"
        target_path = cat_dir / safe_filename
        target_path.write_bytes(content)

        display_name = name or Path(filename).stem.replace("_", " ").title()
        now_iso = datetime.utcnow().isoformat() + "Z"

        asset = AssetItem(
            asset_id=asset_id,
            name=display_name,
            category=category,
            file_path=f"/storage/assets/{category}/{safe_filename}",
            file_size=len(content),
            format=ext,
            tags=tags or [category, ext],
            dependencies=[],
            metadata={"original_filename": filename},
            created_at=now_iso,
            updated_at=now_iso
        )
        catalog[asset_id] = asset
        cls._save_catalog(catalog)
        return asset

    @classmethod
    def delete_asset(cls, asset_id: str, force: bool = False) -> Tuple[bool, str]:
        catalog = cls._ensure_catalog()
        asset = catalog.get(asset_id)
        if not asset:
            return False, f"Asset '{asset_id}' not found."

        if asset.metadata.get("is_builtin") and not force:
            return False, "Built-in core studio assets cannot be deleted."

        if len(asset.dependencies) > 0 and not force:
            deps_str = ", ".join(asset.dependencies[:3])
            return False, f"Asset is referenced by active scenes/characters ({deps_str}). Use force=true to delete anyway."

        # Delete physical file if local
        if asset.file_path.startswith("/storage/"):
            rel_path = asset.file_path.replace("/storage/", "")
            full_path = STORAGE_DIR / rel_path
            if full_path.exists():
                try:
                    full_path.unlink()
                except Exception as e:
                    print(f"[AssetService] Could not remove physical file: {e}")

        del catalog[asset_id]
        cls._save_catalog(catalog)
        return True, "Asset deleted successfully."

    @classmethod
    def register_dependency(cls, asset_id: str, dependency_ref: str):
        catalog = cls._ensure_catalog()
        if asset_id in catalog:
            if dependency_ref not in catalog[asset_id].dependencies:
                catalog[asset_id].dependencies.append(dependency_ref)
                catalog[asset_id].updated_at = datetime.utcnow().isoformat() + "Z"
                cls._save_catalog(catalog)

    @classmethod
    def remove_dependency(cls, asset_id: str, dependency_ref: str):
        catalog = cls._ensure_catalog()
        if asset_id in catalog:
            if dependency_ref in catalog[asset_id].dependencies:
                catalog[asset_id].dependencies.remove(dependency_ref)
                catalog[asset_id].updated_at = datetime.utcnow().isoformat() + "Z"
                cls._save_catalog(catalog)
