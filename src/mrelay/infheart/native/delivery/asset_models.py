# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/studio/assets/models.py
# MRelay 2026-12-14: retain the browser fields. Jobs own paths and file metadata.
from dataclasses import dataclass, field


@dataclass(slots=True)
class AssetCollection:
    name: str
    id: str
    parent_id: str = ""
    query: dict = field(default_factory=dict)


@dataclass(slots=True)
class ManagedAsset:
    favorite: bool = False
    tags: list[str] = field(default_factory=list)
    hidden: bool = False
    note: str = ""
    category: str = ""
    collection_ids: list[str] = field(default_factory=list)
    rating: int = 0
    source_url: str = ""
    media_info: dict = field(default_factory=dict)
    storage_mode: str = "managed"


@dataclass(slots=True)
class AssetLibrarySnapshot:
    revision: int = 0
    assets: dict[str, ManagedAsset] = field(default_factory=dict)
    collections: dict[str, AssetCollection] = field(default_factory=dict)
