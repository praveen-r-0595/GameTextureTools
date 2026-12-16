"""Offline mocked unit tests for Poly Haven, ambientCG, Openverse, and Pexels client logic."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from gtt.core.models import MapType, NormalFormat
from gtt.core.online import (
    OnlineProvider,
    clear_catalog_cache,
    default_cache_dir,
    download_online_asset,
    fetch_thumbnail_bytes,
    search_online_textures,
)


def _png_bytes(color: tuple[int, int, int] = (180, 90, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_polyhaven_search_and_download(tmp_path: Path) -> None:
    clear_catalog_cache()
    calls: list[tuple[str, dict[str, str]]] = []
    sample_png = _png_bytes()

    catalog = {
        "red_brick_03": {
            "name": "Red Brick 03",
            "tags": ["brick", "wall"],
            "categories": ["brick"],
            "download_count": 5000,
            "thumbnail_url": "https://cdn.polyhaven.com/red_brick_03.png",
        },
        "oak_wood_01": {
            "name": "Oak Wood 01",
            "tags": ["wood", "planks"],
            "categories": ["wood"],
            "download_count": 9000,
            "thumbnail_url": "https://cdn.polyhaven.com/oak_wood_01.png",
        },
    }
    files_meta = {
        "Diffuse": {"1k": {"png": {"url": "https://dl.polyhaven.org/red_brick_03_diff_1k.png"}}},
        "nor_dx": {"1k": {"png": {"url": "https://dl.polyhaven.org/red_brick_03_nor_dx_1k.png"}}},
        "nor_gl": {"1k": {"png": {"url": "https://dl.polyhaven.org/red_brick_03_nor_gl_1k.png"}}},
        "Rough": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/red_brick_03_rough_1k.jpg"}}},
        "Bump": {"1k": {"png": {"url": "https://dl.polyhaven.org/red_brick_03_bump_1k.png"}}},
        "AO": {"1k": {"exr": {"url": "https://dl.polyhaven.org/red_brick_03_ao_1k.exr"}}},
    }

    def _fetcher(url: str, headers: dict[str, str]) -> bytes:
        calls.append((url, headers))
        if "api.polyhaven.com/assets" in url:
            return json.dumps(catalog).encode()
        if "api.polyhaven.com/files/red_brick_03" in url:
            return json.dumps(files_meta).encode()
        return sample_png

    results = search_online_textures(OnlineProvider.POLYHAVEN, query="brick", fetcher=_fetcher)
    assert len(results) == 1
    assert results[0].asset_id == "red_brick_03"
    assert results[0].is_pbr_set
    assert "User-Agent" in calls[0][1]

    # Catalog cache hit: second search doesn't re-fetch /assets
    all_items = search_online_textures(OnlineProvider.POLYHAVEN, query="", fetcher=_fetcher)
    assert [i.asset_id for i in all_items] == ["oak_wood_01", "red_brick_03"]
    assert sum(1 for u, _ in calls if "/assets" in u) == 1

    slot_map, mat_name = download_online_asset(results[0], resolution="1K", cache_root=tmp_path, fetcher=_fetcher)
    assert mat_name == "Red_Brick_03"
    assert slot_map[MapType.ALBEDO][0].is_file()
    assert slot_map[MapType.NORMAL][1] == NormalFormat.DIRECTX
    assert slot_map[MapType.ROUGHNESS][0].is_file()
    assert slot_map[MapType.HEIGHT][0].is_file()  # Bump fallback -> Height, never overwrites Normal
    assert MapType.AO not in slot_map  # EXR-only AO skipped cleanly
    assert not any("nor_gl" in p.name for p, _ in slot_map.values())


def test_polyhaven_col_and_mask_variants(tmp_path: Path) -> None:
    clear_catalog_cache()
    sample_png = _png_bytes()
    catalog = {
        "fabric_pattern_07": {
            "name": "Fabric Pattern 07",
            "tags": ["fabric"],
            "download_count": 1000,
        }
    }
    files_meta = {
        "col_1": {"1k": {"png": {"url": "https://dl.polyhaven.org/fabric_pattern_07_col_1_1k.png"}}},
        "col_2": {"1k": {"png": {"url": "https://dl.polyhaven.org/fabric_pattern_07_col_2_1k.png"}}},
        "Mask": {"1k": {"png": {"url": "https://dl.polyhaven.org/fabric_pattern_07_mask_1k.png"}}},
        "nor_gl": {"1k": {"png": {"url": "https://dl.polyhaven.org/fabric_pattern_07_nor_gl_1k.png"}}},
        "Rough": {"1k": {"png": {"url": "https://dl.polyhaven.org/fabric_pattern_07_rough_1k.png"}}},
    }

    def _fetcher(url: str, _hdr: dict[str, str]) -> bytes:
        if "/assets" in url:
            return json.dumps(catalog).encode()
        if "/files/" in url:
            return json.dumps(files_meta).encode()
        return sample_png

    items = search_online_textures(OnlineProvider.POLYHAVEN, query="fabric", fetcher=_fetcher)
    slot_map, _ = download_online_asset(items[0], resolution="1K", cache_root=tmp_path, fetcher=_fetcher)
    assert MapType.ALBEDO in slot_map and "col_1" in slot_map[MapType.ALBEDO][0].name
    assert MapType.OPACITY in slot_map and "mask" in slot_map[MapType.OPACITY][0].name
    assert slot_map[MapType.NORMAL][1] == NormalFormat.OPENGL
    assert MapType.ROUGHNESS in slot_map


def test_ambientcg_search_and_zip_extract(tmp_path: Path) -> None:
    png = _png_bytes((90, 120, 140))
    zip_data = _zip_bytes(
        {
            "Metal064.png": png,
            "Metal064_PREVIEW.jpg": png,
            "Metal064_1K-PNG_Color.png": png,
            "Metal064_1K-PNG_Metalness.png": png,
            "Metal064_1K-PNG_NormalDX.png": png,
            "Metal064_1K-PNG_NormalGL.png": png,
            "Metal064_1K-PNG_Roughness.png": png,
            "Metal064_1K-PNG.mtlx": b"<xml/>",
        }
    )
    acg_payload = {
        "numberOfResults": 1,
        "foundAssets": [
            {
                "assetId": "Metal064",
                "displayName": "Metal 064",
                "tags": ["metal"],
                "previewImage": {"256-PNG": "https://ambientcg.com/get?file=Metal064_256.png"},
                "downloadFolders": {
                    "default": {
                        "downloadFiletypeCategories": {
                            "zip": {
                                "downloads": [
                                    {
                                        "attribute": "1K-PNG",
                                        "fullDownloadPath": "https://ambientcg.com/get?file=Metal064_1K-PNG.zip",
                                    }
                                ]
                            }
                        }
                    }
                },
            }
        ],
    }

    def _fetcher(url: str, _hdr: dict[str, str]) -> bytes:
        if "full_json" in url:
            return json.dumps(acg_payload).encode()
        return zip_data

    items = search_online_textures(OnlineProvider.AMBIENTCG, query="metal", fetcher=_fetcher)
    assert len(items) == 1
    assert items[0].is_pbr_set

    slot_map, mat_name = download_online_asset(items[0], resolution="1K", cache_root=tmp_path, fetcher=_fetcher)
    assert mat_name == "Metal064"
    assert slot_map[MapType.ALBEDO][0].name == "Metal064_1K-PNG_Color.png"
    assert slot_map[MapType.METALLIC][0].name == "Metal064_1K-PNG_Metalness.png"
    assert slot_map[MapType.NORMAL] == (slot_map[MapType.NORMAL][0], NormalFormat.DIRECTX)
    assert "NormalDX" in slot_map[MapType.NORMAL][0].name
    assert slot_map[MapType.ROUGHNESS][0].name == "Metal064_1K-PNG_Roughness.png"


def test_openverse_clamps_page_size_and_pexels_and_thumb_cache(tmp_path: Path) -> None:
    png = _png_bytes((40, 180, 120))
    saw_auth: list[str] = []
    ov_urls: list[str] = []

    def _fetcher(url: str, hdr: dict[str, str]) -> bytes:
        if "api.openverse.org" in url:
            ov_urls.append(url)
            return json.dumps(
                {
                    "results": [
                        {
                            "id": "ov-1",
                            "title": "Rough_Metal_Edge_Door",
                            "license": "cc0",
                            "thumbnail": "https://api.openverse.org/thumb/1",
                            "url": "https://example.com/door.jpg",
                        }
                    ]
                }
            ).encode()
        if "api.pexels.com" in url:
            saw_auth.append(hdr.get("Authorization", ""))
            return json.dumps(
                {
                    "photos": [
                        {
                            "id": 42,
                            "alt": "Normal_Wall_Photo",
                            "src": {
                                "medium": "https://images.pexels.com/42_med.jpg",
                                "large2x": "https://images.pexels.com/42_l2x.jpg",
                            },
                        }
                    ]
                }
            ).encode()
        return png

    ov = search_online_textures(OnlineProvider.OPENVERSE, query="door", limit=24, fetcher=_fetcher)
    assert len(ov) == 1 and not ov[0].is_pbr_set
    assert "page_size=20" in ov_urls[0]  # Strict Openverse anonymous cap avoids HTTP 401
    ov_map, _ = download_online_asset(ov[0], cache_root=tmp_path, fetcher=_fetcher)
    assert list(ov_map.keys()) == [MapType.ALBEDO]  # Words in title never mis-route to Metallic/Roughness/Edge

    with pytest.raises(ValueError, match="API key"):
        search_online_textures(OnlineProvider.PEXELS, query="brass", api_key="", fetcher=_fetcher)

    px = search_online_textures(OnlineProvider.PEXELS, query="brass", api_key="secret123", fetcher=_fetcher)
    assert len(px) == 1 and saw_auth == ["secret123"]
    px_map, _ = download_online_asset(px[0], cache_root=tmp_path, fetcher=_fetcher)
    assert list(px_map.keys()) == [MapType.ALBEDO]

    # Thumb disk cache hits on second call without hitting fetcher again
    fetch_count = 0

    def _thumb_fetcher(_url: str, _hdr: dict[str, str]) -> bytes:
        nonlocal fetch_count
        fetch_count += 1
        return png

    d1 = fetch_thumbnail_bytes("https://cdn.test/t1.png", cache_dir=tmp_path, fetcher=_thumb_fetcher)
    d2 = fetch_thumbnail_bytes("https://cdn.test/t1.png", cache_dir=tmp_path, fetcher=_thumb_fetcher)
    assert d1 == d2 == png
    assert fetch_count == 1

    cache_dir = default_cache_dir()
    assert cache_dir.name == "downloads"
    assert (cache_dir.parent / "src").is_dir()
