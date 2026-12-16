"""Online CC0 PBR texture & stock photo search/download client (stdlib-only)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from gtt.core.io import SUPPORTED_EXTENSIONS, detect_map_type
from gtt.core.models import MapType, NormalFormat

USER_AGENT = "GameTextureTools/3.1 (+https://github.com/GameTextureTools)"
FetcherFn = Callable[[str, dict[str, str]], bytes]

_POLYHAVEN_CATALOG: Optional[dict[str, Any]] = None

_PH_SLOT_SPECS: tuple[tuple[MapType, tuple[str, ...], tuple[str, ...], NormalFormat], ...] = (
    (
        MapType.ALBEDO,
        ("diffuse", "diff", "albedo", "basecolor", "col", "col_1", "col_01", "col1", "coll1", "color"),
        ("col", "diff"),
        NormalFormat.DIRECTX,
    ),
    (MapType.ROUGHNESS, ("rough", "roughness", "rough_ao"), (), NormalFormat.DIRECTX),
    (MapType.METALLIC, ("metal", "metallic", "metalness"), (), NormalFormat.DIRECTX),
    (MapType.AO, ("ao", "ambientocclusion", "occ"), (), NormalFormat.DIRECTX),
    (MapType.HEIGHT, ("displacement", "disp", "height", "bump"), (), NormalFormat.DIRECTX),
    (MapType.OPACITY, ("opacity", "alpha", "mask", "transparency"), (), NormalFormat.DIRECTX),
    (MapType.EMISSION, ("emission", "emissive", "emit"), (), NormalFormat.DIRECTX),
)

_ACG_SUFFIX_TO_MAP: dict[str, tuple[MapType, NormalFormat]] = {
    "color": (MapType.ALBEDO, NormalFormat.DIRECTX),
    "albedo": (MapType.ALBEDO, NormalFormat.DIRECTX),
    "diffuse": (MapType.ALBEDO, NormalFormat.DIRECTX),
    "normaldx": (MapType.NORMAL, NormalFormat.DIRECTX),
    "normalgl": (MapType.NORMAL, NormalFormat.OPENGL),
    "roughness": (MapType.ROUGHNESS, NormalFormat.DIRECTX),
    "metalness": (MapType.METALLIC, NormalFormat.DIRECTX),
    "metallic": (MapType.METALLIC, NormalFormat.DIRECTX),
    "ambientocclusion": (MapType.AO, NormalFormat.DIRECTX),
    "ao": (MapType.AO, NormalFormat.DIRECTX),
    "displacement": (MapType.HEIGHT, NormalFormat.DIRECTX),
    "height": (MapType.HEIGHT, NormalFormat.DIRECTX),
    "opacity": (MapType.OPACITY, NormalFormat.DIRECTX),
    "emission": (MapType.EMISSION, NormalFormat.DIRECTX),
}


class OnlineProvider(str, Enum):
    """Supported online texture & photo providers."""

    POLYHAVEN = "Poly Haven (CC0 PBR)"
    AMBIENTCG = "ambientCG (CC0 PBR)"
    OPENVERSE = "Openverse (CC0 Photos)"
    PEXELS = "Pexels (Stock Photos)"

    @property
    def is_pbr_provider(self) -> bool:
        return self in {OnlineProvider.POLYHAVEN, OnlineProvider.AMBIENTCG}

    @property
    def needs_api_key(self) -> bool:
        return self == OnlineProvider.PEXELS


@dataclass
class OnlineTextureItem:
    """Normalized search result item across online providers."""

    provider: OnlineProvider
    asset_id: str
    name: str
    thumbnail_url: str
    license_label: str
    tags: tuple[str, ...] = ()
    is_pbr_set: bool = False
    download_meta: dict[str, Any] = field(default_factory=dict)


def default_cache_dir() -> Path:
    base = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[3]
    )
    return base / "downloads"


def clear_catalog_cache() -> None:
    """Reset cached Poly Haven catalog (primarily for tests)."""
    global _POLYHAVEN_CATALOG
    _POLYHAVEN_CATALOG = None


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "OnlineTexture"


def _http_get_bytes(
    url: str,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 20.0,
    fetcher: Optional[FetcherFn] = None,
) -> bytes:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    if fetcher is not None:
        return fetcher(url, req_headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 401 and "api.pexels.com" in url:
            raise ValueError("Invalid Pexels API key (HTTP 401). Check your key at pexels.com/api.") from exc
        raise


def _http_get_json(
    url: str,
    headers: Optional[dict[str, str]] = None,
    fetcher: Optional[FetcherFn] = None,
) -> Any:
    raw = _http_get_bytes(url, headers=headers, fetcher=fetcher)
    return json.loads(raw.decode("utf-8"))


def _search_polyhaven(query: str, limit: int, page: int, fetcher: Optional[FetcherFn]) -> list[OnlineTextureItem]:
    global _POLYHAVEN_CATALOG
    if _POLYHAVEN_CATALOG is None:
        data = _http_get_json("https://api.polyhaven.com/assets?t=textures", fetcher=fetcher)
        if not isinstance(data, dict):
            raise ValueError("Unexpected Poly Haven catalog response.")
        _POLYHAVEN_CATALOG = data

    tokens = [t.lower() for t in re.split(r"\s+", query.strip()) if t]
    matches: list[tuple[int, str, dict[str, Any]]] = []

    for aid, entry in _POLYHAVEN_CATALOG.items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or aid)
        tags = [str(t) for t in entry.get("tags", [])]
        cats = [str(c) for c in entry.get("categories", [])]
        haystack = " ".join([aid, name, *tags, *cats]).lower()
        if all(tok in haystack for tok in tokens):
            dl_count = int(entry.get("download_count") or 0)
            matches.append((dl_count, aid, entry))

    matches.sort(key=lambda row: row[0], reverse=True)
    start = max(0, (page - 1) * limit)
    end = start + limit

    out: list[OnlineTextureItem] = []
    for _cnt, aid, entry in matches[start:end]:
        thumb = str(
            entry.get("thumbnail_url")
            or f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png?width=256&height=256"
        )
        out.append(
            OnlineTextureItem(
                provider=OnlineProvider.POLYHAVEN,
                asset_id=aid,
                name=str(entry.get("name") or aid),
                thumbnail_url=thumb,
                license_label="CC0 • PBR",
                tags=tuple(str(t) for t in entry.get("tags", [])[:6]),
                is_pbr_set=True,
            )
        )
    return out


def _search_ambientcg(query: str, limit: int, page: int, fetcher: Optional[FetcherFn]) -> list[OnlineTextureItem]:
    offset = max(0, (page - 1) * limit)
    url = (
        f"https://ambientcg.com/api/v2/full_json"
        f"?type=Material&include=downloadData,imageData&limit={limit}&offset={offset}&sort=Popular"
    )
    if query.strip():
        url += f"&q={urllib.parse.quote(query.strip())}"

    payload = _http_get_json(url, fetcher=fetcher)
    assets = payload.get("foundAssets", []) if isinstance(payload, dict) else []

    out: list[OnlineTextureItem] = []
    for asset in assets:
        aid = str(asset.get("assetId") or "")
        if not aid:
            continue
        previews = asset.get("previewImage") or {}
        if not isinstance(previews, dict):
            previews = {}
        thumb = ""
        for pref in ("256-PNG", "512-PNG", "128-PNG", "256-JPG"):
            if previews.get(pref):
                thumb = str(previews[pref])
                break
        if not thumb and previews:
            thumb = str(next(iter(previews.values())))

        zips: dict[str, str] = {}
        dl_list = (
            asset.get("downloadFolders", {})
            .get("default", {})
            .get("downloadFiletypeCategories", {})
            .get("zip", {})
            .get("downloads", [])
        )
        if isinstance(dl_list, list):
            for entry in dl_list:
                if not isinstance(entry, dict):
                    continue
                attr = str(entry.get("attribute") or "")
                link = str(entry.get("fullDownloadPath") or entry.get("downloadLink") or "")
                if attr and link:
                    zips[attr] = link

        if not thumb or not zips:
            continue

        out.append(
            OnlineTextureItem(
                provider=OnlineProvider.AMBIENTCG,
                asset_id=aid,
                name=str(asset.get("displayName") or aid),
                thumbnail_url=thumb,
                license_label="CC0 • PBR",
                tags=tuple(str(t) for t in asset.get("tags", [])[:6]),
                is_pbr_set=True,
                download_meta={"zips": zips},
            )
        )
    return out


def _search_openverse(query: str, limit: int, page: int, fetcher: Optional[FetcherFn]) -> list[OnlineTextureItem]:
    q = urllib.parse.quote(query.strip() or "seamless texture")
    page_size = min(max(1, int(limit)), 20)
    url = f"https://api.openverse.org/v1/images/?q={q}&license=cc0,pdm&page={page}&page_size={page_size}"
    try:
        payload = _http_get_json(url, fetcher=fetcher)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            if page > 1:
                raise ValueError("Openverse anonymous pagination limit reached (401). Refine your search keywords.") from exc
            raise ValueError("Openverse anonymous rate limit reached (HTTP 401). Try again shortly.") from exc
        raise
    results = payload.get("results", []) if isinstance(payload, dict) else []

    out: list[OnlineTextureItem] = []
    for item in results:
        img_url = str(item.get("url") or "")
        thumb = str(item.get("thumbnail") or "")
        if not img_url or not thumb:
            continue
        title = str(item.get("title") or item.get("id") or "Photo").strip()
        lic = str(item.get("license") or "cc0").upper()
        out.append(
            OnlineTextureItem(
                provider=OnlineProvider.OPENVERSE,
                asset_id=str(item.get("id") or _slug(title)),
                name=title[:64],
                thumbnail_url=thumb,
                license_label=f"{lic} • Photo",
                is_pbr_set=False,
                download_meta={"url": img_url},
            )
        )
    return out


def _search_pexels(
    query: str,
    limit: int,
    page: int,
    api_key: str,
    fetcher: Optional[FetcherFn],
) -> list[OnlineTextureItem]:
    key = api_key.strip()
    if not key:
        raise ValueError("Pexels requires a free API key. Paste your key above (from pexels.com/api).")
    q = urllib.parse.quote(query.strip() or "texture")
    url = f"https://api.pexels.com/v1/search?query={q}&per_page={limit}&page={page}"
    payload = _http_get_json(url, headers={"Authorization": key}, fetcher=fetcher)
    photos = payload.get("photos", []) if isinstance(payload, dict) else []

    out: list[OnlineTextureItem] = []
    for photo in photos:
        src = photo.get("src") or {}
        thumb = str(src.get("medium") or src.get("small") or "")
        dl_url = str(src.get("large2x") or src.get("original") or src.get("large") or "")
        if not thumb or not dl_url:
            continue
        pid = str(photo.get("id") or "pexels")
        alt = str(photo.get("alt") or f"Pexels_{pid}").strip()
        out.append(
            OnlineTextureItem(
                provider=OnlineProvider.PEXELS,
                asset_id=pid,
                name=alt[:64] or f"Pexels_{pid}",
                thumbnail_url=thumb,
                license_label="Pexels • Photo",
                is_pbr_set=False,
                download_meta={"url": dl_url},
            )
        )
    return out


def search_online_textures(
    provider: OnlineProvider,
    query: str = "",
    limit: int = 24,
    page: int = 1,
    api_key: str = "",
    fetcher: Optional[FetcherFn] = None,
) -> list[OnlineTextureItem]:
    """Search online CC0 PBR libraries or stock photo providers."""
    if provider == OnlineProvider.POLYHAVEN:
        return _search_polyhaven(query, limit=limit, page=page, fetcher=fetcher)
    if provider == OnlineProvider.AMBIENTCG:
        return _search_ambientcg(query, limit=limit, page=page, fetcher=fetcher)
    if provider == OnlineProvider.OPENVERSE:
        return _search_openverse(query, limit=limit, page=page, fetcher=fetcher)
    if provider == OnlineProvider.PEXELS:
        return _search_pexels(query, limit=limit, page=page, api_key=api_key, fetcher=fetcher)
    raise ValueError(f"Unsupported provider: {provider}")


def fetch_thumbnail_bytes(
    url: str,
    cache_dir: Optional[Path] = None,
    fetcher: Optional[FetcherFn] = None,
) -> bytes:
    """Download or read cached thumbnail image bytes."""
    root = (cache_dir or default_cache_dir()) / "_thumbs"
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
    thumb_path = root / f"{digest}.img"
    if thumb_path.is_file() and thumb_path.stat().st_size > 0:
        return thumb_path.read_bytes()
    data = _http_get_bytes(url, timeout=15.0, fetcher=fetcher)
    if data:
        thumb_path.write_bytes(data)
    return data


def _resolve_ph_key(
    lower_keys: dict[str, str],
    exact_cands: tuple[str, ...],
    prefixes: tuple[str, ...] = (),
) -> Optional[str]:
    for cand in exact_cands:
        if cand in lower_keys:
            return lower_keys[cand]
    if prefixes:
        for lk in sorted(lower_keys):
            if any(lk.startswith(pref) for pref in prefixes):
                return lower_keys[lk]
    return None


def _pick_ph_file_url(res_dict: dict[str, Any], res_pref: str) -> Optional[tuple[str, str, str]]:
    chosen_res = None
    for cand in (res_pref, "1k", "2k", "4k", *res_dict.keys()):
        if isinstance(res_dict.get(cand), dict):
            chosen_res = cand
            break
    if chosen_res is None:
        return None
    fmt_dict = res_dict[chosen_res]
    for fmt in ("png", "jpg"):
        if isinstance(fmt_dict.get(fmt), dict) and fmt_dict[fmt].get("url"):
            return str(fmt_dict[fmt]["url"]), fmt, chosen_res
    return None


def _download_polyhaven_asset(
    item: OnlineTextureItem,
    resolution: str,
    cache_root: Path,
    progress_cb: Optional[Callable[[str], None]],
    fetcher: Optional[FetcherFn],
) -> tuple[dict[MapType, tuple[Path, NormalFormat]], str]:
    files_json = _http_get_json(f"https://api.polyhaven.com/files/{item.asset_id}", fetcher=fetcher)
    if not isinstance(files_json, dict):
        raise ValueError(f"Invalid Poly Haven files metadata for {item.asset_id}.")

    lower_keys = {
        k.lower(): k
        for k, v in files_json.items()
        if isinstance(v, dict) and k.lower() not in ("blend", "gltf", "mtlx")
    }

    res_pref = resolution.lower()
    asset_dir = cache_root / "polyhaven" / f"{_slug(item.asset_id)}_{res_pref}"
    asset_dir.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[MapType, str, NormalFormat]] = []
    for map_type, exact_cands, prefixes, fmt in _PH_SLOT_SPECS:
        matched = _resolve_ph_key(lower_keys, exact_cands, prefixes)
        if matched:
            targets.append((map_type, matched, fmt))

    if "nor_dx" in lower_keys:
        targets.append((MapType.NORMAL, lower_keys["nor_dx"], NormalFormat.DIRECTX))
    elif "nor_gl" in lower_keys:
        targets.append((MapType.NORMAL, lower_keys["nor_gl"], NormalFormat.OPENGL))

    mapped: dict[MapType, tuple[Path, NormalFormat]] = {}
    for map_type, ph_key, norm_fmt in targets:
        picked = _pick_ph_file_url(files_json[ph_key], res_pref)
        if picked is None:
            continue
        dl_url, ext, _chosen_res = picked
        url_name = Path(urllib.parse.urlparse(dl_url).path).name
        if not url_name:
            url_name = f"{_slug(item.asset_id)}_{ph_key}.{ext}"
        out_path = asset_dir / url_name
        if not out_path.is_file() or out_path.stat().st_size == 0:
            if progress_cb:
                progress_cb(f"Downloading {url_name}...")
            out_path.write_bytes(_http_get_bytes(dl_url, timeout=45.0, fetcher=fetcher))
        mapped[map_type] = (out_path, norm_fmt)

    if not mapped:
        raise ValueError(f"No supported PNG/JPG texture maps found for {item.name}.")
    return mapped, _slug(item.name or item.asset_id)


def _download_ambientcg_asset(
    item: OnlineTextureItem,
    resolution: str,
    cache_root: Path,
    progress_cb: Optional[Callable[[str], None]],
    fetcher: Optional[FetcherFn],
) -> tuple[dict[MapType, tuple[Path, NormalFormat]], str]:
    zips: dict[str, str] = item.download_meta.get("zips", {})
    if not zips:
        raise ValueError(f"No ZIP downloads listed for {item.asset_id}.")

    res_u = resolution.upper()
    chosen_attr = None
    for cand in (f"{res_u}-PNG", f"{res_u}-JPG", "1K-PNG", "1K-JPG", "2K-JPG", *zips.keys()):
        if cand in zips:
            chosen_attr = cand
            break
    if chosen_attr is None:
        raise ValueError(f"No compatible resolution archive for {item.asset_id}.")

    base_dir = cache_root / "ambientcg"
    base_dir.mkdir(parents=True, exist_ok=True)
    zip_path = base_dir / f"{_slug(item.asset_id)}_{chosen_attr}.zip"
    extract_dir = base_dir / f"{_slug(item.asset_id)}_{chosen_attr}"

    if not zip_path.is_file() or zip_path.stat().st_size == 0:
        if progress_cb:
            progress_cb(f"Downloading {item.asset_id} ({chosen_attr})...")
        zip_path.write_bytes(_http_get_bytes(zips[chosen_attr], timeout=60.0, fetcher=fetcher))

    extract_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[MapType, NormalFormat, Path, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            fname = Path(member.filename).name
            if not fname or fname.startswith("."):
                continue
            p = Path(fname)
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS or "_PREVIEW" in fname.upper():
                continue
            stem = p.stem
            if "_" not in stem:
                continue
            suffix_tok = stem.rsplit("_", 1)[-1].lower()
            resolved = _ACG_SUFFIX_TO_MAP.get(suffix_tok)
            if resolved is None:
                mt, meta = detect_map_type(Path(suffix_tok + p.suffix))
                if mt is None:
                    continue
                resolved = (mt, meta.get("normal_format", NormalFormat.DIRECTX))
            dest = extract_dir / fname
            if not dest.is_file() or dest.stat().st_size == 0:
                dest.write_bytes(zf.read(member.filename))
            candidates.append((resolved[0], resolved[1], dest, suffix_tok))

    mapped: dict[MapType, tuple[Path, NormalFormat]] = {}
    for mt, norm_fmt, dest, suffix_tok in candidates:
        if mt == MapType.NORMAL and mt in mapped:
            if suffix_tok == "normaldx":
                mapped[mt] = (dest, NormalFormat.DIRECTX)
            continue
        mapped[mt] = (dest, norm_fmt)

    if not mapped:
        raise ValueError(f"ZIP archive for {item.asset_id} contained no recognized PBR textures.")
    return mapped, _slug(item.asset_id)


def _download_single_photo(
    item: OnlineTextureItem,
    cache_root: Path,
    progress_cb: Optional[Callable[[str], None]],
    fetcher: Optional[FetcherFn],
) -> tuple[dict[MapType, tuple[Path, NormalFormat]], str]:
    dl_url = str(item.download_meta.get("url") or "")
    if not dl_url:
        raise ValueError(f"Missing image URL for {item.name}.")
    ext = Path(urllib.parse.urlparse(dl_url).path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        ext = ".jpg"
    folder = cache_root / item.provider.name.lower()
    folder.mkdir(parents=True, exist_ok=True)
    clean_name = _slug(item.name or item.asset_id)[:40]
    out_path = folder / f"{clean_name}_{_slug(item.asset_id)[:12]}{ext}"
    if not out_path.is_file() or out_path.stat().st_size == 0:
        if progress_cb:
            progress_cb(f"Downloading {clean_name}...")
        out_path.write_bytes(_http_get_bytes(dl_url, timeout=45.0, fetcher=fetcher))
    return {MapType.ALBEDO: (out_path, NormalFormat.DIRECTX)}, clean_name


def download_online_asset(
    item: OnlineTextureItem,
    resolution: str = "1K",
    cache_root: Optional[Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    fetcher: Optional[FetcherFn] = None,
) -> tuple[dict[MapType, tuple[Path, NormalFormat]], str]:
    """Download an online PBR asset or photo and return ({MapType: (path, NormalFormat)}, material_name)."""
    root = cache_root or default_cache_dir()
    if item.provider == OnlineProvider.POLYHAVEN:
        return _download_polyhaven_asset(item, resolution, root, progress_cb, fetcher)
    if item.provider == OnlineProvider.AMBIENTCG:
        return _download_ambientcg_asset(item, resolution, root, progress_cb, fetcher)
    return _download_single_photo(item, root, progress_cb, fetcher)
