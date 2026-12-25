"""
Stateless Google Drive helper for Vercel serverless functions.
Each function call creates its own service — no shared state.
"""

import logging
import time
import socket
import ssl
from typing import List, Dict, Optional, Callable

logger = logging.getLogger("drive")
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload

from .credentials import get_drive_credentials, DRIVE_INPUT_FOLDER_ID, DRIVE_OUTPUT_FOLDER_ID


_SVC = None


def _build_service():
    """Reuse the Drive client on a warm function. Building it fetches the API description."""
    global _SVC
    if _SVC is not None:
        return _SVC
    creds = get_drive_credentials()
    _SVC = build("drive", "v3", credentials=creds, cache_discovery=False)
    return _SVC


def _is_transient(error: Exception) -> bool:
    if isinstance(error, (socket.timeout, ConnectionError, ssl.SSLError)):
        return True
    s = str(error).lower()
    return any(
        k in s
        for k in [
            "decryption_failed",
            "connection reset",
            "connection aborted",
            "temporarily unavailable",
            "deadline exceeded",
            "bad status line",
            "record layer failure",
        ]
    )


def _retry(fn, description: str, retries: int = 3, backoff: float = 1.5):
    global _SVC
    last = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            last = e
            # A dropped SSL socket stays inside the cached client. Drop it
            # so the next attempt opens a new connection.
            if _is_transient(e):
                _SVC = None
            if not _is_transient(e) or attempt == retries:
                break
            time.sleep(backoff ** attempt)
    raise RuntimeError(f"{description}: {last}")


def get_all_projects() -> List[Dict]:
    svc = _build_service()
    projects: List[Dict] = []
    page_token = None
    while True:
        params = {
            "q": f"'{DRIVE_INPUT_FOLDER_ID}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
            "fields": "nextPageToken, files(id, name)",
            "pageSize": 1000,
            "orderBy": "name",
        }
        if page_token:
            params["pageToken"] = page_token
        results = _retry(lambda p=params: svc.files().list(**p).execute(), "list projects")
        for f in results.get("files", []):
            fid = f.get("id")
            if fid:
                projects.append({"id": fid, "name": f.get("name") or f"Unnamed ({fid[:8]})"})
        page_token = results.get("nextPageToken")
        if not page_token:
            break
    seen = set()
    unique = []
    for p in projects:
        if p["id"] not in seen:
            seen.add(p["id"])
            unique.append(p)
    unique.sort(key=lambda x: x["name"].lower())
    return unique


JAY_BRANDING_NAME = "Jay Taank Real Estate"


def _is_jay_branding(name: str) -> bool:
    compact = "".join(ch.lower() for ch in (name or "") if ch.isalnum())
    return "taank" in compact


def _ensure_jay_branding(svc, project_id: str, brandings: List[Dict]) -> List[Dict]:
    """Show Jay Taank even when the project folder has not been created yet.

    File-type folders are copied from another branding in the same project so
    the new brand can use the same Floor Plans / Price list choices.
    """
    if any(_is_jay_branding(b.get("name") or "") for b in brandings):
        return brandings
    try:
        folder_id = find_or_create_folder(svc, project_id, JAY_BRANDING_NAME)
        source_types: List[str] = []
        for branding in brandings:
            source_types = get_file_types(branding["id"])
            if source_types:
                break
        if source_types:
            raw_id = find_or_create_folder(svc, folder_id, "Raw")
            for file_type in source_types:
                find_or_create_folder(svc, raw_id, file_type)
        brandings.append({"id": folder_id, "name": JAY_BRANDING_NAME})
    except Exception as exc:
        logger.warning("Could not add Jay Taank branding folder: %s", exc)
    return brandings


def get_brandings(project_id: str) -> List[Dict]:
    svc = _build_service()
    brandings: List[Dict] = []
    page_token = None
    while True:
        params = {
            "q": f"'{project_id}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
            "fields": "nextPageToken, files(id, name)",
            "pageSize": 100,
        }
        if page_token:
            params["pageToken"] = page_token
        results = _retry(lambda p=params: svc.files().list(**p).execute(), "list brandings")
        for f in results.get("files", []):
            fid = f.get("id")
            if fid:
                brandings.append({"id": fid, "name": f.get("name") or f"Unnamed ({fid[:8]})"})
        page_token = results.get("nextPageToken")
        if not page_token:
            break
    brandings = _ensure_jay_branding(svc, project_id, brandings)
    brandings.sort(key=lambda x: x["name"].lower())
    return brandings


def get_file_types(branding_id: str) -> List[str]:
    svc = _build_service()
    try:
        raw = svc.files().list(
            q=f"name='Raw' and '{branding_id}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
            fields="files(id)",
            pageSize=1,
        ).execute()
        folders = raw.get("files", [])
        if not folders:
            return []
        raw_id = folders[0]["id"]
        types: List[str] = []
        page_token = None
        while True:
            params = {
                "q": f"'{raw_id}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
                "fields": "nextPageToken, files(name)",
                "pageSize": 100,
                "orderBy": "name",
            }
            if page_token:
                params["pageToken"] = page_token
            res = svc.files().list(**params).execute()
            types.extend(f["name"] for f in res.get("files", []))
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        types.sort()
        return types
    except Exception:
        return []


def find_or_create_folder(svc, parent_id: str, name: str) -> str:
    res = _retry(
        lambda: _build_service().files().list(
            q=f"name='{name}' and '{parent_id}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
            fields="files(id)",
            pageSize=1,
        ).execute(),
        f"find folder '{name}'",
    )
    files = res.get("files", [])
    if files:
        return files[0]["id"]
    meta = {"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]}
    folder = _retry(
        lambda: _build_service().files().create(body=meta, fields="id").execute(),
        f"create folder '{name}'",
    )
    return folder["id"]


def list_files_in_folder(svc, folder_id: str) -> List[Dict]:
    files: List[Dict] = []
    page_token = None
    while True:
        params = {
            "q": f"'{folder_id}' in parents and trashed=false and mimeType!='application/vnd.google-apps.folder'",
            "fields": "nextPageToken, files(id, name, mimeType, size, modifiedTime)",
            "pageSize": 1000,
        }
        if page_token:
            params["pageToken"] = page_token
        res = _retry(lambda p=params: _build_service().files().list(**p).execute(), "list files")
        files.extend(res.get("files", []))
        page_token = res.get("nextPageToken")
        if not page_token:
            break
    files.sort(key=lambda x: (x.get("name") or "").lower())
    return files


def _cannot_trash(exc: BaseException) -> bool:
    """True when Drive refused because this account cannot change that file."""
    msg = str(exc).lower()
    return (
        "insufficientfilepermissions" in msg
        or "insufficient permissions" in msg
        or "does not have sufficient permissions" in msg
    )


def trash_files(svc, folder_id: str) -> Dict:
    """Move files in a folder to trash. Files this account cannot change are skipped."""
    files = list_files_in_folder(svc, folder_id)
    deleted: List[str] = []
    skipped: List[str] = []
    for f in files:
        fid = f["id"]
        name = f.get("name", fid)
        try:
            _retry(
                lambda fid=fid: _build_service().files().update(fileId=fid, body={"trashed": True}).execute(),
                f"trash '{name}'",
            )
            deleted.append(name)
        except Exception as exc:
            if not _cannot_trash(exc):
                raise
            logger.warning("Left '%s' in place: %s", name, exc)
            skipped.append(name)
    return {"deleted": deleted, "skipped": skipped}


def _borrow_project_folder_name(project_folder: str, branding_folder: str) -> Optional[str]:
    """Find the project-name folder used by another branding in this output project."""
    siblings = _retry(
        lambda: _build_service().files().list(
            q=f"'{project_folder}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
            fields="files(id, name)",
            pageSize=20,
        ).execute(),
        "list output brandings",
    )
    for sibling in siblings.get("files", []):
        if sibling.get("id") == branding_folder:
            continue
        children = _retry(
            lambda sid=sibling["id"]: _build_service().files().list(
                q=f"'{sid}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
                fields="files(id, name)",
                pageSize=10,
            ).execute(),
            "list branding folders",
        )
        for child in children.get("files", []):
            name = child.get("name") or ""
            if name and name not in ("Raw", "AI data"):
                return name
    return None


def resolve_destination(project_name: str, branding_name: str, file_type: str):
    svc = _build_service()
    project_folder = find_or_create_folder(svc, DRIVE_OUTPUT_FOLDER_ID, project_name)
    branding_folder = find_or_create_folder(svc, project_folder, branding_name)
    res = _retry(
        lambda: _build_service().files().list(
            q=f"'{branding_folder}' in parents and trashed=false and mimeType='application/vnd.google-apps.folder'",
            fields="files(id, name)",
            pageSize=10,
        ).execute(),
        "list branding folders",
    )
    project_name_folder = None
    clean_project_name = None
    for folder in res.get("files", []):
        if folder["name"] not in ["Raw", "AI data"]:
            project_name_folder = folder
            clean_project_name = folder["name"]
            break
    if not project_name_folder:
        # A newly added branding has no project-name folder yet. Reuse the name
        # the other brandings in this project already use.
        borrowed = _borrow_project_folder_name(project_folder, branding_folder)
        if not borrowed:
            raise RuntimeError(f"No project name folder under {branding_name}")
        project_name_folder = {"id": find_or_create_folder(svc, branding_folder, borrowed)}
        clean_project_name = borrowed
    file_type_id = find_or_create_folder(svc, project_name_folder["id"], file_type)
    return {
        "svc": svc,
        "file_type_folder_id": file_type_id,
        "clean_project_name": clean_project_name,
        "output_path": f"{project_name}/{branding_name}/{clean_project_name}/{file_type}",
    }


def inspect_output(project_name: str, branding_name: str, file_type: str) -> Dict:
    try:
        dest = resolve_destination(project_name, branding_name, file_type)
        files = list_files_in_folder(dest["svc"], dest["file_type_folder_id"])
        return {
            "ok": True,
            "output_path": dest["output_path"],
            "folder_id": dest["file_type_folder_id"],
            "files": files,
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "output_path": f"{project_name}/{branding_name}/.../{file_type}",
            "folder_id": None,
            "files": [],
        }


def upload_bytes(svc, data: bytes, file_name: str, folder_id: str) -> Dict:
    import io

    meta = {"name": file_name, "parents": [folder_id]}

    def create():
        media = MediaIoBaseUpload(io.BytesIO(data), mimetype="application/pdf", resumable=True)
        return _build_service().files().create(
            body=meta, media_body=media, fields="id, name, webViewLink, size"
        ).execute()

    uploaded = _retry(create, f"upload '{file_name}'")
    return {
        "id": uploaded["id"],
        "name": uploaded["name"],
        "webViewLink": uploaded.get("webViewLink", f"https://drive.google.com/file/d/{uploaded['id']}/view"),
        "size": uploaded.get("size", len(data)),
    }
