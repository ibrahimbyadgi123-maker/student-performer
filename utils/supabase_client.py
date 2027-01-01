"""
utils/supabase_client.py
------------------------
Lightweight Supabase REST (PostgREST) helper for storing and reading
student prediction records from the Streamlit dashboard.

Configuration lookup order:
1. Streamlit secrets (`st.secrets["SUPABASE_URL"]`, `st.secrets["SUPABASE_KEY"]`)
2. Environment variables (`SUPABASE_URL`, `SUPABASE_KEY`)
"""

from __future__ import annotations

import os
from pathlib import Path
import tomllib
from typing import Any

import requests
import streamlit as st

TABLE_NAME = "student_predictions"
REQUEST_TIMEOUT_SECONDS = 10
PROJECT_SECRETS_PATH = Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"


def _read_local_secrets_file() -> dict[str, Any]:
    """Read project-local .streamlit/secrets.toml even when launched from another cwd."""
    if not PROJECT_SECRETS_PATH.exists():
        return {}
    try:
        with PROJECT_SECRETS_PATH.open("rb") as fh:
            data = tomllib.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_supabase_config() -> tuple[str | None, str | None]:
    """Read Supabase URL and publishable/anon API key from Streamlit secrets, project secrets file, or env vars."""
    url: str | None = None
    key: str | None = None

    try:
        if "SUPABASE_URL" in st.secrets:
            url = str(st.secrets["SUPABASE_URL"]).strip()
        if "SUPABASE_KEY" in st.secrets:
            key = str(st.secrets["SUPABASE_KEY"]).strip()
    except Exception:
        # Secrets file may not exist in cwd; fall back to project-local file and env vars.
        pass

    if not url or not key:
        local_secrets = _read_local_secrets_file()
        if not url and local_secrets.get("SUPABASE_URL"):
            url = str(local_secrets["SUPABASE_URL"]).strip()
        if not key and local_secrets.get("SUPABASE_KEY"):
            key = str(local_secrets["SUPABASE_KEY"]).strip()

    if not url:
        url = os.getenv("SUPABASE_URL", "").strip() or None
    if not key:
        key = (
            os.getenv("SUPABASE_KEY", "").strip()
            or os.getenv("SUPABASE_ANON_KEY", "").strip()
            or None
        )

    if url:
        url = url.rstrip("/")

    return url, key


def is_supabase_configured() -> bool:
    """Return True when both SUPABASE_URL and SUPABASE_KEY are available."""
    url, key = get_supabase_config()
    return bool(url and key)


def _build_headers(api_key: str, prefer: str | None = None) -> dict[str, str]:
    """Build PostgREST request headers compatible with both sb_publishable_ and legacy JWT keys."""
    headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
    }
    # Legacy JWT anon keys should also be passed as Bearer token; opaque sb_ keys only need apikey.
    if not api_key.startswith("sb_"):
        headers["Authorization"] = f"Bearer {api_key}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def save_student_prediction(
    student_name: str,
    study_hours: float,
    attendance_percentage: float,
    previous_marks: float,
    predicted_category: str,
    confidence_pct: float | None = None,
    probabilities: dict[str, float] | None = None,
    model_name: str | None = None,
    is_synthetic_data: bool = False,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """
    Insert a student prediction record into Supabase.

    Returns:
        (success, inserted_row, error_message)
    """
    url, api_key = get_supabase_config()
    if not url or not api_key:
        return (
            False,
            None,
            "Supabase is not configured. Set SUPABASE_URL and SUPABASE_KEY in .streamlit/secrets.toml or environment variables.",
        )

    endpoint = f"{url}/rest/v1/{TABLE_NAME}"
    payload: dict[str, Any] = {
        "student_name": student_name,
        "study_hours": float(study_hours),
        "attendance_percentage": float(attendance_percentage),
        "previous_marks": float(previous_marks),
        "predicted_category": predicted_category,
        "confidence_pct": float(confidence_pct) if confidence_pct is not None else None,
        "probabilities": probabilities,
        "model_name": model_name,
        "is_synthetic_data": bool(is_synthetic_data),
    }

    try:
        response = requests.post(
            endpoint,
            headers=_build_headers(api_key, prefer="return=representation"),
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        return False, None, f"Network error while saving to Supabase: {exc}"

    if response.status_code not in (200, 201):
        try:
            detail = response.json()
        except ValueError:
            detail = response.text
        return False, None, f"Supabase rejected the insert (HTTP {response.status_code}): {detail}"

    try:
        rows = response.json()
        inserted = rows[0] if isinstance(rows, list) and rows else None
    except ValueError:
        inserted = None

    return True, inserted, None


def fetch_student_predictions(limit: int = 500) -> tuple[bool, list[dict[str, Any]], str | None]:
    """
    Fetch stored student prediction records from Supabase, newest first.

    Returns:
        (success, records, error_message)
    """
    url, api_key = get_supabase_config()
    if not url or not api_key:
        return (
            False,
            [],
            "Supabase is not configured. Set SUPABASE_URL and SUPABASE_KEY in .streamlit/secrets.toml or environment variables.",
        )

    endpoint = f"{url}/rest/v1/{TABLE_NAME}"
    params = {
        "select": (
            "id,student_name,study_hours,attendance_percentage,previous_marks,"
            "predicted_category,confidence_pct,probabilities,model_name,"
            "is_synthetic_data,created_at"
        ),
        "order": "created_at.desc",
        "limit": str(limit),
    }

    try:
        response = requests.get(
            endpoint,
            headers=_build_headers(api_key),
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        return False, [], f"Network error while loading history from Supabase: {exc}"

    if response.status_code != 200:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text
        return False, [], f"Supabase read failed (HTTP {response.status_code}): {detail}"

    try:
        data = response.json()
        if isinstance(data, list):
            return True, data, None
        return False, [], "Unexpected response format from Supabase."
    except ValueError as exc:
        return False, [], f"Invalid JSON returned from Supabase: {exc}"
