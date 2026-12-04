"""Dual-backend database layer: Supabase PostgreSQL (PostgREST) with automatic SQLite fallback.
Supports role-based authentication (admin, faculty, student), bulk onboarding,
learning takeaway storage, and randomized MCQ quiz score persistence.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from src.config import LOCAL_DB_PATH, PASS_SCORE_THRESHOLD, PROGRESS_TABLE, USERS_TABLE


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hash_password(password: str, salt: str = "pgcp_ai_nlp_cv_2026") -> str:
    """Deterministic salted SHA-256 hash suitable for stateless verification."""
    raw = f"{salt}::{password}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_password(password: str, stored_hash: str) -> bool:
    return hash_password(password) == stored_hash


def _get_secret(key: str, default: str = "") -> str:
    """Safely read secrets from environment variables or Streamlit secrets."""
    val = os.environ.get(key, "")
    if val:
        return val.strip()
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


class DatabaseManager:
    """Unified persistence manager supporting Supabase PostgREST and SQLite fallback."""

    def __init__(self, db_path: str = LOCAL_DB_PATH, force_sqlite: bool = False):
        self.db_path = db_path
        self.supabase_url = "" if force_sqlite else _get_secret("SUPABASE_URL").rstrip("/")
        if self.supabase_url.endswith("/rest/v1"):
            self.supabase_url = self.supabase_url[: -len("/rest/v1")]
        self.supabase_key = "" if force_sqlite else _get_secret("SUPABASE_KEY")
        self.backend = "sqlite"
        self.status_message = (
            "Running on Local SQLite database (configure SUPABASE_URL & SUPABASE_KEY "
            "in Streamlit Secrets for persistent cloud PostgreSQL)."
        )

        if self.supabase_url and self.supabase_key:
            ok, msg = self._probe_supabase()
            if ok:
                self.backend = "supabase"
                self.status_message = "Connected to Supabase PostgreSQL (Cloud REST API)."
            else:
                self.backend = "sqlite"
                self.status_message = f"Supabase unavailable ({msg}); automatically fell back to Local SQLite."

        if self.backend == "sqlite":
            self._init_sqlite()

        self._seed_default_accounts()

    # ------------------------------------------------------------------
    # Connection & Initialization
    # ------------------------------------------------------------------
    def _sb_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {
            "apikey": self.supabase_key,
            "Authorization": f"Bearer {self.supabase_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if extra:
            headers.update(extra)
        return headers

    def _sb_endpoint(self, table: str) -> str:
        return f"{self.supabase_url}/rest/v1/{table}"

    def _probe_supabase(self) -> Tuple[bool, str]:
        try:
            resp = requests.get(
                self._sb_endpoint(USERS_TABLE),
                headers=self._sb_headers(),
                params={"select": "username", "limit": "1"},
                timeout=6,
            )
            if resp.status_code == 200:
                return True, "OK"
            if resp.status_code == 404 or "42P01" in resp.text:
                return False, "Tables missing (run supabase_schema.sql in Supabase SQL Editor)"
            return False, f"HTTP {resp.status_code}: {resp.text[:140]}"
        except Exception as exc:
            return False, str(exc)[:140]

    def _sqlite_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        conn = self._sqlite_conn()
        try:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS {USERS_TABLE} (
                    username TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT DEFAULT '',
                    role TEXT NOT NULL CHECK (role IN ('admin', 'faculty', 'student')),
                    password_hash TEXT NOT NULL,
                    batch TEXT DEFAULT 'PGCP-AI Aug 2026',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS {PROGRESS_TABLE} (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    module_id INTEGER NOT NULL,
                    learning_takeaway TEXT DEFAULT '',
                    quiz_score INTEGER DEFAULT 0,
                    quiz_total INTEGER DEFAULT 5,
                    quiz_attempts INTEGER DEFAULT 0,
                    quiz_passed INTEGER DEFAULT 0,
                    last_answers_json TEXT DEFAULT '{{}}',
                    updated_at TEXT NOT NULL,
                    UNIQUE(username, module_id),
                    FOREIGN KEY(username) REFERENCES {USERS_TABLE}(username) ON DELETE CASCADE
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _seed_default_accounts(self) -> None:
        defaults = [
            ("admin", "Dr. Rohan Borgalli (Admin)", "admin@pgcp-ai.edu", "admin", "admin@123", "Administration"),
            ("faculty", "PGCP-AI Faculty Trainer", "faculty@pgcp-ai.edu", "faculty", "faculty@123", "Faculty"),
            ("student1", "Demo PGCP-AI Student", "student1@pgcp-ai.edu", "student", "student@123", "PGCP-AI Aug 2026"),
        ]
        for uname, fname, email, role, pwd, batch in defaults:
            if not self.get_user(uname):
                self.create_user(uname, fname, email, role, pwd, batch)

    def get_health(self) -> Dict[str, Any]:
        users = self.list_users()
        progress = self.list_all_progress()
        return {
            "backend": self.backend,
            "status_message": self.status_message,
            "users_count": len(users),
            "progress_records": len(progress),
            "supabase_configured": bool(self.supabase_url and self.supabase_key),
        }

    # ------------------------------------------------------------------
    # User Management & Authentication
    # ------------------------------------------------------------------
    def get_user(self, username: str) -> Optional[Dict[str, Any]]:
        uname = username.strip().lower()
        if not uname:
            return None
        if self.backend == "supabase":
            try:
                r = requests.get(
                    self._sb_endpoint(USERS_TABLE),
                    headers=self._sb_headers(),
                    params={"username": f"eq.{uname}", "select": "*"},
                    timeout=8,
                )
                if r.status_code == 200 and r.json():
                    return r.json()[0]
                return None
            except Exception:
                return None
        conn = self._sqlite_conn()
        try:
            row = conn.execute(f"SELECT * FROM {USERS_TABLE} WHERE username = ?", (uname,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def authenticate(self, username: str, password: str, expected_role: Optional[str] = None) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        user = self.get_user(username)
        if not user:
            return False, "Account not found. Check your username or register as a student.", None
        if not verify_password(password, user["password_hash"]):
            return False, "Incorrect password. Please try again.", None
        if expected_role and user["role"] != expected_role:
            return False, f"This account is registered under role '{user['role'].title()}', not '{expected_role.title()}'.", None
        return True, "Login successful.", user

    def create_user(
        self,
        username: str,
        full_name: str,
        email: str,
        role: str,
        password: str,
        batch: str = "PGCP-AI Aug 2026",
    ) -> Tuple[bool, str]:
        uname = username.strip().lower()
        role = role.strip().lower()
        if not uname or len(uname) < 3:
            return False, "Username must be at least 3 characters."
        if role not in ("admin", "faculty", "student"):
            return False, "Invalid role. Must be admin, faculty, or student."
        if not password or len(password) < 4:
            return False, "Password must be at least 4 characters."
        if self.get_user(uname):
            return False, f"Username '{uname}' already exists."

        payload = {
            "username": uname,
            "full_name": full_name.strip() or uname,
            "email": email.strip(),
            "role": role,
            "password_hash": hash_password(password),
            "batch": batch.strip() or "PGCP-AI Aug 2026",
            "created_at": _utc_now_iso(),
        }

        if self.backend == "supabase":
            try:
                r = requests.post(
                    self._sb_endpoint(USERS_TABLE),
                    headers=self._sb_headers({"Prefer": "return=representation"}),
                    json=payload,
                    timeout=8,
                )
                if r.status_code in (200, 201):
                    return True, f"User '{uname}' created in Supabase."
                return False, f"Supabase error ({r.status_code}): {r.text[:160]}"
            except Exception as exc:
                return False, f"Supabase connection error: {exc}"

        conn = self._sqlite_conn()
        try:
            conn.execute(
                f"""INSERT INTO {USERS_TABLE}
                (username, full_name, email, role, password_hash, batch, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    payload["username"],
                    payload["full_name"],
                    payload["email"],
                    payload["role"],
                    payload["password_hash"],
                    payload["batch"],
                    payload["created_at"],
                ),
            )
            conn.commit()
            return True, f"User '{uname}' created successfully."
        except Exception as exc:
            return False, str(exc)
        finally:
            conn.close()

    def bulk_import_users_csv(self, csv_text: str) -> Tuple[int, int, List[str]]:
        """Bulk-create users from CSV columns: username,full_name,email,role,password,batch.
        If password is blank, defaults to '<firstname>@123'.
        """
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        created, skipped = 0, 0
        messages: List[str] = []
        for idx, row in enumerate(reader, start=2):
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            uname = norm.get("username", "")
            fname = norm.get("full_name") or norm.get("name") or uname
            email = norm.get("email", "")
            role = (norm.get("role") or "student").lower()
            batch = norm.get("batch") or "PGCP-AI Aug 2026"
            first_token = fname.split()[0].lower() if fname else uname
            pwd = norm.get("password") or f"{first_token}@123"
            ok, msg = self.create_user(uname, fname, email, role, pwd, batch)
            if ok:
                created += 1
            else:
                skipped += 1
                messages.append(f"Row {idx} ({uname}): {msg}")
        return created, skipped, messages

    def list_users(self, role: Optional[str] = None) -> List[Dict[str, Any]]:
        if self.backend == "supabase":
            params = {"select": "username,full_name,email,role,batch,created_at", "order": "created_at.asc"}
            if role:
                params["role"] = f"eq.{role}"
            try:
                r = requests.get(self._sb_endpoint(USERS_TABLE), headers=self._sb_headers(), params=params, timeout=8)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                return []
            return []

        conn = self._sqlite_conn()
        try:
            if role:
                rows = conn.execute(
                    f"SELECT username, full_name, email, role, batch, created_at FROM {USERS_TABLE} WHERE role = ? ORDER BY created_at ASC",
                    (role,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT username, full_name, email, role, batch, created_at FROM {USERS_TABLE} ORDER BY created_at ASC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_user(self, username: str) -> Tuple[bool, str]:
        uname = username.strip().lower()
        if uname == "admin":
            return False, "Primary admin account cannot be deleted."
        if self.backend == "supabase":
            try:
                r = requests.delete(
                    self._sb_endpoint(USERS_TABLE),
                    headers=self._sb_headers(),
                    params={"username": f"eq.{uname}"},
                    timeout=8,
                )
                if r.status_code in (200, 204):
                    return True, f"Deleted '{uname}'."
                return False, f"Supabase error ({r.status_code}): {r.text[:140]}"
            except Exception as exc:
                return False, str(exc)

        conn = self._sqlite_conn()
        try:
            conn.execute(f"DELETE FROM {PROGRESS_TABLE} WHERE username = ?", (uname,))
            conn.execute(f"DELETE FROM {USERS_TABLE} WHERE username = ?", (uname,))
            conn.commit()
            return True, f"Deleted '{uname}'."
        finally:
            conn.close()

    def reset_password(self, username: str, new_password: str) -> Tuple[bool, str]:
        uname = username.strip().lower()
        if len(new_password) < 4:
            return False, "Password must be at least 4 characters."
        new_hash = hash_password(new_password)
        if self.backend == "supabase":
            try:
                r = requests.patch(
                    self._sb_endpoint(USERS_TABLE),
                    headers=self._sb_headers(),
                    params={"username": f"eq.{uname}"},
                    json={"password_hash": new_hash},
                    timeout=8,
                )
                if r.status_code in (200, 204):
                    return True, f"Password updated for '{uname}'."
                return False, f"Supabase error: {r.text[:140]}"
            except Exception as exc:
                return False, str(exc)

        conn = self._sqlite_conn()
        try:
            conn.execute(f"UPDATE {USERS_TABLE} SET password_hash = ? WHERE username = ?", (new_hash, uname))
            conn.commit()
            return True, f"Password updated for '{uname}'."
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Learning Takeaway & MCQ Progress Persistence
    # ------------------------------------------------------------------
    def get_module_progress(self, username: str, module_id: int) -> Optional[Dict[str, Any]]:
        uname = username.strip().lower()
        if self.backend == "supabase":
            try:
                r = requests.get(
                    self._sb_endpoint(PROGRESS_TABLE),
                    headers=self._sb_headers(),
                    params={"username": f"eq.{uname}", "module_id": f"eq.{int(module_id)}", "select": "*"},
                    timeout=8,
                )
                if r.status_code == 200 and r.json():
                    return r.json()[0]
                return None
            except Exception:
                return None

        conn = self._sqlite_conn()
        try:
            row = conn.execute(
                f"SELECT * FROM {PROGRESS_TABLE} WHERE username = ? AND module_id = ?",
                (uname, int(module_id)),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["quiz_passed"] = bool(d.get("quiz_passed", 0))
            return d
        finally:
            conn.close()

    def _upsert_progress(self, record: Dict[str, Any]) -> Tuple[bool, str]:
        if self.backend == "supabase":
            try:
                r = requests.post(
                    self._sb_endpoint(PROGRESS_TABLE),
                    headers=self._sb_headers({"Prefer": "resolution=merge-duplicates,return=representation"}),
                    json=record,
                    timeout=8,
                )
                if r.status_code in (200, 201):
                    return True, "Saved to Supabase PostgreSQL."
                return False, f"Supabase error ({r.status_code}): {r.text[:160]}"
            except Exception as exc:
                return False, f"Supabase error: {exc}"

        conn = self._sqlite_conn()
        try:
            conn.execute(
                f"""INSERT INTO {PROGRESS_TABLE}
                (id, username, module_id, learning_takeaway, quiz_score, quiz_total, quiz_attempts, quiz_passed, last_answers_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username, module_id) DO UPDATE SET
                    learning_takeaway = excluded.learning_takeaway,
                    quiz_score = excluded.quiz_score,
                    quiz_total = excluded.quiz_total,
                    quiz_attempts = excluded.quiz_attempts,
                    quiz_passed = excluded.quiz_passed,
                    last_answers_json = excluded.last_answers_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record["id"],
                    record["username"],
                    int(record["module_id"]),
                    record["learning_takeaway"],
                    int(record["quiz_score"]),
                    int(record["quiz_total"]),
                    int(record["quiz_attempts"]),
                    1 if record["quiz_passed"] else 0,
                    record["last_answers_json"],
                    record["updated_at"],
                ),
            )
            conn.commit()
            return True, "Saved to local SQLite database."
        except Exception as exc:
            return False, str(exc)
        finally:
            conn.close()

    def save_learning_takeaway(self, username: str, module_id: int, takeaway: str) -> Tuple[bool, str]:
        uname = username.strip().lower()
        existing = self.get_module_progress(uname, module_id) or {}
        rec = {
            "id": f"{uname}__m{int(module_id)}",
            "username": uname,
            "module_id": int(module_id),
            "learning_takeaway": takeaway.strip(),
            "quiz_score": int(existing.get("quiz_score", 0)),
            "quiz_total": int(existing.get("quiz_total", 5)),
            "quiz_attempts": int(existing.get("quiz_attempts", 0)),
            "quiz_passed": bool(existing.get("quiz_passed", False)),
            "last_answers_json": existing.get("last_answers_json", "{}"),
            "updated_at": _utc_now_iso(),
        }
        return self._upsert_progress(rec)

    def save_quiz_result(
        self,
        username: str,
        module_id: int,
        score: int,
        total: int,
        answers: Dict[str, Any],
    ) -> Tuple[bool, str]:
        uname = username.strip().lower()
        existing = self.get_module_progress(uname, module_id) or {}
        best_score = max(int(existing.get("quiz_score", 0)), int(score))
        attempts = int(existing.get("quiz_attempts", 0)) + 1
        passed = bool(existing.get("quiz_passed", False)) or (int(score) >= PASS_SCORE_THRESHOLD)
        rec = {
            "id": f"{uname}__m{int(module_id)}",
            "username": uname,
            "module_id": int(module_id),
            "learning_takeaway": existing.get("learning_takeaway", ""),
            "quiz_score": best_score,
            "quiz_total": int(total),
            "quiz_attempts": attempts,
            "quiz_passed": passed,
            "last_answers_json": json.dumps(answers),
            "updated_at": _utc_now_iso(),
        }
        return self._upsert_progress(rec)

    def get_user_progress(self, username: str) -> List[Dict[str, Any]]:
        uname = username.strip().lower()
        if self.backend == "supabase":
            try:
                r = requests.get(
                    self._sb_endpoint(PROGRESS_TABLE),
                    headers=self._sb_headers(),
                    params={"username": f"eq.{uname}", "order": "module_id.asc"},
                    timeout=8,
                )
                if r.status_code == 200:
                    return r.json()
            except Exception:
                return []
            return []

        conn = self._sqlite_conn()
        try:
            rows = conn.execute(
                f"SELECT * FROM {PROGRESS_TABLE} WHERE username = ? ORDER BY module_id ASC",
                (uname,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["quiz_passed"] = bool(d.get("quiz_passed", 0))
                out.append(d)
            return out
        finally:
            conn.close()

    def list_all_progress(self) -> List[Dict[str, Any]]:
        if self.backend == "supabase":
            try:
                r = requests.get(
                    self._sb_endpoint(PROGRESS_TABLE),
                    headers=self._sb_headers(),
                    params={"order": "updated_at.desc"},
                    timeout=8,
                )
                if r.status_code == 200:
                    return r.json()
            except Exception:
                return []
            return []

        conn = self._sqlite_conn()
        try:
            rows = conn.execute(f"SELECT * FROM {PROGRESS_TABLE} ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["quiz_passed"] = bool(d.get("quiz_passed", 0))
                out.append(d)
            return out
        finally:
            conn.close()
