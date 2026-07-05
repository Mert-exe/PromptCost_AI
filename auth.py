from typing import Dict, List
import sqlite3
from werkzeug.security import check_password_hash, generate_password_hash
from pathlib import Path

from app import init_db, create_user as _create_user, authenticate_user as _authenticate_user, add_analysis_record as _add_analysis_record, get_user_records as _get_user_records

# Wrapper functions to provide module-level API without changing app.py behavior

def create_user(username: str, password: str, role: str = "user", db_path: str | None = None) -> Dict | None:
    return _create_user(username, password, role=role, db_path=db_path)


def authenticate_user(username: str, password: str, db_path: str | None = None) -> Dict | None:
    return _authenticate_user(username, password, db_path=db_path)


def add_analysis_record(user_id: int, analysis_type: str, model: str, tokens: int, cost: float, prompt: str, db_path: str | None = None) -> None:
    return _add_analysis_record(user_id, analysis_type, model, tokens, cost, prompt, db_path=db_path)


def get_user_records(user_id: int, db_path: str | None = None) -> List[Dict]:
    return _get_user_records(user_id, db_path=db_path)
