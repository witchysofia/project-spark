"""Shared pytest configuration for project-v.

Isolates Django's `django.sqlite` into a temporary `<tmp>/db/django.sqlite`
before `django.setup()` so automated tests never touch live `data/db/django.sqlite`.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from pathlib import Path

import django

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TEST_TMP_ROOT = Path(tempfile.mkdtemp(prefix="project_v_pytest_"))
_TEST_DJANGO_DB = _TEST_TMP_ROOT / "db" / "django.sqlite"
_TEST_DJANGO_DB.parent.mkdir(parents=True, exist_ok=True)
_TEST_CONFIG_DIR = _TEST_TMP_ROOT / "config"
shutil.copytree(_REPO_ROOT / "config", _TEST_CONFIG_DIR)
for _live_house_cfg in ("shelf_policy.json", "shared_store.json"):
    _copied_cfg = _TEST_CONFIG_DIR / _live_house_cfg
    if _copied_cfg.is_file():
        _copied_cfg.unlink()
_TEST_DATA_DIR = _TEST_TMP_ROOT / "data"
shutil.copytree(_REPO_ROOT / "data" / "shelf", _TEST_DATA_DIR / "shelf")
shutil.copytree(_REPO_ROOT / "data" / "library", _TEST_DATA_DIR / "library")
(_TEST_CONFIG_DIR / "companion.json").write_text(
    json.dumps(
        {
            "name": "Companion",
            "last_name": "",
            "primary_username": "sofia",
            "primary_display_name": "Sofia",
            "timezone": "America/Sao_Paulo",
            "portrait_scale": 1,
            "shelf_token_cap": 5000,
            "max_cue_autoload": 2,
        },
        indent=2,
    ),
    encoding="utf-8",
)
(_TEST_CONFIG_DIR / "web_search.json").write_text(
    json.dumps(
        {
            "enabled": True,
            "provider": "duckduckgo_html",
            "max_results": 5,
            "timeout_seconds": 10,
            "max_calls_per_turn": 2,
            "fetch_enabled": True,
            "max_fetch_calls_per_turn": 2,
            "max_fetch_chars": 6000,
            "allow_guests": False,
        },
        indent=2,
    ),
    encoding="utf-8",
)

os.environ["DJANGO_DB_PATH"] = str(_TEST_DJANGO_DB)
os.environ["COMPANION_PUBLIC_KNOCK_KEY"] = ""
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "project_v.settings")
django.setup()

from django.conf import settings  # noqa: E402
from django.core.management import call_command  # noqa: E402
from django.db import connections  # noqa: E402
from django.test.utils import setup_test_environment  # noqa: E402

settings.COMPANION_CONFIG_DIR = _TEST_CONFIG_DIR
settings.COMPANION_DATA_DIR = _TEST_DATA_DIR
from companion.memory.shelf import materialize_starter_shelf  # noqa: E402

materialize_starter_shelf(_TEST_DATA_DIR / "shelf", src_dir=_REPO_ROOT / "data" / "shelf")
setup_test_environment()
call_command("migrate", verbosity=0)


def _cleanup_test_db() -> None:
    connections.close_all()
    shutil.rmtree(_TEST_TMP_ROOT, ignore_errors=True)


atexit.register(_cleanup_test_db)
