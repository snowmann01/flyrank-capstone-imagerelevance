from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient

# Force deterministic offline provider during unit/integration tests
os.environ.setdefault("AI_PROVIDER", "deterministic")

from app.config import Settings, get_settings
from app.db.models import Base
from app.db.session import configure_database, get_engine
from app.main import create_app


@pytest.fixture()
def test_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_imagerelevance.db"


@pytest.fixture()
def client(test_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    db_url = f"sqlite:///{test_db_path}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("AI_PROVIDER", "deterministic")
    get_settings.cache_clear()

    configure_database(db_url)
    Base.metadata.create_all(bind=get_engine())

    app = create_app()
    with TestClient(app) as tc:
        yield tc

    get_settings.cache_clear()


@pytest.fixture()
def sample_images(tmp_path: Path) -> dict[str, Path]:
    """Create minimal valid image files with distinct content for ingestion and batch tests."""
    from PIL import Image as PILImage

    colors = {
        "red_fox_autumn.jpg": (210, 90, 35),
        "gray_wolf_forest.jpg": (120, 125, 132),
        "domestic_dog_grass.jpg": (200, 165, 105),
        "blurry_low_confidence.jpg": (35, 35, 40),
    }
    files = {}
    for name, color in colors.items():
        p = tmp_path / name
        PILImage.new("RGB", (64, 64), color).save(p, format="JPEG")
        files[name] = p
    return files
