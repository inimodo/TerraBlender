"""Tests never download AI models: every feature has to work, and say so, without them."""

import pytest

from terrablender import models


@pytest.fixture(autouse=True)
def no_model_downloads(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("TERRABLENDER_MODELS", str(tmp_path_factory.getbasetemp() / "models"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def fetch(model_id, progress=None):
        raise models.Unavailable(f"{models.MODELS[model_id].name} could not be downloaded: tests are offline")
    monkeypatch.setattr(models, "fetch", fetch)
