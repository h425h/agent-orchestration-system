import os

import pytest

import runtime.doctor as doctor
from runtime import settings


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_IGNORE_ENV_FILE")
    monkeypatch.setattr(settings, "_from_file", set())
    for name in settings._CREDENTIALS:
        monkeypatch.setenv(name, f"exported-{name}")  # restored afterwards, whatever load() does

    def write(text):
        path = tmp_path / ".env"
        path.write_text(text)
        settings.load(path)
    return write


def test_the_file_wins_and_credentials_are_never_mixed(env_file):
    env_file("AWS_ACCESS_KEY_ID=AKIAFILE\nAWS_SECRET_ACCESS_KEY=filesecret\n")
    assert os.environ["AWS_ACCESS_KEY_ID"] == "AKIAFILE"
    assert "AWS_SESSION_TOKEN" not in os.environ and "AWS_BEARER_TOKEN_BEDROCK" not in os.environ
    assert doctor.credential_status() == "access key pair, from .env"


def test_a_blank_file_changes_nothing_and_the_check_says_so(env_file):
    env_file("AWS_ACCESS_KEY_ID=\nAWS_SECRET_ACCESS_KEY=\n")
    assert os.environ["AWS_ACCESS_KEY_ID"] == "exported-AWS_ACCESS_KEY_ID"
    assert "not .env" in doctor.credential_status()


def test_the_test_suite_ignores_the_real_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text("AWS_ACCESS_KEY_ID=AKIAREAL\n")
    settings.load(path)
    assert os.environ["AWS_ACCESS_KEY_ID"] == "test"
