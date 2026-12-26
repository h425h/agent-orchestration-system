"""The dashboard answers a real ticket and the run carries on."""
import os
from pathlib import Path

from fakes import FakeLLM, install, plan, step
from streamlit.testing.v1 import AppTest

import main

APP = str(Path(__file__).parents[1] / "ui" / "app.py")


def test_approving_in_the_dashboard_finishes_the_run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    install(monkeypatch, FakeLLM([plan(step("t1"), confidence=0.3)]))
    monkeypatch.setattr(main.semantic_memory, "distill_and_store", lambda *a, **k: {})
    main.run_orchestration_pipeline("Summarise X", thread_id="ui-1")
    assert os.path.exists("orchestrator_state.db")

    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and "confidence" in app.warning[0].value
    app.button[0].click().run()
    assert not app.exception
    assert "Run ui-1: completed" in app.success[0].value


def test_a_broken_edit_shows_an_error_and_keeps_the_ticket(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    install(monkeypatch, FakeLLM([plan(step("t1"), confidence=0.3)]))
    main.run_orchestration_pipeline("Summarise X", thread_id="ui-2")
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_area[0].set_value("{not json").run()
    app.button[1].click().run()
    assert "not valid JSON" in app.error[0].value and len(app.selectbox[0].options) == 1


def test_the_trace_page_renders(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.sidebar.radio[0].set_value("Traces, cost and replay").run()
    assert not app.exception
