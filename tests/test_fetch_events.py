import json
from datetime import datetime, timedelta, timezone

import pytest
import requests

from scripts import fetch_events as fetch_module


def make_event(uid, department="Indre-et-Loire", date=None):
    if date is None:
        date = (
            datetime.now(timezone.utc) + timedelta(days=10)
        ).isoformat()

    return {
        "uid": uid,
        "location_department": department,
        "firstdate_begin": date,
        "title": f"Événement {uid}"
    }


class FakeResponse:
    def __init__(self, results, total_count):
        self.results = results
        self.total_count = total_count

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "results": self.results,
            "total_count": self.total_count
        }


def test_fetch_events_filters_department_and_dates(monkeypatch, tmp_path):
    future_date = (
        datetime.now(timezone.utc) + timedelta(days=10)
    ).isoformat()

    past_date = (
        datetime.now(timezone.utc) - timedelta(days=10)
    ).isoformat()

    events = [
        make_event("1", date=future_date),
        make_event("2", department="Loiret", date=future_date),
        make_event("3", date=past_date),
        {
            "uid": "4",
            "location_department": "Indre-et-Loire",
            "title": "Sans date"
        }
    ]

    monkeypatch.setattr(
        fetch_module.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(events, len(events))
    )

    output_file = tmp_path / "data" / "events_raw.json"
    monkeypatch.setattr(fetch_module, "OUTPUT_FILE", output_file)

    fetch_module.fetch_events()

    saved_events = json.loads(output_file.read_text(encoding="utf-8"))

    assert len(saved_events) == 1
    assert saved_events[0]["uid"] == "1"


def test_fetch_events_pagination(monkeypatch, tmp_path):
    events_page_1 = [
        make_event("1"),
        make_event("2")
    ]
    events_page_2 = [
        make_event("3")
    ]

    responses = [
        FakeResponse(events_page_1, 3),
        FakeResponse(events_page_2, 3)
    ]

    calls = []

    def fake_get(*args, **kwargs):
        calls.append(kwargs["params"]["offset"])
        return responses[len(calls) - 1]

    monkeypatch.setattr(fetch_module.requests, "get", fake_get)
    monkeypatch.setattr(fetch_module, "PAGE_SIZE", 2)
    monkeypatch.setattr(fetch_module, "MAX_EVENTS", 10)

    output_file = tmp_path / "events_raw.json"
    monkeypatch.setattr(fetch_module, "OUTPUT_FILE", output_file)

    fetch_module.fetch_events()

    saved_events = json.loads(output_file.read_text(encoding="utf-8"))

    assert calls == [0, 2]
    assert len(saved_events) == 3


def test_fetch_events_network_error(monkeypatch, tmp_path):
    def fake_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Erreur réseau simulée")

    monkeypatch.setattr(fetch_module.requests, "get", fake_get)

    output_file = tmp_path / "events_raw.json"
    monkeypatch.setattr(fetch_module, "OUTPUT_FILE", output_file)

    fetch_module.fetch_events()

    saved_events = json.loads(output_file.read_text(encoding="utf-8"))

    assert saved_events == []
