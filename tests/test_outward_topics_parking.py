"""Tests for Permanence P3: Outward Topic Parking (`data/outward_topics.json`) & seed rotation."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from companion.memory.library import materialize_starter_library
from companion.tools.outward_activities import (
    MAX_OUTWARD_TOPICS,
    add_outward_topic,
    collect_outward_safe_seeds,
    list_outward_topics,
    make_manage_outward_topics_tool_handler,
    mark_outward_topic_explored,
    retire_outward_topic,
)


def test_outward_topics_crud_cap_and_string_list_compat(tmp_path: Path) -> None:
    tpath = tmp_path / "outward_topics.json"
    # Legacy plain string list backward compatibility
    tpath.write_text(json.dumps(["Byzantine notation", "Early astrolabes"]), encoding="utf-8")

    initial = list_outward_topics(outward_topics_path=tpath)
    assert [i["text"] for i in initial] == ["Byzantine notation", "Early astrolabes"]

    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)
    # Dedupe case-insensitively
    dup = add_outward_topic(text="  byzantine   NOTATION ", outward_topics_path=tpath, now_utc=now)
    assert dup["ok"] is True and dup["status"] == "already_exists"

    # Add new topic
    added = add_outward_topic(
        text="Mechanistic interpretability of induction heads",
        topic="ai",
        rationale="Sparked during arXiv reading",
        outward_topics_path=tpath,
        now_utc=now,
    )
    assert added["ok"] is True and added["status"] == "added"
    tid = added["item"]["id"]

    # Retire topic removes it from active list and seeds
    ret = retire_outward_topic(topic_id=tid, reason="Promoted to interests", outward_topics_path=tpath, now_utc=now)
    assert ret["ok"] is True and ret["item"]["status"] == "retired"
    assert all(i["id"] != tid for i in list_outward_topics(outward_topics_path=tpath))

    # Cap enforcement (30 active items)
    for idx in range(MAX_OUTWARD_TOPICS - 2):
        r = add_outward_topic(text=f"Topic {idx}", outward_topics_path=tpath, now_utc=now)
        assert r["ok"] is True
    overflow = add_outward_topic(text="Topic 999 overflow", outward_topics_path=tpath, now_utc=now)
    assert overflow["ok"] is False and overflow["status"] == "refused"


def test_outward_seed_rotation_least_recently_explored_and_zero_library_mutation(tmp_path: Path) -> None:
    lib = materialize_starter_library(tmp_path / "library")
    interests_file = lib / "interests.json"
    interests_file.write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "cross_links": [],
                "claims": [
                    {"id": "int_a", "text": "Interest Alpha", "evidence": "READ", "status": "active", "outward_safe": True},
                    {"id": "int_b", "text": "Interest Beta", "evidence": "READ", "status": "active", "outward_safe": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    before_interests = interests_file.read_text(encoding="utf-8")
    tpath = tmp_path / "outward_topics.json"
    t0 = dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc)

    handler = make_manage_outward_topics_tool_handler(outward_topics_path=tpath, now_fn=lambda: t0)
    t_res = handler({"action": "add", "text": "Parked Gamma", "topic": "math"})
    assert t_res["ok"] is True
    gamma_id = t_res["item"]["id"]

    # Mark int_a explored at t0, gamma explored at t0+1h -> int_b (unexplored) must sort first, then int_a, then gamma!
    mark_outward_topic_explored(topic_id="int_a", outward_topics_path=tpath, now_utc=t0)
    mark_outward_topic_explored(
        topic_id=gamma_id,
        outward_topics_path=tpath,
        now_utc=t0 + dt.timedelta(hours=1),
    )

    seeds = collect_outward_safe_seeds(library_dir=lib, outward_topics_path=tpath)
    ordered_ids = [s["seed_id"] for s in seeds]
    assert ordered_ids == ["int_b", "int_a", gamma_id]
    # Zero mutation of interests.json!
    assert interests_file.read_text(encoding="utf-8") == before_interests
