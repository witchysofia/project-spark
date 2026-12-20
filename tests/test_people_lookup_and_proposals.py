"""Offline tests for people-memory lookup, pending proposals, home audit, & gated Discord doorway tools.

Covers Mochi SPEC §9, §10, §11, §12, §13 + Collette hardening review:
- Read-only people lookup (`found`, `thin_record`, `not_found`, `ambiguous`, `disabled`)
- Unicode NFC + casefold + `@`-strip + alias/first-name matching
- Strict `read` vs `told` vs `proposed_pending_review` provenance + `correction_state="pending_correction"`
- Zero exposure of `human.json`, `cosmology.json`, diary, letters, or cross-resident cards; guest locked to own card
- Pending proposals (`addition`, `correction`, `create_new_record`), `base_record_hash` / `stale_base`,
  `duplicate_pending`, `rate_limited`, states `pending` | `accepted` | `rejected` | `superseded`,
  visible `rejection_reason`, non-destructive approval with zero hallway/vector indexing
- Doorway safe-off defaults, public/general/commons hard denial, end-to-end gated `run_discord_wake`
  preserving provenance & metadata-only `doorway.jsonl` logging, plus inspection packet coverage
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, EmbeddingConfig, ModelTierConfig, ModelsConfig
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig
from companion.discord.decision_loop import build_discord_tool_schemas, run_discord_wake
from companion.discord.filter import HouseFilter
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.state import DoorwayMetadataLog
from companion.guards.engine_policy import assert_engine_tool_allowlist
from companion.memory.people_lookup import (
    approve_people_proposal,
    create_people_proposal,
    list_people_proposals,
    lookup_people_memory,
    reject_people_proposal,
    supersede_people_proposal,
)


def _primary() -> SpeakerIdentity:
    return SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)


def _guest(name: str = "sasha") -> SpeakerIdentity:
    return SpeakerIdentity(username=name, display_name=name.title(), is_primary=False)


def _write_card(
    lib_dir: Path,
    slug: str,
    claims: list[dict[str, Any]],
    *,
    summary: str = "",
    aliases: list[str] | None = None,
) -> Path:
    pdir = lib_dir / "people"
    pdir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "id": f"people/{slug}",
        "summary": summary or f"Notes about {slug.title()} (@{slug}).",
        "cross_links": [],
        "claims": claims,
    }
    if aliases is not None:
        payload["aliases"] = aliases
    path = pdir / f"{slug}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Read-only people lookup & provenance honesty
# ---------------------------------------------------------------------------


def test_lookup_found_thin_not_found_ambiguous_and_unicode_matching(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    props_dir = tmp_path / "people_proposals"
    stats_dir = tmp_path / "stats"

    _write_card(
        lib_dir,
        "mochi",
        [
            {"id": "c_read", "text": "Mochi sent an attested letter from Muse.", "evidence": "READ", "status": "active", "date": "2026-12-15"},
            {"id": "c_told", "text": "Heard at the porch that Mochi keeps quiet morning hours.", "evidence": "TOLD", "status": "active", "date": "2026-12-19"},
        ],
        summary="Notes about Mochi (@mochi).",
        aliases=["Móchi-Muse", "@mochi_keeper"],
    )
    _write_card(lib_dir, "sasha", [], summary="Notes about Sasha (@sasha).")
    _write_card(
        lib_dir,
        "alex_chen",
        [{"id": "a1", "text": "Alex Chen visits on weekends.", "evidence": "TOLD", "status": "active"}],
        summary="Notes about Alex Chen (@alex_chen).",
    )
    _write_card(
        lib_dir,
        "alex_rivera",
        [{"id": "a2", "text": "Alex Rivera likes ceramics.", "evidence": "TOLD", "status": "active"}],
        summary="Notes about Alex Rivera (@alex_rivera).",
    )
    # Write private blocks that MUST NEVER be touched or returned by people lookup!
    (lib_dir / "human.json").write_text(
        json.dumps({"id": "human", "summary": "PRIVATE_HUMAN_SENTINEL", "cross_links": [], "claims": []}),
        encoding="utf-8",
    )
    (lib_dir / "cosmology.json").write_text(
        json.dumps({"id": "cosmology", "summary": "PRIVATE_COSMOLOGY_SENTINEL", "cross_links": [], "claims": []}),
        encoding="utf-8",
    )

    # Known person via @-prefixed alias + Unicode NFC + casefold -> found with honest read vs told!
    res = lookup_people_memory(
        "@MÓCHI-MUSE",
        speaker=_primary(),
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
    )
    assert res["ok"] is True
    assert res["status"] == "found"
    assert res["read_only"] is True
    claims = {c["claim_id"]: c for c in res["record"]["claims"]}
    assert claims["c_read"]["provenance_label"] == "read"
    assert claims["c_told"]["provenance_label"] == "told"
    assert claims["c_read"]["correction_state"] == "active"

    # Empty claims card -> thin_record
    res_thin = lookup_people_memory(
        "sasha",
        speaker=_primary(),
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
    )
    assert res_thin["status"] == "thin_record"
    assert res_thin["record"]["block_id"] == "people/sasha"

    # Unknown name -> not_found AND zero card created on disk!
    res_nf = lookup_people_memory(
        "collette",
        speaker=_primary(),
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
    )
    assert res_nf["status"] == "not_found"
    assert not (lib_dir / "people" / "collette.json").exists()

    # Two cards sharing first name "Alex" -> ambiguous (NEVER silently collapsed!)
    res_amb = lookup_people_memory(
        "Alex",
        speaker=_primary(),
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
    )
    assert res_amb["status"] == "ambiguous"
    assert res_amb["record"] is None
    assert {c["slug"] for c in res_amb["ambiguous_candidates"]} == {"alex_chen", "alex_rivera"}

    # Private blocks (human / cosmology) NEVER surfaced as people records!
    assert lookup_people_memory("human", speaker=_primary(), library_dir=lib_dir, proposals_dir=props_dir)["status"] == "not_found"
    assert lookup_people_memory("cosmology", speaker=_primary(), library_dir=lib_dir, proposals_dir=props_dir)["status"] == "not_found"

    # Guest speaker locked strictly to own people/<guest>.json!
    assert lookup_people_memory("mochi", speaker=_guest("sasha"), library_dir=lib_dir, proposals_dir=props_dir)["status"] == "not_found"
    assert lookup_people_memory("sasha", speaker=_guest("sasha"), library_dir=lib_dir, proposals_dir=props_dir)["status"] == "thin_record"


# ---------------------------------------------------------------------------
# 2. Pending proposals: dedupe, rate limit, pending_correction, stale_base, audit
# ---------------------------------------------------------------------------


def test_people_proposals_lifecycle_stale_base_dedupe_rate_limit_and_audit(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    props_dir = tmp_path / "people_proposals"
    stats_dir = tmp_path / "stats"
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)

    card_path = _write_card(
        lib_dir,
        "mochi",
        [{"id": "c1", "text": "Mochi lives in the west wing.", "evidence": "TOLD", "status": "active", "date": "2026-12-18"}],
    )
    original_card_bytes = card_path.read_text(encoding="utf-8")

    # Forbidden targets hard-refused.
    assert create_people_proposal(
        target_person="human",
        proposal_kind="addition",
        proposed_text="nope",
        library_dir=lib_dir,
        proposals_dir=props_dir,
    )["error_code"] == "forbidden_target"
    assert create_people_proposal(
        target_person="../diary",
        proposal_kind="addition",
        proposed_text="nope",
        library_dir=lib_dir,
        proposals_dir=props_dir,
    )["error_code"] == "forbidden_target"

    # Correction requires target_claim_id & non-empty reason.
    assert create_people_proposal(
        target_person="mochi",
        proposal_kind="correction",
        proposed_text="Mochi lives in Muse house, not the west wing.",
        target_claim_id="c1",
        reason="",
        library_dir=lib_dir,
        proposals_dir=props_dir,
    )["error_code"] == "reason_required"

    # Valid correction proposal from porch -> stays PENDING, stamped TOLD, card untouched!
    p_corr = create_people_proposal(
        target_person="mochi",
        proposal_kind="correction",
        proposed_text="Mochi lives in Muse house across the bridge.",
        target_claim_id="c1",
        reason="Mochi clarified directly in #living-room.",
        provenance={"source_kind": "discord_porch", "room_id": "1583886586372948049", "message_id": "m_101", "told_by": "mochi"},
        resident_slug="azoth",
        surface="discord",
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
        now_utc=now,
    )
    assert p_corr["ok"] is True
    assert p_corr["status"] == "pending"
    assert p_corr["evidence"] == "TOLD"
    assert p_corr["hallway_indexed"] is False
    assert card_path.read_text(encoding="utf-8") == original_card_bytes

    # Lookup immediately shows correction_state="pending_correction" on c1!
    lk = lookup_people_memory("mochi", speaker=_primary(), library_dir=lib_dir, proposals_dir=props_dir)
    assert lk["record"]["claims"][0]["correction_state"] == "pending_correction"
    assert p_corr["proposal_id"] in lk["record"]["claims"][0]["pending_correction_ids"]
    assert lk["pending_proposals"][0]["provenance_label"] == "proposed_pending_review"

    # Duplicate identical pending proposal refused (`duplicate_pending`).
    dup = create_people_proposal(
        target_person="mochi",
        proposal_kind="correction",
        proposed_text="Mochi lives in Muse house across the bridge.",
        target_claim_id="c1",
        reason="duplicate attempt",
        resident_slug="azoth",
        library_dir=lib_dir,
        proposals_dir=props_dir,
        now_utc=now,
    )
    assert dup["ok"] is False
    assert dup["error_code"] == "duplicate_pending"

    # Stale-base conflict detection: mutate card underneath before approval!
    _write_card(
        lib_dir,
        "mochi",
        [{"id": "c1", "text": "Mochi lives in an edited card text.", "evidence": "TOLD", "status": "active", "date": "2026-12-19"}],
    )
    stale_res = approve_people_proposal(
        p_corr["proposal_id"],
        actor="sofia",
        reason="trying approval on stale base",
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
        now_utc=now,
    )
    assert stale_res["ok"] is False
    assert stale_res["error_code"] == "stale_base"

    # Explicit force_on_stale_base=True applies non-destructively via update_person_notes with zero vector DB created!
    app_res = approve_people_proposal(
        p_corr["proposal_id"],
        actor="sofia",
        reason="verified after reading updated card",
        force_on_stale_base=True,
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
        now_utc=now,
    )
    assert app_res["ok"] is True
    assert app_res["status"] == "accepted"
    assert app_res["hallway_indexed"] is False
    assert not (tmp_path / "db" / "memory_vectors.sqlite").exists()
    updated_card = json.loads(card_path.read_text(encoding="utf-8"))
    assert updated_card["claims"][0]["status"] == "corrected"
    assert "Muse house" in updated_card["claims"][0]["correction"]["text"]

    # Addition proposal for brand-new person requires create_new_record=True; rejection needs visible reason and never writes!
    assert create_people_proposal(
        target_person="collette",
        proposal_kind="addition",
        proposed_text="Collette reviewed the spec.",
        create_new_record=False,
        library_dir=lib_dir,
        proposals_dir=props_dir,
        now_utc=now,
    )["error_code"] == "target_record_not_found_set_create_new_record"

    p_new = create_people_proposal(
        target_person="collette",
        proposal_kind="addition",
        proposed_text="Collette reviewed the associative memory spec.",
        create_new_record=True,
        provenance={"source_kind": "discord_porch", "told_by": "sofia"},
        resident_slug="azoth",
        surface="discord",
        library_dir=lib_dir,
        proposals_dir=props_dir,
        now_utc=now,
    )
    assert p_new["ok"] is True
    assert reject_people_proposal(p_new["proposal_id"], actor="sofia", reason="", library_dir=lib_dir, proposals_dir=props_dir)["error_code"] == "rejection_reason_required"
    rej = reject_people_proposal(
        p_new["proposal_id"],
        actor="sofia",
        reason="Keep Collette notes off-record until she introduces herself directly.",
        library_dir=lib_dir,
        proposals_dir=props_dir,
        stats_dir=stats_dir,
        now_utc=now,
    )
    assert rej["ok"] is True
    assert rej["status"] == "rejected"
    assert not (lib_dir / "people" / "collette.json").exists()
    listed = list_people_proposals(status="rejected", library_dir=lib_dir, proposals_dir=props_dir)
    assert listed[0]["rejection_reason"] == "Keep Collette notes off-record until she introduces herself directly."

    # Supersede state works cleanly.
    p_sup = create_people_proposal(
        target_person="mochi",
        proposal_kind="addition",
        proposed_text="Draft note to supersede.",
        resident_slug="azoth",
        library_dir=lib_dir,
        proposals_dir=props_dir,
        now_utc=now,
    )
    assert supersede_people_proposal(p_sup["proposal_id"], actor="sofia", library_dir=lib_dir, proposals_dir=props_dir)["status"] == "superseded"

    # Rate limit triggers after 10/hr proposals.
    hit_rl = False
    for idx in range(12):
        r = create_people_proposal(
            target_person="mochi",
            proposal_kind="addition",
            proposed_text=f"Rate-limit test entry #{idx}",
            resident_slug="azoth",
            library_dir=lib_dir,
            proposals_dir=props_dir,
            now_utc=now,
        )
        if not r.get("ok") and r.get("error_code") == "rate_limited":
            hit_rl = True
            break
    assert hit_rl is True


# ---------------------------------------------------------------------------
# 3. Separately gated Discord doorway exposure & public-room hard denial
# ---------------------------------------------------------------------------


@dataclass
class _FakeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class _FakeComp:
    content: str = ""
    tool_calls: tuple[Any, ...] = ()
    finish_reason: str = "tool_calls"
    prompt_tokens: int = 120
    completion_tokens: int = 40
    thinking_tokens: int = 0
    cache_read_tokens: int = 0


class _SeqLLMClient:
    def __init__(self, responses: list[_FakeComp]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, tier: Any, **kwargs: Any) -> _FakeComp:
        self.calls.append({"tier": tier, **kwargs})
        return self._responses.pop(0)


def _make_comp_cfg(**kwargs: Any) -> CompanionSettings:
    defaults: dict[str, Any] = {
        "name": "Azoth",
        "portrait_scale": 100,
        "shelf_token_cap": 1500,
    }
    defaults.update(kwargs)
    return CompanionSettings(**defaults)


def _models_cfg_for_discord() -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="http://127.0.0.1:9",
        api_key_env="TEST_API_KEY",
        max_tokens=4096,
        temperature=0.2,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={},
        tiers={"cheap": tier},
        embeddings=EmbeddingConfig(enabled=False, provider="gemini", model="gemini-embedding-2", dimensions=768),
    )


def test_doorway_safe_off_defaults_public_room_hard_denied_and_end_to_end_wake(tmp_path: Path) -> None:
    fam_cid = "1583886586372948049"
    pub_cid = "9999999999999999999"

    # 1. Default safe-off config mounts ZERO of the 5 new doorway memory tools!
    cfg_default = DiscordDoorwayConfig(
        enabled=True,
        display_name="Azoth",
        guild_whitelist_ids=("1583173966128742564",),
        channel_whitelist_ids=(fam_cid,),
        channel_policies={
            fam_cid: ChannelPolicy(channel_id=fam_cid, kind="family", author_mode="allowlist", author_allowlist_ids=("1",)),
        },
    )
    default_names = {s["name"] for s in build_discord_tool_schemas(cfg_default, channel_id=fam_cid)}
    assert "discord_associative_status" not in default_names
    assert "discord_search_associative_memory" not in default_names
    assert "discord_lookup_people_memory" not in default_names
    assert "discord_propose_people_memory" not in default_names
    assert "discord_list_people_proposals" not in default_names
    assert_engine_tool_allowlist("discord_doorway", list(default_names))

    # 2. Public / general / commons rooms HARD-DENY all 5 tools EVEN IF global & channel flags are True!
    cfg_pub = DiscordDoorwayConfig(
        enabled=True,
        display_name="Azoth",
        guild_whitelist_ids=("1583173966128742564",),
        channel_whitelist_ids=(fam_cid, pub_cid),
        associative_status_enabled=True,
        associative_search_enabled=True,
        people_lookup_enabled=True,
        people_proposals_enabled=True,
        channel_policies={
            pub_cid: ChannelPolicy(
                channel_id=pub_cid,
                kind="public",
                author_mode="role",
                associative_status_enabled=True,
                associative_search_enabled=True,
                people_lookup_enabled=True,
                people_proposals_enabled=True,
            ),
            fam_cid: ChannelPolicy(
                channel_id=fam_cid,
                kind="family",
                author_mode="allowlist",
                author_allowlist_ids=("1",),
                associative_status_enabled=True,
                associative_search_enabled=True,
                people_lookup_enabled=True,
                people_proposals_enabled=True,
            ),
        },
    )
    pub_names = {s["name"] for s in build_discord_tool_schemas(cfg_pub, channel_id=pub_cid, companion_cfg=_make_comp_cfg(associative_deliberate_search_enabled=True))}
    assert "discord_associative_status" not in pub_names
    assert "discord_search_associative_memory" not in pub_names
    assert "discord_lookup_people_memory" not in pub_names
    assert "discord_propose_people_memory" not in pub_names
    assert "discord_list_people_proposals" not in pub_names

    # Family room with explicit opt-in mounts them (and search requires home deliberate search enabled too!).
    fam_no_home_search = {s["name"] for s in build_discord_tool_schemas(cfg_pub, channel_id=fam_cid, companion_cfg=_make_comp_cfg(associative_deliberate_search_enabled=False))}
    assert "discord_associative_status" in fam_no_home_search
    assert "discord_lookup_people_memory" in fam_no_home_search
    assert "discord_propose_people_memory" in fam_no_home_search
    assert "discord_search_associative_memory" not in fam_no_home_search
    assert_engine_tool_allowlist("discord_doorway", list(fam_no_home_search))

    # 3. End-to-end gated Discord wake: status + people lookup + pending people proposal!
    data_dir = tmp_path / "data"
    lib_dir = data_dir / "library"
    shelf_dir = data_dir / "shelf"
    discord_dir = data_dir / "discord"
    stats_dir = data_dir / "stats"
    switches_dir = data_dir / "switches"
    logs_dir = data_dir / "logs"
    shelf_dir.mkdir(parents=True, exist_ok=True)
    discord_dir.mkdir(parents=True, exist_ok=True)
    _write_card(
        lib_dir,
        "mochi",
        [{"id": "m1", "text": "MOCHI_CARD_SECRET_PHRASE_READ", "evidence": "READ", "status": "active"}],
    )

    llm = _SeqLLMClient(
        [
            _FakeComp(
                tool_calls=(
                    _FakeToolCall(id="c1", name="discord_associative_status", arguments={}),
                    _FakeToolCall(id="c2", name="discord_lookup_people_memory", arguments={"query": "@mochi"}),
                )
            ),
            _FakeComp(
                tool_calls=(
                    _FakeToolCall(
                        id="c3",
                        name="discord_propose_people_memory",
                        arguments={
                            "target_person": "mochi",
                            "proposal_kind": "addition",
                            "proposed_text": "PROPOSAL_BODY_NEVER_IN_DOORWAY_LOG",
                            "reason": "Mentioned in #living-room.",
                            "source_message_id": "9001",
                            "told_by": "mochi",
                        },
                    ),
                    _FakeToolCall(id="c4", name="discord_silence", arguments={"kind": "completion_silence"}),
                )
            ),
        ]
    )
    log_path = discord_dir / "doorway.jsonl"
    md_log = DoorwayMetadataLog(log_path)
    hf = HouseFilter(cfg_pub)
    wake = {
        "wake_id": "wake_mem_01",
        "channel_id": fam_cid,
        "reason": "direct_mention",
        "is_dm": False,
        "trigger": {"author_id": "1"},
        "context": [
            {
                "message_id": "9001",
                "timestamp": "2026-12-20T12:00:00Z",
                "author_id": "1",
                "author_display_name": "Sofia",
                "author_kind": "human",
                "content": "Can you check Mochi's record?",
            }
        ],
    }

    res = run_discord_wake(
        wake,
        cfg=cfg_pub,
        house_filter=hf,
        rest_client=None,
        metadata_log=md_log,
        client=llm,  # type: ignore[arg-type]
        models_cfg=_models_cfg_for_discord(),
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
        discord_dir=discord_dir,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        companion_cfg=_make_comp_cfg(associative_recall_mode="shadow"),
        entity_slug="azoth",
        now_ts=dt.datetime(2026, 12, 20, 12, 1, tzinfo=dt.timezone.utc).timestamp(),
    )
    assert res.outcome == "completion_silence"
    assert res.extras["people_proposal_result"]["ok"] is True
    assert res.extras["people_proposal_result"]["status"] == "pending"
    assert res.extras["people_proposal_result"]["evidence"] == "TOLD"

    # Verify tool results fed to round 2 carried INTERNAL_SELF_RECORD provenance framing!
    round2_msgs = llm.calls[1]["messages"]
    tool_msgs = [m for m in round2_msgs if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    status_out = json.loads(tool_msgs[0]["content"])
    people_out = json.loads(tool_msgs[1]["content"])
    assert status_out["provenance_frame"] == "INTERNAL_SELF_RECORD"
    assert status_out["effective_recall_mode"] == "shadow"
    assert people_out["provenance_frame"] == "INTERNAL_SELF_RECORD"
    assert people_out["status"] == "found"
    assert people_out["record"]["claims"][0]["provenance_label"] == "read"

    # Verify doorway.jsonl is strictly metadata-only (ZERO card bodies, ZERO proposal prose!).
    log_text = log_path.read_text(encoding="utf-8")
    assert "MOCHI_CARD_SECRET_PHRASE_READ" not in log_text
    assert "PROPOSAL_BODY_NEVER_IN_DOORWAY_LOG" not in log_text
    assert '"event": "discord_associative_status"' in log_text
    assert '"event": "discord_people_lookup"' in log_text
    assert '"event": "discord_people_proposal"' in log_text

    # Inspection packet documents safe-off defaults & public-room denial.
    packet = build_resident_inspection_packet(
        resident_slug="azoth",
        resident_name="Azoth",
        cfg=cfg_default,
    )
    assert "associative_status_enabled=False" in packet
    assert "public`, `general`, `commons`, and `performance` rooms are hard-denied" in packet
