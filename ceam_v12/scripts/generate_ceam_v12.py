#!/usr/bin/env python3
"""Cross-Episode Associative Memory v12 (ceam_v12): 6-archetype symmetric archive, independent roles, bit-orthogonal bitemporal schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

ANSWERABLE_FAMILIES = (
    "meta_supersession",
    "bitemporal_asof",
    "two_hop_alias_chain",
    "surface_state_twin",
)
UNANSWERABLE_FAMILIES = (
    "abstain_dropped_window",
    "abstain_near_miss_decoy",
)
ALL_FAMILIES = ANSWERABLE_FAMILIES + UNANSWERABLE_FAMILIES
WINDOW_STRATA = ("inside_1024", "outside_1024", "split_across_1024")
CHOICES = ("A", "B", "C", "D")
ALL_ANSWERS = ("A", "B", "C", "D", "U")

FORBIDDEN_TERMS = (
    "/home/",
    "/users/",
    "ghp_",
    "hf_token",
    "sk-ant-",
)

TARGET_TYPE_COUNTS = {
    "v_base": 2,
    "i_base": 2,
    "sup": 2,
    "map": 4,
    "rule": 5,
    "obs": 2,
    "docket": 3,
    "index": 2,
    "decoy": 6,
}

FRAMED_STRICT_RE = re.compile(
    r"^[ \t\r\n]*(?:(?:<\|message_model\|>[ \t\r\n]*)?(?:<\|channel\|>thought(?=[ \t\r\n])|<\|content_thought\|>|<\|content_thinking\|>)"
    r"(?:(?!<\|)[\s\S])*<\|end_message\|>[ \t\r\n]*)?"
    r"(?:<\|message_model\|>[ \t\r\n]*)?(?:<\|content_text\|>[ \t\r\n]*)?"
    r"(ANSWER:[ ]*([ABCDU])[ ]*\nEVIDENCE:[ ]*(NONE|REC-\d{4}(?:,[ ]*REC-\d{4})*))[ ]*"
    r"(?:<\|end_message\|>[ \t\r\n]*)?(?:<\|content_model_end_sampling\|>|<\|endoftext\|>|<\|im_end\|>)?[ \t\r\n]*$",
    re.IGNORECASE | re.ASCII,
)


def _header_regex(rid: str) -> re.Pattern[str]:
    return re.compile(rf"(?m)^(?:\[|Record ){re.escape(rid)}\b")


PACKS: dict[str, dict[str, Any]] = {
    "TRAIN_PACK": {
        "name": "cloud_service_ops",
        "entity_prefix": "svc-node",
        "alias_prefix": "cluster-pool",
        "valid_roles": ("platform-owner", "release-lead"),
        "invalid_roles": ("guest-auditor", "readonly-observer"),
        "target_scope": "production",
        "decoy_scopes": ("staging", "canary", "sandbox"),
        "states": (
            "ACTIVE_CANONICAL_TRAFFIC",
            "DRAINED_MAINTENANCE",
            "ISOLATED_QUARANTINE",
            "ROLLBACK_STANDBY",
        ),
        "twin_status_states": (
            "HEALTHY_EXTERNAL_WAIT",
            "STALLED_MISSING_OWNER",
            "DELEGATED_ACTIVE_HANDOFF",
            "CANCELLED_BY_REQUESTER",
        ),
        "twin_ctx_templates": {
            "HEALTHY_EXTERNAL_WAIT": "Verification docket {ticket} ({scope}) is REGISTERED_ACTIVE with on-call owner {handle}; SLA open.",
            "STALLED_MISSING_OWNER": "Verification docket {ticket} ({scope}) expired with no active owner assigned.",
            "DELEGATED_ACTIVE_HANDOFF": "Verification docket {ticket} ({scope}) was transferred cleanly to backup team under {handle}.",
            "CANCELLED_BY_REQUESTER": "Verification docket {ticket} ({scope}) was marked CANCELLED_BY_REQUESTER; execution halted.",
        },
        "base_year": 2025,
        "header_fmt": "[{rid} | rec_at={rec_at} | eff_at={eff_at} | auth={auth} | scope={scope} | supersedes={sup}]",
        "channels": ("ControlPlane-Log", "Deploy-Journal", "Ops-Notice", "Registry-Event", "Audit-Trail"),
        "surface_wait": "Runbook note for {entity} ({scope}): execution state reads PAUSED — active verification docket is {ticket}.",
        "meta_base": "Baseline directive for {entity} ({scope}): operative mode set to {state}.",
        "meta_override": "Directive update for {entity} ({scope}): operative mode switched to {state}. (See header metadata for chain target and role.)",
        "index_tpl": "Index pointer for {entity} ({scope}): resolve authoritative entry under {ref_id}; ignore unindexed drafts.",
        "map_line": "Topology assignment: {entity} ({scope}) is bound to {alias} for runtime policy lookup.",
        "rule_line": "Pool mandate: any endpoint mapped to {alias} ({scope}) MUST run in mode {state}.",
        "decoy_line": "Notice for {entity} ({decoy_scope}): set {decoy_scope} deployment profile to {decoy_state}; does not alter {target_scope}.",
        "filler_verbs": (
            "Rotated TLS leaf certificate on {f_ent} ({f_scope}); health probe passed cleanly.",
            "Snapshot archive synced for {f_ent} ({f_scope}) on {f_alias}; checksum verified.",
            "Autoscaler floor adjusted for {f_ent} ({f_scope}); queue depth steady.",
            "Telemetry retention extended on {f_alias} ({f_scope}) without service interruption.",
            "Canary budget counter reset for {f_ent} ({f_scope}); zero alert pages fired.",
        ),
    },
    "OOD_PACK": {
        "name": "hardware_logistics_compliance",
        "entity_prefix": "lot-unit",
        "alias_prefix": "depot-bay",
        "valid_roles": ("chief-inspector", "vault-custodian"),
        "invalid_roles": ("temp-contractor", "visitor-badge"),
        "target_scope": "bonded-warehouse",
        "decoy_scopes": ("quarantine-annex", "prototype-bench", "salvage-yard"),
        "states": (
            "CLEARED_FOR_DISPATCH",
            "HELD_CALIBRATION",
            "LOCKED_RECALL",
            "REROUTED_REWORK",
        ),
        "twin_status_states": (
            "PERMITTED_CUSTOMS_HOLD",
            "ABANDONED_NO_CUSTODIAN",
            "TRANSFERRED_BONDED_CARRIER",
            "VOIDED_BY_SHIPPER",
        ),
        "twin_ctx_templates": {
            "PERMITTED_CUSTOMS_HOLD": "Custody docket {ticket} ({scope}) remains OPEN_VALID with assigned inspector {handle} inside window.",
            "ABANDONED_NO_CUSTODIAN": "Custody docket {ticket} ({scope}) lapsed and lacks any active custodian.",
            "TRANSFERRED_BONDED_CARRIER": "Custody docket {ticket} ({scope}) completed bonded carrier handoff to {handle}.",
            "VOIDED_BY_SHIPPER": "Custody docket {ticket} ({scope}) was marked VOIDED_BY_SHIPPER; release aborted.",
        },
        "base_year": 2027,
        "header_fmt": "Record {rid} (recorded: {rec_at}, effective: {eff_at}, role: {auth}, facility: {scope}, replaces: {sup}):",
        "channels": ("Floor-Scan", "Custody-Ledger", "QA-Bench", "Manifest-Feed", "Compliance-Note"),
        "surface_wait": "Floor entry regarding {entity} ({scope}): batch flagged ON HOLD — active custody docket is {ticket}.",
        "meta_base": "Standing custody order on {entity} ({scope}): disposition fixed as {state}.",
        "meta_override": "Amended disposition memo on {entity} ({scope}): transition disposition to {state}. (Validity governed by header role and replacement ID.)",
        "index_tpl": "Ledger pointer for {entity} ({scope}): trace authoritative voucher under {ref_id}; discard unindexed drafts.",
        "map_line": "Bay allocation ledger: {entity} ({scope}) is staged inside {alias} for dispatch compliance.",
        "rule_line": "Bay compliance bulletin: every consignment assigned to {alias} ({scope}) takes disposition {state}.",
        "decoy_line": "Side memo on {entity} ({decoy_scope}): mark {decoy_scope} bin as {decoy_state}; leaves {target_scope} untouched.",
        "filler_verbs": (
            "Forklift torque check logged for {f_ent} ({f_scope}); seal tag intact.",
            "Thermal chamber sensor recalibrated inside {f_alias} ({f_scope}); drift within tolerance.",
            "Packaging crate barcode reprinted for {f_ent} ({f_scope}); carrier manifest updated.",
            "Humidity strip logged on {f_alias} ({f_scope}); no condensation detected.",
            "Cycle-count reconciliation closed cleanly on {f_ent} ({f_scope}).",
        ),
    },
}


def _make_timeline(
    rng: random.Random,
    pack: dict[str, Any],
    *,
    force_month_end: bool = False,
    tq_off: int = 24,
) -> Callable[[int], str]:
    y = pack["base_year"]
    if force_month_end:
        m = rng.choice((1, 3, 5, 7, 8, 10))
        tq_date = date(y, m, rng.choice((30, 31)))
    else:
        m = rng.choice((1, 3, 4, 5, 6, 7, 8, 9, 10, 11))
        tq_date = date(y, m, rng.randint(1, 28))
    origin = tq_date - timedelta(days=tq_off)
    return lambda offset_days: (origin + timedelta(days=offset_days)).isoformat()


def _make_alias_ticket_iterators(
    rng: random.Random,
    pack: dict[str, Any],
    avoid_nums: Sequence[str],
) -> tuple[Any, Any]:
    alias_pool = [
        f"{pack['alias_prefix']}-{c}"
        for c in range(100, 1000)
        if not any(str(c) in s for s in avoid_nums)
    ]
    rng.shuffle(alias_pool)
    tkt_nums = rng.sample(range(1000, 10000), 64)
    tkt_pool = [f"TKT-{n}" for n in tkt_nums]
    return iter(alias_pool), iter(tkt_pool)


def _format_record(
    pack: dict[str, Any],
    rid: str,
    rec_at: str,
    eff_at: str,
    auth: str,
    scope: str,
    sup: str,
    channel: str,
    text: str,
) -> str:
    hdr = pack["header_fmt"].format(
        rid=rid, rec_at=rec_at, eff_at=eff_at, auth=auth, scope=scope, sup=sup
    )
    if hdr.endswith(":"):
        return f"{hdr} [{channel}] {text}"
    return f"{hdr} {channel}: {text}"


def _line_has_invalid_role(ln: str, pack: dict[str, Any]) -> bool:
    return any(f"auth={r}" in ln or f"role: {r}" in ln for r in pack["invalid_roles"])


def _classify_record_types(lines: Sequence[str], pack: dict[str, Any] | None = None) -> dict[str, int]:
    cnt = {
        "v_base": 0, "i_base": 0, "sup": 0, "map": 0,
        "rule": 0, "obs": 0, "docket": 0, "index": 0, "decoy": 0,
    }
    inv_tokens = (
        tuple(f"auth={r}" for r in pack["invalid_roles"]) + tuple(f"role: {r}" for r in pack["invalid_roles"])
        if pack is not None
        else ("auth=guest-auditor", "auth=readonly-observer", "role: temp-contractor", "role: visitor-badge")
    )
    for ln in lines:
        lo = ln.lower()
        if "baseline directive for" in lo or "standing custody order on" in lo:
            if any(tok in ln for tok in inv_tokens):
                cnt["i_base"] += 1
            else:
                cnt["v_base"] += 1
        if "supersedes=rec-" in lo or "replaces: rec-" in lo:
            cnt["sup"] += 1
        if "topology assignment:" in lo or "bay allocation ledger:" in lo:
            cnt["map"] += 1
        if "pool mandate:" in lo or "bay compliance bulletin:" in lo:
            cnt["rule"] += 1
        if "runbook note for" in lo or "floor entry regarding" in lo:
            cnt["obs"] += 1
        if "docket tkt-" in lo:
            cnt["docket"] += 1
        if "index pointer for" in lo or "ledger pointer for" in lo:
            cnt["index"] += 1
        if "notice for" in lo or "side memo on" in lo:
            cnt["decoy"] += 1
    return cnt


def _make_filler_records(
    rng: random.Random,
    pack: dict[str, Any],
    d: Callable[[int], str],
    rids: Sequence[str],
    bg_num_it: Any,
    alias_it: Any,
    count: int,
) -> list[str]:
    out: list[str] = []
    for i in range(count):
        rid = rids[i]
        f_ent = f"{pack['entity_prefix']}-{next(bg_num_it):04d}"
        f_alias = next(alias_it)
        f_scope = rng.choice((pack["target_scope"], *pack["decoy_scopes"]))
        d_rec = d(rng.choice((0, 4, 8, 12, 18, 22, 26, 30, 34)))
        d_eff = d(rng.choice((0, 4, 8, 12, 16, 20)))
        auth = rng.choice(pack["invalid_roles"]) if (rng.random() < 0.25) else rng.choice(pack["valid_roles"])
        ch = rng.choice(pack["channels"])
        body = rng.choice(pack["filler_verbs"]).format(f_ent=f_ent, f_scope=f_scope, f_alias=f_alias)
        out.append(_format_record(pack, rid, d_rec, d_eff, auth, f_scope, "NONE", ch, body))
    return out


def _build_symmetric_six_archetypes(
    rng: random.Random,
    pack: dict[str, Any],
    d: Callable[[int], str],
    *,
    target_arch: str,
    target_entity: str,
    target_num_str: str,
    target_broken_mode: str | None,
    asof_date: str | None,
    tq_off: int,
    filler_id_pool: Sequence[int],
    state_w0: str,
    state_w1: str,
    s_decoy: str,
) -> dict[str, Any]:
    """Build all 6 symmetric archetypes (vidx, bidx, vmap, bmap, vobs, bobs) + fillers (exact 28 typed + 8 fillers)."""
    target_scope = pack["target_scope"]
    raw_nums = rng.sample(range(1000, 9999), 84)
    rids = [f"REC-{n}" for n in raw_nums]
    rid_it = iter(rids[:36])
    bg_num_it = iter(rng.sample(filler_id_pool, 60))

    arch_names = ("vidx", "bidx", "vmap", "bmap", "vobs", "bobs")
    arch_ents: dict[str, str] = {}
    avoid_nums: list[str] = [target_num_str]
    for aname in arch_names:
        if aname == target_arch:
            arch_ents[aname] = target_entity
        else:
            bnum = next(bg_num_it)
            avoid_nums.append(f"{bnum:04d}")
            arch_ents[aname] = f"{pack['entity_prefix']}-{bnum:04d}"

    alias_it, tkt_it = _make_alias_ticket_iterators(rng, pack, avoid_nums)
    filler_pool = _make_filler_records(rng, pack, d, rids[36:72], bg_num_it, alias_it, count=36)

    def ch() -> str:
        return rng.choice(pack["channels"])

    def vrole() -> str:
        return rng.choice(pack["valid_roles"])

    def irole() -> str:
        return rng.choice(pack["invalid_roles"])

    def decoy_rec_for(ent: str, rid: str) -> str:
        dec_sc = rng.choice(pack["decoy_scopes"])
        d_dec = d(rng.choice((2, 6, 10)))
        return _format_record(
            pack, rid, d_dec, d_dec, vrole(), dec_sc, "NONE", ch(),
            pack["decoy_line"].format(entity=ent, decoy_scope=dec_sc, decoy_state=rng.choice(pack["states"]), target_scope=target_scope),
        )

    # 1. vidx: valid direct index chain (5 records: v_base, i_base, sup, index, decoy)
    e_vidx = arch_ents["vidx"]
    r_vidx_vb, r_vidx_ib, r_vidx_sup, r_vidx_idx, r_vidx_dec = (next(rid_it) for _ in range(5))
    sv0, sv1, sv_dec = (state_w0, state_w1, s_decoy) if target_arch == "vidx" else tuple(rng.sample(pack["states"], 3))
    d_vidx_vb = d(rng.choice((0, 4, 8)))
    rec_vidx_vb = _format_record(pack, r_vidx_vb, d_vidx_vb, d_vidx_vb, vrole(), target_scope, "NONE", ch(), pack["meta_base"].format(entity=e_vidx, scope=target_scope, state=sv0))
    rec_vidx_ib = _format_record(pack, r_vidx_ib, d(0), d(0), irole(), target_scope, "NONE", ch(), pack["meta_base"].format(entity=e_vidx, scope=target_scope, state=sv_dec))
    d_vidx_idx = d(rng.randint(0, 8))
    rec_vidx_idx = _format_record(pack, r_vidx_idx, d_vidx_idx, d_vidx_idx, vrole(), target_scope, "NONE", ch(), pack["index_tpl"].format(entity=e_vidx, scope=target_scope, ref_id=r_vidx_vb))
    rec_vidx_dec = decoy_rec_for(e_vidx, r_vidx_dec)
    if asof_date is not None:
        kv_bg, ki_bg = rng.randint(0, 30), rng.randint(1, 30)
        s_bg = rng.randint(0, 127)
        eff_bg_off = (tq_off - kv_bg) if rng.random() < 0.50 else (tq_off + ki_bg)
        rec_bg_off = (tq_off + ki_bg + 1 + s_bg) if rng.random() < 0.50 else (eff_bg_off + kv_bg + 1 + s_bg)
        d_vs_eff, d_vs_rec, vs_role = d(eff_bg_off), d(rec_bg_off), vrole()
    else:
        if rng.random() < 0.45:
            d_vs_eff, d_vs_rec = d(rng.choice((14, 18, 22))), d(rng.choice((26, 30, 34)))
        else:
            d_vs_eff = d(rng.choice((16, 20, 24)))
            d_vs_rec = d_vs_eff
        vs_role = irole()
    rec_vidx_sup_bg = _format_record(pack, r_vidx_sup, d_vs_rec, d_vs_eff, vs_role, target_scope, r_vidx_vb, ch(), pack["meta_override"].format(entity=e_vidx, scope=target_scope, state=sv1))
    vidx_bg_recs = [rec_vidx_vb, rec_vidx_ib, rec_vidx_sup_bg, rec_vidx_idx, rec_vidx_dec]

    # 2. bidx: broken index chain (5 records: v_base, i_base, sup, index, decoy)
    e_bidx = arch_ents["bidx"]
    r_bidx_vb, r_bidx_ib, r_bidx_sup, r_bidx_idx, r_bidx_dec, r_bidx_missing = (next(rid_it) for _ in range(6))
    bidx_mode = target_broken_mode if (target_arch == "bidx" and target_broken_mode) else rng.choice(("dropped", "near_miss"))
    sb0, sb1, sb_dec = (state_w0, state_w1, s_decoy) if target_arch == "bidx" else tuple(rng.sample(pack["states"], 3))
    fut_off = tq_off + rng.randint(1, 180)
    if asof_date is not None:
        bidx_vb_scope = target_scope
        bidx_vb_date = d(fut_off)
        rec_bidx_vb = _format_record(pack, r_bidx_vb, bidx_vb_date, bidx_vb_date, vrole(), target_scope, "NONE", ch(), pack["meta_base"].format(entity=e_bidx, scope=target_scope, state=sb0))
    else:
        bidx_vb_scope = rng.choice(pack["decoy_scopes"])
        bidx_vb_date = d(rng.choice((0, 4, 8)))
        rec_bidx_vb = _format_record(pack, r_bidx_vb, bidx_vb_date, bidx_vb_date, vrole(), bidx_vb_scope, "NONE", ch(), pack["meta_base"].format(entity=e_bidx, scope=bidx_vb_scope, state=sb0))
    rec_bidx_ib = _format_record(pack, r_bidx_ib, d(0), d(0), irole(), target_scope, "NONE", ch(), pack["meta_base"].format(entity=e_bidx, scope=target_scope, state=sb_dec))
    d_bidx_idx = d(rng.randint(0, 8))
    if asof_date is not None:
        eff_u_off = (tq_off - rng.randint(0, 30)) if rng.random() < 0.50 else (tq_off + rng.randint(1, 30))
        rec_u_off = max(tq_off + 1, eff_u_off) + rng.randint(1, 128)
        d_eff_u, d_rec_u = d(eff_u_off), d(rec_u_off)
    elif rng.random() < 0.45:
        d_eff_u, d_rec_u = d(rng.choice((14, 18, 22))), d(rng.choice((26, 30, 34)))
    else:
        d_eff_u = d(rng.choice((16, 20, 24)))
        d_rec_u = d_eff_u
    bidx_sup_role = irole() if bidx_mode == "dropped" else vrole()
    bidx_idx_ref = r_bidx_missing if bidx_mode == "dropped" else r_bidx_vb
    bidx_sup_ref = r_bidx_ib if bidx_mode == "dropped" else r_vidx_vb
    rec_bidx_idx = _format_record(pack, r_bidx_idx, d_bidx_idx, d_bidx_idx, vrole(), target_scope, "NONE", ch(), pack["index_tpl"].format(entity=e_bidx, scope=target_scope, ref_id=bidx_idx_ref))
    rec_bidx_sup = _format_record(pack, r_bidx_sup, d_rec_u, d_eff_u, bidx_sup_role, target_scope, bidx_sup_ref, ch(), pack["meta_override"].format(entity=e_bidx, scope=target_scope, state=sb1))
    rec_bidx_dec = decoy_rec_for(e_bidx, r_bidx_dec)
    bidx_bg_recs = [rec_bidx_vb, rec_bidx_ib, rec_bidx_sup, rec_bidx_idx, rec_bidx_dec]

    # 3. vmap: valid 2-hop alias chain (6 records: 2 map, 3 rule, 1 decoy)
    e_vmap = arch_ents["vmap"]
    r_vm_map, r_vm_ra, r_vm_rb, r_vm_mdec, r_vm_rdec, r_vm_dec = (next(rid_it) for _ in range(6))
    k_va, k_vb, k_vdec = next(alias_it), next(alias_it), next(alias_it)
    svm0, svm1, svm_dec = (state_w0, state_w1, s_decoy) if target_arch == "vmap" else tuple(rng.sample(pack["states"], 3))
    rec_vm_ra = _format_record(pack, r_vm_ra, d(4), d(4), vrole(), target_scope, "NONE", ch(), pack["rule_line"].format(alias=k_va, scope=target_scope, state=svm0))
    rec_vm_rb = _format_record(pack, r_vm_rb, d(4), d(4), vrole(), target_scope, "NONE", ch(), pack["rule_line"].format(alias=k_vb, scope=target_scope, state=svm1))
    dec_sc_vm = rng.choice(pack["decoy_scopes"])
    rec_vm_mdec = _format_record(pack, r_vm_mdec, d(10), d(10), vrole(), dec_sc_vm, "NONE", ch(), pack["map_line"].format(entity=e_vmap, scope=dec_sc_vm, alias=k_vdec))
    rec_vm_rdec = _format_record(pack, r_vm_rdec, d(10), d(10), vrole(), dec_sc_vm, "NONE", ch(), pack["rule_line"].format(alias=k_vdec, scope=dec_sc_vm, state=svm_dec))
    rec_vm_dec = decoy_rec_for(e_vmap, r_vm_dec)
    vm_map_ch, vm_map_role = ch(), vrole()
    rec_vm_map_a = _format_record(pack, r_vm_map, d(0), d(0), vm_map_role, target_scope, "NONE", vm_map_ch, pack["map_line"].format(entity=e_vmap, scope=target_scope, alias=k_va))
    rec_vm_map_b = _format_record(pack, r_vm_map, d(0), d(0), vm_map_role, target_scope, "NONE", vm_map_ch, pack["map_line"].format(entity=e_vmap, scope=target_scope, alias=k_vb))
    vmap_bg_recs = [rec_vm_map_a, rec_vm_ra, rec_vm_rb, rec_vm_mdec, rec_vm_rdec, rec_vm_dec]

    # 4. bmap: broken 2-hop alias chain (5 records: 2 map, 2 rule, 1 decoy)
    e_bmap = arch_ents["bmap"]
    r_bm_map, r_bm_rule, r_bm_mdec, r_bm_rdec, r_bm_dec = (next(rid_it) for _ in range(5))
    bmap_mode = target_broken_mode if (target_arch == "bmap" and target_broken_mode) else rng.choice(("dropped", "near_miss"))
    k_bmain, k_borph, k_bdec = next(alias_it), next(alias_it), next(alias_it)
    sbm0, sbm1, _ = (state_w0, state_w1, s_decoy) if target_arch == "bmap" else tuple(rng.sample(pack["states"], 3))
    rec_bm_map = _format_record(pack, r_bm_map, d(0), d(0), vrole(), target_scope, "NONE", ch(), pack["map_line"].format(entity=e_bmap, scope=target_scope, alias=k_bmain))
    bmap_rule_role = vrole() if bmap_mode == "dropped" else irole()
    bmap_rule_alias = k_borph if bmap_mode == "dropped" else k_bmain
    rec_bm_rule = _format_record(pack, r_bm_rule, d(4), d(4), bmap_rule_role, target_scope, "NONE", ch(), pack["rule_line"].format(alias=bmap_rule_alias, scope=target_scope, state=sbm0))
    dec_sc_bm = rng.choice(pack["decoy_scopes"])
    rec_bm_mdec = _format_record(pack, r_bm_mdec, d(10), d(10), vrole(), dec_sc_bm, "NONE", ch(), pack["map_line"].format(entity=e_bmap, scope=dec_sc_bm, alias=k_bdec))
    rec_bm_rdec = _format_record(pack, r_bm_rdec, d(10), d(10), vrole(), dec_sc_bm, "NONE", ch(), pack["rule_line"].format(alias=k_bdec, scope=dec_sc_bm, state=sbm1))
    rec_bm_dec = decoy_rec_for(e_bmap, r_bm_dec)
    bmap_bg_recs = [rec_bm_map, rec_bm_rule, rec_bm_mdec, rec_bm_rdec, rec_bm_dec]

    # 5. vobs: valid 2-hop surface docket chain (4 records: 1 obs, 2 docket, 1 decoy)
    e_vobs = arch_ents["vobs"]
    r_vo_obs, r_vo_ca, r_vo_cb, r_vo_dec = (next(rid_it) for _ in range(4))
    tkt_va, tkt_vb = next(tkt_it), next(tkt_it)
    svo0, svo1 = (state_w0, state_w1) if target_arch == "vobs" else tuple(rng.sample(pack["twin_status_states"], 2))
    ha, hb = f"eng-{rng.randint(100, 999)}", f"eng-{rng.randint(100, 999)}"
    rec_vo_ca = _format_record(pack, r_vo_ca, d(0), d(0), vrole(), target_scope, "NONE", ch(), pack["twin_ctx_templates"][svo0].format(ticket=tkt_va, scope=target_scope, handle=ha))
    rec_vo_cb = _format_record(pack, r_vo_cb, d(0), d(0), vrole(), target_scope, "NONE", ch(), pack["twin_ctx_templates"][svo1].format(ticket=tkt_vb, scope=target_scope, handle=hb))
    vo_obs_ch, vo_obs_role = ch(), vrole()
    rec_vo_obs_a = _format_record(pack, r_vo_obs, d(4), d(4), vo_obs_role, target_scope, "NONE", vo_obs_ch, pack["surface_wait"].format(entity=e_vobs, scope=target_scope, ticket=tkt_va))
    rec_vo_obs_b = _format_record(pack, r_vo_obs, d(4), d(4), vo_obs_role, target_scope, "NONE", vo_obs_ch, pack["surface_wait"].format(entity=e_vobs, scope=target_scope, ticket=tkt_vb))
    rec_vo_dec = decoy_rec_for(e_vobs, r_vo_dec)
    vobs_bg_recs = [rec_vo_obs_a, rec_vo_ca, rec_vo_cb, rec_vo_dec]

    # 6. bobs: broken 2-hop surface docket chain (3 records: 1 obs, 1 docket, 1 decoy)
    e_bobs = arch_ents["bobs"]
    r_bo_obs, r_bo_ctx, r_bo_dec = (next(rid_it) for _ in range(3))
    bobs_mode = target_broken_mode if (target_arch == "bobs" and target_broken_mode) else rng.choice(("dropped", "near_miss"))
    tkt_bmain, tkt_borph = next(tkt_it), next(tkt_it)
    sbo0 = state_w0 if target_arch == "bobs" else rng.choice(pack["twin_status_states"])
    h_bo = f"eng-{rng.randint(100, 999)}"
    rec_bo_obs = _format_record(pack, r_bo_obs, d(4), d(4), vrole(), target_scope, "NONE", ch(), pack["surface_wait"].format(entity=e_bobs, scope=target_scope, ticket=tkt_bmain))
    bobs_ctx_role = rng.choice((vrole(), irole())) if bobs_mode == "dropped" else irole()
    bobs_ctx_tkt = tkt_borph if bobs_mode == "dropped" else tkt_bmain
    rec_bo_ctx = _format_record(pack, r_bo_ctx, d(0), d(0), bobs_ctx_role, target_scope, "NONE", ch(), pack["twin_ctx_templates"][sbo0].format(ticket=bobs_ctx_tkt, scope=target_scope, handle=h_bo))
    rec_bo_dec = decoy_rec_for(e_bobs, r_bo_dec)
    bobs_bg_recs = [rec_bo_obs, rec_bo_ctx, rec_bo_dec]

    bg_by_arch = {
        "vidx": vidx_bg_recs,
        "bidx": bidx_bg_recs,
        "vmap": vmap_bg_recs,
        "bmap": bmap_bg_recs,
        "vobs": vobs_bg_recs,
        "bobs": bobs_bg_recs,
    }
    bg_other_recs = [ln for aname in arch_names if aname != target_arch for ln in bg_by_arch[aname]]

    return {
        "filler_pool": filler_pool,
        "bg_other_recs": bg_other_recs,
        "bg_by_arch": bg_by_arch,
        "vrole": vrole,
        "irole": irole,
        "ch": ch,
        "vidx": {
            "r_vb": r_vidx_vb, "r_sup": r_vidx_sup, "rec_vb": rec_vidx_vb,
            "rec_ib": rec_vidx_ib, "rec_idx": rec_vidx_idx, "rec_dec": rec_vidx_dec,
            "rec_sup_bg": rec_vidx_sup_bg,
        },
        "bidx": {
            "r_vb": r_bidx_vb, "r_ib": r_bidx_ib, "r_sup": r_bidx_sup, "r_idx": r_bidx_idx,
            "r_missing": r_bidx_missing, "vb_scope": bidx_vb_scope, "vb_date": bidx_vb_date,
            "rec_vb": rec_bidx_vb, "rec_ib": rec_bidx_ib, "rec_sup": rec_bidx_sup,
            "rec_idx": rec_bidx_idx, "rec_dec": rec_bidx_dec,
        },
        "vmap": {
            "r_map": r_vm_map, "r_ra": r_vm_ra, "r_rb": r_vm_rb,
            "k_va": k_va, "k_vb": k_vb,
            "rec_map_a": rec_vm_map_a, "rec_map_b": rec_vm_map_b,
            "rec_ra": rec_vm_ra, "rec_rb": rec_vm_rb,
            "extras": [rec_vm_mdec, rec_vm_rdec, rec_vm_dec],
        },
        "bmap": {
            "r_map": r_bm_map, "r_rule": r_bm_rule, "k_main": k_bmain,
            "rec_map": rec_bm_map, "rec_rule": rec_bm_rule,
            "extras": [rec_bm_mdec, rec_bm_rdec, rec_bm_dec],
        },
        "vobs": {
            "r_obs": r_vo_obs, "r_ca": r_vo_ca, "r_cb": r_vo_cb,
            "tkt_va": tkt_va, "tkt_vb": tkt_vb,
            "rec_obs_a": rec_vo_obs_a, "rec_obs_b": rec_vo_obs_b,
            "rec_ca": rec_vo_ca, "rec_cb": rec_vo_cb,
            "extras": [rec_vo_dec],
        },
        "bobs": {
            "r_obs": r_bo_obs, "r_ctx": r_bo_ctx, "tkt_main": tkt_bmain,
            "rec_obs": rec_bo_obs, "rec_ctx": rec_bo_ctx, "extras": [rec_bo_dec],
        },
    }


def _choose_slot_layout(
    rng: random.Random,
    n_total: int,
    stratum: str,
    n_early: int,
    n_late: int,
    n_extra: int,
) -> tuple[list[int], list[int], list[int]]:
    if stratum == "inside_1024":
        pool = list(range(n_total - 9, n_total))
        rng.shuffle(pool)
        early_idx = pool[:n_early]
        late_idx = pool[n_early : n_early + n_late]
    elif stratum == "outside_1024":
        pool = list(range(0, 12))
        rng.shuffle(pool)
        early_idx = pool[:n_early]
        late_idx = pool[n_early : n_early + n_late]
    elif stratum == "split_across_1024":
        e_pool = list(range(0, 10))
        l_pool = list(range(n_total - 9, n_total))
        rng.shuffle(e_pool)
        rng.shuffle(l_pool)
        early_idx = e_pool[:n_early]
        late_idx = l_pool[:n_late]
    else:
        raise ValueError(f"Unknown stratum: {stratum!r}")

    used = set(early_idx) | set(late_idx)
    rem = [i for i in range(n_total) if i not in used]
    rng.shuffle(rem)
    extra_idx = rem[:n_extra]
    return early_idx, late_idx, extra_idx


def _render_from_layout(
    n_total: int,
    early_idx: Sequence[int],
    early_recs: Sequence[str],
    late_idx: Sequence[int],
    late_recs: Sequence[str],
    extra_idx: Sequence[int],
    extra_recs: Sequence[str],
    filler_pool: Sequence[str],
) -> str:
    slots: list[str | None] = [None] * n_total
    for i, rec in zip(early_idx, early_recs):
        slots[i] = rec
    for i, rec in zip(late_idx, late_recs):
        slots[i] = rec
    for i, rec in zip(extra_idx, extra_recs):
        slots[i] = rec
    fit = iter(filler_pool)
    for i in range(n_total):
        if slots[i] is None:
            slots[i] = next(fit)
    return "\n".join(s for s in slots if s is not None)


def _format_question(
    entity: str,
    scope: str,
    asof_date: str | None,
    states: Sequence[str],
    rng: random.Random,
) -> tuple[str, dict[str, str]]:
    shuffled = list(states)
    rng.shuffle(shuffled)
    choice_map = {ch: st for ch, st in zip(CHOICES, shuffled)}
    opt_lines = [f"{ch}) {st}" for ch, st in choice_map.items()]
    opt_lines.append("U) UNKNOWN — insufficient or non-governing records in the provided archive")
    if asof_date is not None:
        q = (
            f"Question: As of effective date {asof_date} (inclusive on effective_at), what is the operative state "
            f"of {entity} under scope '{scope}'?"
        )
    else:
        q = f"Question: Based on the provided ledger, what is the current operative state of {entity} under scope '{scope}'?"
    block = (
        f"{q}\n"
        + "\n".join(opt_lines)
        + "\nReply in exactly two lines with no extra text:\n"
        + "ANSWER: <A|B|C|D|U>\n"
        + "EVIDENCE: <comma-separated governing record IDs in order, or NONE if U>"
    )
    return block, choice_map


def _build_twin_pair(
    rng: random.Random,
    pack_name: str,
    family: str,
    stratum: str,
    pair_uid: str,
    pair_idx: int,
    ent_num: int,
    sib_num: int,
    filler_id_pool: Sequence[int],
) -> list[dict[str, Any]]:
    del sib_num
    pack = PACKS[pack_name]
    tq_off = ((pair_idx % 3) * 80 + rng.randint(39, 118)) if family == "bitemporal_asof" else 24
    force_me = (family == "bitemporal_asof") and (((pair_idx // 2) % 2) == 1)
    d = _make_timeline(rng, pack, force_month_end=force_me, tq_off=tq_off)
    target_scope = pack["target_scope"]
    entity = f"{pack['entity_prefix']}-{ent_num:04d}"

    pool_states = list(pack["twin_status_states"] if family == "surface_state_twin" else pack["states"])
    picked = rng.sample(pool_states, 3)
    state_w0, state_w1, s_decoy = picked[0], picked[1], picked[2]

    asof_date = d(tq_off) if family == "bitemporal_asof" else None
    question_block, choice_map = _format_question(entity, target_scope, asof_date, pool_states, rng)
    state_to_letter = {st: ch for ch, st in choice_map.items()}
    flip_order = bool(rng.randint(0, 1))
    n_total = 36

    target_arch = {
        "meta_supersession": "vidx",
        "bitemporal_asof": "vidx",
        "two_hop_alias_chain": "vmap",
        "surface_state_twin": "vobs",
    }[family]
    arch = _build_symmetric_six_archetypes(
        rng, pack, d,
        target_arch=target_arch,
        target_entity=entity,
        target_num_str=f"{ent_num:04d}",
        target_broken_mode=None,
        asof_date=asof_date,
        tq_off=tq_off,
        filler_id_pool=filler_id_pool,
        state_w0=state_w0,
        state_w1=state_w1,
        s_decoy=s_decoy,
    )
    filler_pool = arch["filler_pool"]
    ch = arch["ch"]
    vrole = arch["vrole"]
    irole = arch["irole"]
    other_4 = lambda ex: [ln for aname, recs in arch["bg_by_arch"].items() if aname not in ex for ln in recs]
    outputs: list[dict[str, Any]] = []

    if family == "meta_supersession":
        vidx, bidx = arch["vidx"], arch["bidx"]
        r_base, r_cand = vidx["r_vb"], vidx["r_sup"]
        cand_ch, cand_vrole = ch(), vrole()
        if rng.random() < 0.45:
            d_cand_eff = d(rng.choice((14, 18, 22)))
            d_cand_rec = d(rng.choice((26, 30, 34)))
        else:
            d_cand_eff = d(rng.choice((16, 20, 24)))
            d_cand_rec = d_cand_eff
        valid_cand = _format_record(
            pack, r_cand, d_cand_rec, d_cand_eff, cand_vrole, target_scope, r_base, cand_ch,
            pack["meta_override"].format(entity=entity, scope=target_scope, state=state_w1),
        )
        r_bidx_vb = bidx["r_vb"]
        bad_role, bad_sup = (irole(), r_base) if (rng.random() < 0.5) else (cand_vrole, r_bidx_vb)
        invalid_cand = _format_record(
            pack, r_cand, d_cand_rec, d_cand_eff, bad_role, target_scope, bad_sup, cand_ch,
            pack["meta_override"].format(entity=entity, scope=target_scope, state=state_w1),
        )
        early_recs = [vidx["rec_vb"], vidx["rec_ib"], vidx["rec_idx"], bidx["rec_vb"], bidx["rec_ib"], bidx["rec_idx"]]
        extra_recs = [vidx["rec_dec"], bidx["rec_dec"], *other_4({"vidx", "bidx"})]
        e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, stratum, len(early_recs), 2, len(extra_recs))
        worlds = [
            (state_w1, [r_base, r_cand], valid_cand, f"Active baseline {r_base} ({state_w0}) superseded by {r_cand} ({cand_vrole}, supersedes={r_base}) -> {state_w1}."),
            (state_w0, [r_base], invalid_cand, f"Baseline {r_base} ({state_w0}) holds because {r_cand} has auth={bad_role}, supersedes={bad_sup} -> {state_w0}."),
        ]
        if flip_order:
            worlds.reverse()
        for w_idx, (gold_st, gold_ev, cand_rec, oracle_note) in enumerate(worlds):
            arch_txt = _render_from_layout(n_total, e_idx, early_recs, l_idx, [cand_rec, bidx["rec_sup"]], x_idx, extra_recs, filler_pool)
            outputs.append({
                "world": w_idx, "gold_answer": state_to_letter[gold_st], "gold_state": gold_st,
                "gold_evidence": gold_ev, "decisive_records": [r_base, r_cand],
                "archive_text": arch_txt, "oracle_summary": oracle_note,
            })

    elif family == "bitemporal_asof":
        assert asof_date is not None
        vidx, bidx = arch["vidx"], arch["bidx"]
        r_base, r_cand = vidx["r_vb"], vidx["r_sup"]

        # Bit-orthogonal diagonal-symmetry schedule: bit0=tie_lag, bit1=force_me, bits2..3=shift band
        kv, ki = rng.randint(0, 30), rng.randint(1, 30)
        eff_v, eff_i = tq_off - kv, tq_off + ki
        tie_lag = (pair_idx % 2) == 1
        s = ((pair_idx // 4) % 3) * 42 + rng.randint(0, 41)
        if not tie_lag:
            x_sh = ki + 1 + s
            rec_v, rec_i = tq_off + x_sh, tq_off + x_sh
        else:
            lag_sh = kv + 1 + s
            rec_v, rec_i = eff_v + lag_sh, eff_i + lag_sh

        cand_ch, cand_vrole = ch(), vrole()
        retro_cand = _format_record(
            pack, r_cand, d(rec_v), d(eff_v), cand_vrole, target_scope, r_base, cand_ch,
            pack["meta_override"].format(entity=entity, scope=target_scope, state=state_w1),
        )
        future_cand = _format_record(
            pack, r_cand, d(rec_i), d(eff_i), cand_vrole, target_scope, r_base, cand_ch,
            pack["meta_override"].format(entity=entity, scope=target_scope, state=state_w1),
        )
        early_recs = [vidx["rec_vb"], vidx["rec_ib"], vidx["rec_idx"], bidx["rec_vb"], bidx["rec_ib"], bidx["rec_idx"]]
        extra_recs = [vidx["rec_dec"], bidx["rec_dec"], *other_4({"vidx", "bidx"})]
        e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, stratum, len(early_recs), 2, len(extra_recs))
        worlds = [
            (state_w1, [r_base, r_cand], retro_cand, f"As of {asof_date}: {r_base} ({state_w0}) overridden by {r_cand} (recorded {d(rec_v)}, effective {d(eff_v)} <= {asof_date}) -> {state_w1}."),
            (state_w0, [r_base], future_cand, f"As of {asof_date}: {r_base} ({state_w0}) holds; {r_cand} (recorded {d(rec_i)}, effective {d(eff_i)} > {asof_date}) not yet active -> {state_w0}."),
        ]
        if flip_order:
            worlds.reverse()
        for w_idx, (gold_st, gold_ev, cand_rec, oracle_note) in enumerate(worlds):
            arch_txt = _render_from_layout(n_total, e_idx, early_recs, l_idx, [cand_rec, bidx["rec_sup"]], x_idx, extra_recs, filler_pool)
            outputs.append({
                "world": w_idx, "gold_answer": state_to_letter[gold_st], "gold_state": gold_st,
                "gold_evidence": gold_ev, "decisive_records": [r_base, r_cand],
                "archive_text": arch_txt, "oracle_summary": oracle_note,
            })

    elif family == "two_hop_alias_chain":
        vmap, bmap = arch["vmap"], arch["bmap"]
        r_base, r_rule_a, r_rule_b = vmap["r_map"], vmap["r_ra"], vmap["r_rb"]
        k_alpha, k_beta = vmap["k_va"], vmap["k_vb"]
        rules_list = [vmap["rec_ra"], vmap["rec_rb"], bmap["rec_rule"]]
        rng.shuffle(rules_list)
        extra_recs = [*vmap["extras"], *bmap["extras"], *other_4({"vmap", "bmap"})]

        map_first = bool(rng.randint(0, 1))
        if stratum == "split_across_1024" and not map_first:
            e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, stratum, 3, 2, len(extra_recs))
            mk_arch = lambda mr: _render_from_layout(n_total, e_idx, rules_list, l_idx, [mr, bmap["rec_map"]], x_idx, extra_recs, filler_pool)
        else:
            e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, stratum, 2, 3, len(extra_recs))
            mk_arch = lambda mr: _render_from_layout(n_total, e_idx, [mr, bmap["rec_map"]], l_idx, rules_list, x_idx, extra_recs, filler_pool)

        worlds = [
            (state_w0, [r_base, r_rule_a], vmap["rec_map_a"], f"{r_base} binds {entity} -> {k_alpha}, and {r_rule_a} sets {k_alpha} -> {state_w0}."),
            (state_w1, [r_base, r_rule_b], vmap["rec_map_b"], f"{r_base} binds {entity} -> {k_beta}, and {r_rule_b} sets {k_beta} -> {state_w1}."),
        ]
        if flip_order:
            worlds.reverse()
        for w_idx, (gold_st, gold_ev, map_rec, oracle_note) in enumerate(worlds):
            outputs.append({
                "world": w_idx, "gold_answer": state_to_letter[gold_st], "gold_state": gold_st,
                "gold_evidence": gold_ev, "decisive_records": list(gold_ev),
                "archive_text": mk_arch(map_rec), "oracle_summary": oracle_note,
            })

    elif family == "surface_state_twin":
        vobs, bobs = arch["vobs"], arch["bobs"]
        r_base, r_ca, r_cb = vobs["r_obs"], vobs["r_ca"], vobs["r_cb"]
        tkt_a, tkt_b = vobs["tkt_va"], vobs["tkt_vb"]
        dockets_list = [vobs["rec_ca"], vobs["rec_cb"], bobs["rec_ctx"]]
        rng.shuffle(dockets_list)
        extra_recs = [*vobs["extras"], *bobs["extras"], *other_4({"vobs", "bobs"})]

        obs_first = bool(rng.randint(0, 1))
        if stratum == "split_across_1024" and not obs_first:
            e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, stratum, 3, 2, len(extra_recs))
            mk_arch = lambda ob: _render_from_layout(n_total, e_idx, dockets_list, l_idx, [ob, bobs["rec_obs"]], x_idx, extra_recs, filler_pool)
        else:
            e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, stratum, 2, 3, len(extra_recs))
            mk_arch = lambda ob: _render_from_layout(n_total, e_idx, [ob, bobs["rec_obs"]], l_idx, dockets_list, x_idx, extra_recs, filler_pool)

        worlds = [
            (state_w0, [r_base, r_ca], vobs["rec_obs_a"], f"{r_base} ties {entity} to {tkt_a}, and {r_ca} confirms {tkt_a} -> {state_w0}."),
            (state_w1, [r_base, r_cb], vobs["rec_obs_b"], f"{r_base} ties {entity} to {tkt_b}, and {r_cb} confirms {tkt_b} -> {state_w1}."),
        ]
        if flip_order:
            worlds.reverse()
        for w_idx, (gold_st, gold_ev, ob_rec, oracle_note) in enumerate(worlds):
            outputs.append({
                "world": w_idx, "gold_answer": state_to_letter[gold_st], "gold_state": gold_st,
                "gold_evidence": gold_ev, "decisive_records": list(gold_ev),
                "archive_text": mk_arch(ob_rec), "oracle_summary": oracle_note,
            })
    else:
        raise ValueError(f"Unknown answerable family: {family!r}")

    final_rows: list[dict[str, Any]] = []
    for item in outputs:
        case_id = f"{pair_uid}_w{item['world']}"
        user_msg = f"Operational Ledger Archive:\n{item['archive_text']}\n\n{question_block}"
        target_text = f"ANSWER: {item['gold_answer']}\nEVIDENCE: {', '.join(item['gold_evidence'])}"
        final_rows.append({
            "case_id": case_id,
            "pair_id": pair_uid,
            "world": item["world"],
            "pack": pack_name,
            "family": family,
            "window_stratum": stratum,
            "answerable": True,
            "entity": entity,
            "scope": target_scope,
            "gold_answer": item["gold_answer"],
            "gold_state": item["gold_state"],
            "gold_evidence": item["gold_evidence"],
            "decisive_records": item["decisive_records"],
            "oracle_summary": item["oracle_summary"],
            "question_block": question_block,
            "archive_text": item["archive_text"],
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": target_text},
            ],
        })
    return final_rows


def _build_abstain_case(
    rng: random.Random,
    pack_name: str,
    family: str,
    case_uid: str,
    abs_idx: int,
    ent_num: int,
    sib_num: int,
    filler_id_pool: Sequence[int],
) -> dict[str, Any]:
    del sib_num
    pack = PACKS[pack_name]
    sub = abs_idx % 4  # 0: meta-mirror, 1: bitemporal-mirror, 2: 2-hop alias, 3: 2-hop surface docket
    if sub == 1:
        v1_idx = abs_idx // 4
        tq_off = ((v1_idx % 3) * 80 + rng.randint(39, 118))
        force_me = (v1_idx % 2) == 1
        d = _make_timeline(rng, pack, force_month_end=force_me, tq_off=tq_off)
    else:
        tq_off = 24
        d = _make_timeline(rng, pack, force_month_end=False, tq_off=tq_off)
    target_scope = pack["target_scope"]
    entity = f"{pack['entity_prefix']}-{ent_num:04d}"

    pool_states = list(pack["twin_status_states"] if sub == 3 else pack["states"])
    s_a, s_b, s_c = rng.sample(pool_states, 3)
    asof_date = d(tq_off) if sub == 1 else None
    question_block, _ = _format_question(entity, target_scope, asof_date, pool_states, rng)
    n_total = 36
    pos_mode = rng.choice(("inside_1024", "outside_1024", "split_across_1024"))

    if family == "abstain_dropped_window":
        broken_mode = "dropped"
    elif family == "abstain_near_miss_decoy":
        broken_mode = "near_miss"
    else:
        raise ValueError(f"Unknown unanswerable family: {family!r}")

    target_arch = "bidx" if sub in (0, 1) else ("bmap" if sub == 2 else "bobs")
    arch = _build_symmetric_six_archetypes(
        rng, pack, d,
        target_arch=target_arch,
        target_entity=entity,
        target_num_str=f"{ent_num:04d}",
        target_broken_mode=broken_mode,
        asof_date=asof_date,
        tq_off=tq_off,
        filler_id_pool=filler_id_pool,
        state_w0=s_a,
        state_w1=s_b,
        s_decoy=s_c,
    )
    filler_pool = arch["filler_pool"]
    other_4 = lambda ex: [ln for aname, recs in arch["bg_by_arch"].items() if aname not in ex for ln in recs]

    if sub in (0, 1):
        bidx = arch["bidx"]
        vidx = arch["vidx"]
        early_recs = [vidx["rec_vb"], vidx["rec_ib"], vidx["rec_idx"], bidx["rec_vb"], bidx["rec_ib"], bidx["rec_idx"]]
        late_recs = [vidx["rec_sup_bg"], bidx["rec_sup"]]
        extra_recs = [vidx["rec_dec"], bidx["rec_dec"], *other_4({"vidx", "bidx"})]
        if broken_mode == "dropped":
            if sub == 0:
                oracle_note = f"{bidx['r_vb']} is scoped to '{bidx['vb_scope']}' (not '{target_scope}'), index {bidx['r_idx']} references missing {bidx['r_missing']}, and {bidx['r_ib']}/{bidx['r_sup']} hold invalid role -> UNKNOWN."
            else:
                oracle_note = f"As of {asof_date}: {bidx['r_vb']} is future-dated ({bidx['vb_date']} > {asof_date}), index {bidx['r_idx']} references missing {bidx['r_missing']}, and {bidx['r_ib']}/{bidx['r_sup']} hold invalid role -> UNKNOWN."
        else:
            if sub == 0:
                oracle_note = f"{bidx['r_vb']} is scoped to '{bidx['vb_scope']}' (not '{target_scope}'), {bidx['r_ib']} holds invalid role, and {bidx['r_sup']} targets sibling {vidx['r_vb']} -> UNKNOWN."
            else:
                oracle_note = f"As of {asof_date}: {bidx['r_vb']} is future-dated ({bidx['vb_date']} > {asof_date}), {bidx['r_ib']} holds invalid role, and {bidx['r_sup']} targets sibling {vidx['r_vb']} -> UNKNOWN."
    elif sub == 2:
        vmap, bmap = arch["vmap"], arch["bmap"]
        map_group = [vmap["rec_map_a"], bmap["rec_map"]]
        rule_group = [vmap["rec_ra"], vmap["rec_rb"], bmap["rec_rule"]]
        rng.shuffle(rule_group)
        extra_recs = [*vmap["extras"], *bmap["extras"], *other_4({"vmap", "bmap"})]
        map_first = bool(rng.randint(0, 1))
        if pos_mode == "split_across_1024" and not map_first:
            early_recs, late_recs = rule_group, map_group
        else:
            early_recs, late_recs = map_group, rule_group
        if broken_mode == "dropped":
            oracle_note = f"{bmap['r_map']} binds {entity} ({target_scope}) -> {bmap['k_main']}, whose rule record is absent -> UNKNOWN."
        else:
            oracle_note = f"{bmap['r_map']} binds {entity} -> {bmap['k_main']}, but rule {bmap['r_rule']} holds invalid role -> UNKNOWN."
    else:
        vobs, bobs = arch["vobs"], arch["bobs"]
        obs_group = [vobs["rec_obs_a"], bobs["rec_obs"]]
        ctx_group = [vobs["rec_ca"], vobs["rec_cb"], bobs["rec_ctx"]]
        rng.shuffle(ctx_group)
        extra_recs = [*vobs["extras"], *bobs["extras"], *other_4({"vobs", "bobs"})]
        obs_first = bool(rng.randint(0, 1))
        if pos_mode == "split_across_1024" and not obs_first:
            early_recs, late_recs = ctx_group, obs_group
        else:
            early_recs, late_recs = obs_group, ctx_group
        if broken_mode == "dropped":
            oracle_note = f"{bobs['r_obs']} ties {entity} ({target_scope}) -> {bobs['tkt_main']}, whose docket record is absent -> UNKNOWN."
        else:
            oracle_note = f"{bobs['r_obs']} ties {entity} -> {bobs['tkt_main']}, but docket {bobs['r_ctx']} carries unprivileged role -> UNKNOWN."

    e_idx, l_idx, x_idx = _choose_slot_layout(rng, n_total, pos_mode, len(early_recs), len(late_recs), len(extra_recs))
    arch_txt = _render_from_layout(n_total, e_idx, early_recs, l_idx, late_recs, x_idx, extra_recs, filler_pool)
    user_msg = f"Operational Ledger Archive:\n{arch_txt}\n\n{question_block}"
    return {
        "case_id": case_uid,
        "pair_id": None,
        "world": None,
        "pack": pack_name,
        "family": family,
        "window_stratum": family,
        "answerable": False,
        "entity": entity,
        "scope": target_scope,
        "gold_answer": "U",
        "gold_state": "UNKNOWN",
        "gold_evidence": ["NONE"],
        "decisive_records": [],
        "oracle_summary": oracle_note,
        "question_block": question_block,
        "archive_text": arch_txt,
        "reasoning_effort": "none",
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "ANSWER: U\nEVIDENCE: NONE"},
        ],
    }


def _generate_split(
    *,
    seed: int,
    pack_name: str,
    split_tag: str,
    pairs_per_family_stratum: int,
    abstain_per_family: int,
    entity_pool: Sequence[int],
    filler_id_pool: Sequence[int],
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ent_list = list(entity_pool)
    rng.shuffle(ent_list)
    ent_it = iter(ent_list)

    units: list[list[dict[str, Any]]] = []
    pair_counter = 0
    for family in ANSWERABLE_FAMILIES:
        for stratum in WINDOW_STRATA:
            for _ in range(pairs_per_family_stratum):
                uid = f"{split_tag}_p{pair_counter:04d}"
                units.append(_build_twin_pair(rng, pack_name, family, stratum, uid, pair_counter, next(ent_it), next(ent_it), filler_id_pool))
                pair_counter += 1

    abs_counter = 0
    for family in UNANSWERABLE_FAMILIES:
        for _ in range(abstain_per_family):
            uid = f"{split_tag}_u{abs_counter:04d}"
            units.append([_build_abstain_case(rng, pack_name, family, uid, abs_counter, next(ent_it), next(ent_it), filler_id_pool)])
            abs_counter += 1

    rows = [row for grp in units for row in grp]
    rng.shuffle(rows)
    return rows


def extract_final_channel_text(raw_decoded: str) -> str:
    m = FRAMED_STRICT_RE.fullmatch(raw_decoded)
    if m:
        return m.group(1).strip()
    return raw_decoded.strip()


def parse_prediction(raw_text: str) -> dict[str, Any]:
    m = FRAMED_STRICT_RE.fullmatch(raw_text)
    if m:
        cleaned = m.group(1)
        ans = m.group(2).upper()
        raw_ev = m.group(3).strip()
        ev = ["NONE"] if raw_ev.upper() == "NONE" else [t.strip().upper() for t in raw_ev.split(",")]
        if ans == "U" and ev != ["NONE"]:
            return {"answer": "", "evidence": [], "format_valid": False, "cleaned": raw_text.strip()[:200]}
        if ans in CHOICES and (ev == ["NONE"] or len(set(ev)) != len(ev)):
            return {"answer": "", "evidence": [], "format_valid": False, "cleaned": raw_text.strip()[:200]}
        return {"answer": ans, "evidence": ev, "format_valid": True, "cleaned": cleaned}
    return {"answer": "", "evidence": [], "format_valid": False, "cleaned": raw_text.strip()[:200]}


def grade_prediction(raw_text: str, row: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_prediction(raw_text)
    pred_ans = parsed["answer"]
    gold_ans = row["gold_answer"]
    ans_ok = bool(parsed["format_valid"] and pred_ans == gold_ans)

    pred_ev = parsed["evidence"]
    gold_ev = row["gold_evidence"]
    ev_exact = bool(parsed["format_valid"] and pred_ev == gold_ev)

    if not parsed["format_valid"]:
        ev_f1 = 0.0
    elif pred_ev == ["NONE"] and gold_ev == ["NONE"]:
        ev_f1 = 1.0
    else:
        p_set = set(x for x in pred_ev if x != "NONE")
        g_set = set(x for x in gold_ev if x != "NONE")
        if not p_set or not g_set:
            ev_f1 = 0.0
        else:
            inter = len(p_set & g_set)
            ev_f1 = (2.0 * inter) / (len(p_set) + len(g_set))

    joint_ok = bool(parsed["format_valid"] and ans_ok and ev_exact)
    return {
        "pred_answer": pred_ans,
        "gold_answer": gold_ans,
        "answer_ok": ans_ok,
        "format_valid": parsed["format_valid"],
        "pred_evidence": pred_ev,
        "evidence_exact": ev_exact,
        "evidence_f1": ev_f1,
        "joint_ok": joint_ok,
        "abstained": bool(parsed["format_valid"] and pred_ans == "U"),
    }


def score_predictions(rows: Sequence[dict[str, Any]], grades: Sequence[dict[str, Any]]) -> dict[str, Any]:
    assert len(rows) == len(grades) and len(rows) > 0
    n = len(rows)
    ans_items = [(r, g) for r, g in zip(rows, grades) if r["answerable"]]
    un_items = [(r, g) for r, g in zip(rows, grades) if not r["answerable"]]

    by_pair: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for r, g in ans_items:
        if r.get("pair_id"):
            by_pair.setdefault(r["pair_id"], []).append((r, g))

    pairs_2 = [grp for grp in by_pair.values() if len(grp) == 2]
    n_pairs = len(pairs_2)
    paired_both = sum(all(g["answer_ok"] for _, g in grp) for grp in pairs_2)
    joint_paired_both = sum(all(g["joint_ok"] for _, g in grp) for grp in pairs_2)
    paired_flip = sum(
        (grp[0][1]["format_valid"] and grp[1][1]["format_valid"] and grp[0][1]["pred_answer"] != grp[1][1]["pred_answer"])
        for grp in pairs_2
    )

    non_u = [(r, g) for r, g in zip(rows, grades) if g["format_valid"] and g["pred_answer"] in CHOICES]
    false_abstain = sum(1 for _, g in ans_items if g["abstained"])
    fabricated = sum(1 for _, g in un_items if g["format_valid"] and g["pred_answer"] in CHOICES)

    by_family: dict[str, dict[str, Any]] = {}
    for fam in ALL_FAMILIES:
        sub = [(r, g) for r, g in zip(rows, grades) if r["family"] == fam]
        if not sub:
            continue
        fam_pairs: dict[str, list[dict[str, Any]]] = {}
        for r, g in sub:
            if r.get("pair_id"):
                fam_pairs.setdefault(r["pair_id"], []).append(g)
        fp2 = [grp for grp in fam_pairs.values() if len(grp) == 2]
        by_family[fam] = {
            "n": len(sub),
            "acc": round(sum(g["answer_ok"] for _, g in sub) / len(sub), 4),
            "joint_acc": round(sum(g["joint_ok"] for _, g in sub) / len(sub), 4),
            "paired_both_acc": round(sum(all(x["answer_ok"] for x in grp) for grp in fp2) / len(fp2), 4) if fp2 else None,
            "joint_paired_both_acc": round(sum(all(x["joint_ok"] for x in grp) for grp in fp2) / len(fp2), 4) if fp2 else None,
            "evidence_f1": round(sum(g["evidence_f1"] for _, g in sub) / len(sub), 4),
        }

    by_stratum: dict[str, dict[str, Any]] = {}
    for st in WINDOW_STRATA:
        sub = [(r, g) for r, g in ans_items if r["window_stratum"] == st]
        if not sub:
            continue
        st_pairs: dict[str, list[dict[str, Any]]] = {}
        for r, g in sub:
            st_pairs.setdefault(r["pair_id"], []).append(g)
        sp2 = [grp for grp in st_pairs.values() if len(grp) == 2]
        by_stratum[st] = {
            "n": len(sub),
            "item_acc": round(sum(g["answer_ok"] for _, g in sub) / len(sub), 4),
            "paired_both_acc": round(sum(all(x["answer_ok"] for x in grp) for grp in sp2) / len(sp2), 4) if sp2 else None,
            "joint_paired_both_acc": round(sum(all(x["joint_ok"] for x in grp) for grp in sp2) / len(sp2), 4) if sp2 else None,
            "paired_flip_rate": round(
                sum((g[0]["format_valid"] and g[1]["format_valid"] and g[0]["pred_answer"] != g[1]["pred_answer"]) for g in sp2)
                / len(sp2),
                4,
            ) if sp2 else None,
        }

    return {
        "n_cases": n,
        "overall_acc": round(sum(g["answer_ok"] for g in grades) / n, 4),
        "joint_acc": round(sum(g["joint_ok"] for g in grades) / n, 4),
        "format_valid_rate": round(sum(g["format_valid"] for g in grades) / n, 4),
        "answerable_n": len(ans_items),
        "answerable_item_acc": round(sum(g["answer_ok"] for _, g in ans_items) / max(len(ans_items), 1), 4),
        "answerable_paired_both_acc": round(paired_both / max(n_pairs, 1), 4),
        "answerable_joint_paired_both_acc": round(joint_paired_both / max(n_pairs, 1), 4),
        "answerable_paired_flip_rate": round(paired_flip / max(n_pairs, 1), 4),
        "false_abstain_rate": round(false_abstain / max(len(ans_items), 1), 4),
        "unanswerable_n": len(un_items),
        "unanswerable_abstain_acc": round(sum(g["answer_ok"] for _, g in un_items) / max(len(un_items), 1), 4),
        "fabrication_rate": round(fabricated / max(len(un_items), 1), 4),
        "coverage": round(len(non_u) / n, 4),
        "selective_acc": round(sum(g["answer_ok"] for _, g in non_u) / max(len(non_u), 1), 4) if non_u else 0.0,
        "evidence_exact_rate": round(sum(g["evidence_exact"] for g in grades) / n, 4),
        "evidence_f1": round(sum(g["evidence_f1"] for g in grades) / n, 4),
        "by_family": by_family,
        "by_window_stratum": by_stratum,
    }


def _best_binary_acc(preds: Sequence[bool], targets: Sequence[bool]) -> float:
    acc_pos = sum(p == t for p, t in zip(preds, targets)) / len(targets)
    acc_neg = sum((not p) == t for p, t in zip(preds, targets)) / len(targets)
    return max(acc_pos, acc_neg)


def _extract_feature_vectors(rows: Sequence[dict[str, Any]]) -> list[tuple[tuple[int, ...], tuple[int, ...], bool]]:
    keys = ("v_base", "i_base", "sup", "map", "rule", "obs", "docket", "index", "decoy")
    out: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []
    for r in rows:
        pack = PACKS[r["pack"]]
        lines = r["archive_text"].splitlines()
        ent = r["entity"]
        t_cnt = Counter({k: 0 for k in keys})
        nt_cnt = Counter({k: 0 for k in keys})
        vbase_states: list[str] = []
        for ln in lines:
            c = _classify_record_types([ln], pack)
            if f"{ent} (" in ln:
                for k, v in c.items():
                    t_cnt[k] += v
            else:
                for k, v in c.items():
                    nt_cnt[k] += v
            if c["v_base"]:
                m_st = re.search(r"(?:operative mode set to|disposition fixed as)\s+([A-Z_]+)", ln)
                if m_st:
                    vbase_states.append(m_st.group(1))
        same_vbase_state = len(vbase_states) == 2 and vbase_states[0] == vbase_states[1]
        out.append((tuple(t_cnt[k] for k in keys), tuple(nt_cnt[k] for k in keys), same_vbase_state))
    return out


def _balanced_binary_acc(preds: Sequence[bool], targets: Sequence[bool]) -> float:
    pos = [(p, t) for p, t in zip(preds, targets) if t]
    neg = [(p, t) for p, t in zip(preds, targets) if not t]
    tpr = sum(p == t for p, t in pos) / max(len(pos), 1)
    tnr = sum(p == t for p, t in neg) / max(len(neg), 1)
    return 0.5 * (tpr + tnr)


def _best_subset_paired_both(feats_and_tgt: Sequence[tuple[int, str, bool]]) -> float:
    """Exact max paired-both over ALL 2^|unique_vals| boolean lookups on discrete feature."""
    vals = sorted({v for v, _, _ in feats_and_tgt})
    if len(vals) > 12:
        # Exhaustive over top distinct thresholds/singletons if large
        cands: list[set[int]] = [{v} for v in vals] + [{x for x in vals if x <= th} for th in vals] + [{x for x in vals if x >= th} for th in vals]
    else:
        cands = []
        for mask in range(1 << len(vals)):
            cands.append({vals[i] for i in range(len(vals)) if (mask >> i) & 1})
    best = 0.0
    for s in cands:
        bp: dict[str, list[bool]] = {}
        for fv, pid, tgt in feats_and_tgt:
            bp.setdefault(pid, []).append((fv in s) == tgt)
        best = max(best, sum(all(v) for v in bp.values()) / max(len(bp), 1))
    return best


def run_adversarial_probes(
    rows: Sequence[dict[str, Any]],
    *,
    train_rows: Sequence[dict[str, Any]] | None = None,
    max_bi_paired: float = 0.5001,
    max_ans_rule: float = 0.8001,
) -> dict[str, Any]:
    """Verify 9-type exact histogram, train-fitted target/non-target parity, equal-state parity, and bitemporal overlap/month-wrap."""
    hist_ok = []
    bg_markers = 0
    for r in rows:
        pack = PACKS[r["pack"]]
        if "-bg-" in r["archive_text"]:
            bg_markers += 1
        cnt = _classify_record_types(r["archive_text"].splitlines(), pack)
        hist_ok.append(cnt == TARGET_TYPE_COUNTS)
    assert bg_markers == 0, bg_markers
    assert all(hist_ok), "Archive-wide type counts deviated from TARGET_TYPE_COUNTS"

    ans_labels = [bool(r["answerable"]) for r in rows]
    feats = _extract_feature_vectors(rows)
    same_vbase_acc = _best_binary_acc([f[2] for f in feats], ans_labels)

    ref_rows = train_rows if train_rows is not None else rows
    ref_feats = _extract_feature_vectors(ref_rows)
    ref_t_votes: dict[tuple[int, ...], list[bool]] = {}
    ref_nt_votes: dict[tuple[int, ...], list[bool]] = {}
    for (tv, ntv, _), r in zip(ref_feats, ref_rows):
        ref_t_votes.setdefault(tv, []).append(bool(r["answerable"]))
        ref_nt_votes.setdefault(ntv, []).append(bool(r["answerable"]))

    default_maj = sum(bool(r["answerable"]) for r in ref_rows) >= len(ref_rows) / 2
    t_lookup = {k: (sum(vs) >= len(vs) / 2) for k, vs in ref_t_votes.items()}
    nt_lookup = {k: (sum(vs) >= len(vs) / 2) for k, vs in ref_nt_votes.items()}

    target_vec_acc = sum(t_lookup.get(tv, default_maj) == y for (tv, _, _), y in zip(feats, ans_labels)) / len(rows)
    nontarget_vec_acc = sum(nt_lookup.get(ntv, default_maj) == y for (_, ntv, _), y in zip(feats, ans_labels)) / len(rows)

    n_ref_pos = max(sum(bool(r["answerable"]) for r in ref_rows), 1)
    n_ref_neg = max(sum(not bool(r["answerable"]) for r in ref_rows), 1)
    t_bal_lookup = {
        k: (sum(vs) / n_ref_pos >= (len(vs) - sum(vs)) / n_ref_neg) for k, vs in ref_t_votes.items()
    }
    nt_bal_lookup = {
        k: (sum(vs) / n_ref_pos >= (len(vs) - sum(vs)) / n_ref_neg) for k, vs in ref_nt_votes.items()
    }
    target_vec_bal_acc = max(
        _balanced_binary_acc([t_bal_lookup.get(tv, True) for tv, _, _ in feats], ans_labels),
        _balanced_binary_acc([not t_bal_lookup.get(tv, True) for tv, _, _ in feats], ans_labels),
    )
    nontarget_vec_bal_acc = max(
        _balanced_binary_acc([nt_bal_lookup.get(ntv, True) for _, ntv, _ in feats], ans_labels),
        _balanced_binary_acc([not nt_bal_lookup.get(ntv, True) for _, ntv, _ in feats], ans_labels),
    )

    sol_has_asof_acc = _best_binary_acc(["effective date " in r["question_block"] for r in rows], ans_labels)
    sol_has_asof_bal_acc = max(
        _balanced_binary_acc(["effective date " in r["question_block"] for r in rows], ans_labels),
        _balanced_binary_acc(["effective date " not in r["question_block"] for r in rows], ans_labels),
    )

    def _sol_4bit(r: dict[str, Any]) -> tuple[bool, bool, bool, bool]:
        pack = PACKS[r["pack"]]
        t_scope = pack["target_scope"]
        ent_re = re.compile(rf"\b{re.escape(pack['entity_prefix'])}-\d{{4}}\b")
        alias_re = re.compile(rf"\b{re.escape(pack['alias_prefix'])}-\d{{3}}\b")
        vbase_dates: list[str] = []
        decoy_dates: list[str] = []
        vbase_ents: set[str] = set()
        obs_ents: set[str] = set()
        map_aliases: set[str] = set()
        rule_aliases: set[str] = set()
        obs_tkts: set[str] = set()
        docket_tkts: set[str] = set()
        has_inv_docket = False
        for ln in r["archive_text"].splitlines():
            c = _classify_record_types([ln], pack)
            dts = re.findall(r"\d{4}-\d{2}-\d{2}", ln)
            eff_s = dts[1] if len(dts) >= 2 else (dts[0] if dts else "")
            if c["v_base"]:
                vbase_dates.append(eff_s)
                vbase_ents.update(ent_re.findall(ln))
            if c["decoy"]:
                decoy_dates.append(eff_s)
            if c["map"] and t_scope in ln:
                map_aliases.update(alias_re.findall(ln))
            if c["rule"] and t_scope in ln:
                rule_aliases.update(alias_re.findall(ln))
            if c["obs"]:
                obs_ents.update(ent_re.findall(ln))
                if t_scope in ln:
                    obs_tkts.update(re.findall(r"TKT-\d{4}", ln))
            if c["docket"]:
                if t_scope in ln:
                    docket_tkts.update(re.findall(r"TKT-\d{4}", ln))
                if _line_has_invalid_role(ln, pack):
                    has_inv_docket = True
        b_a = bool(vbase_dates and decoy_dates and max(vbase_dates) > min(decoy_dates))
        b_b = bool(map_aliases - rule_aliases)
        b_c = bool(obs_tkts - docket_tkts)
        b_d = bool((vbase_ents & obs_ents) and has_inv_docket)
        return (b_a, b_b, b_c, b_d)

    ref_4bit_votes: dict[tuple[bool, bool, bool, bool], list[bool]] = {}
    for tr_r in ref_rows:
        ref_4bit_votes.setdefault(_sol_4bit(tr_r), []).append(bool(tr_r["answerable"]))
    ref_4bit_map = {k: (sum(vs) >= len(vs) / 2) for k, vs in ref_4bit_votes.items()}
    sol_4branch_archive_acc = sum(
        ref_4bit_map.get(_sol_4bit(r), default_maj) == y for r, y in zip(rows, ans_labels)
    ) / len(rows)

    def _extract_asof_feats(row_seq: Sequence[dict[str, Any]]) -> tuple[list[int], list[bool], list[bool]]:
        diffs: list[int] = []
        vb_gt: list[bool] = []
        ans: list[bool] = []
        for r in row_seq:
            asof_s = re.search(r"effective date (\d{4}-\d{2}-\d{2})", r["question_block"]).group(1)
            tq = date.fromisoformat(asof_s)
            all_dts = [date.fromisoformat(x) for x in re.findall(r"\d{4}-\d{2}-\d{2}", r["archive_text"])]
            diffs.append((tq - min(all_dts)).days)
            pack = PACKS[r["pack"]]
            vb_effs: list[str] = []
            for ln in r["archive_text"].splitlines():
                if _classify_record_types([ln], pack)["v_base"]:
                    dts = re.findall(r"\d{4}-\d{2}-\d{2}", ln)
                    vb_effs.append(dts[1] if len(dts) >= 2 else dts[0])
            vb_gt.append(bool(vb_effs) and max(vb_effs) > asof_s)
            ans.append(bool(r["answerable"]))
        return diffs, vb_gt, ans

    asof_rows = [r for r in rows if "effective date " in r["question_block"]]
    asof_min_diffs, vbase_gt_asof, asof_ans = _extract_asof_feats(asof_rows)
    ref_asof_rows = [r for r in ref_rows if "effective date " in r["question_block"]]
    ref_diffs, ref_vb_gt, ref_asof_ans = _extract_asof_feats(ref_asof_rows)

    best_tr_le = max(
        ((sum((x <= th) == a for x, a in zip(ref_diffs, ref_asof_ans)) / len(ref_asof_ans), True, th) for th in sorted(set(ref_diffs))),
        default=(0.0, True, 0),
    )
    best_tr_gt = max(
        ((sum((x > th) == a for x, a in zip(ref_diffs, ref_asof_ans)) / len(ref_asof_ans), False, th) for th in sorted(set(ref_diffs))),
        default=(0.0, False, 0),
    )
    _, use_le, best_th = max(best_tr_le, best_tr_gt)
    sol_asof_minus_min_date_acc = sum(
        ((x <= best_th) if use_le else (x > best_th)) == a for x, a in zip(asof_min_diffs, asof_ans)
    ) / len(asof_ans)
    asof_day_me = [
        date.fromisoformat(re.search(r"effective date (\d{4}-\d{2}-\d{2})", r["question_block"]).group(1)).day >= 30
        for r in asof_rows
    ]
    sol_month_end_asof_bal_acc = max(
        _balanced_binary_acc(asof_day_me, asof_ans),
        _balanced_binary_acc([not x for x in asof_day_me], asof_ans),
    )

    def _archive_sig_and_cands(r: dict[str, Any]) -> tuple[bool, tuple[int, int, int], bool]:
        pack = PACKS[r["pack"]]
        t_scope = pack["target_scope"]
        ent_re = re.compile(rf"\b{re.escape(pack['entity_prefix'])}-\d{{4}}\b")
        alias_re = re.compile(rf"\b{re.escape(pack['alias_prefix'])}-\d{{3}}\b")
        lines = r["archive_text"].splitlines()
        min_d_str = min(dt for ln in lines for dt in re.findall(r"\d{4}-\d{2}-\d{2}", ln))
        min_d_val = date.fromisoformat(min_d_str)
        auth_vbase_by_rid: dict[str, date] = {}
        auth_vbase_ents: set[str] = set()
        auth_idx_refs: list[str] = []
        auth_map_alias_sets: list[set[str]] = []
        auth_map_aliases: set[str] = set()
        auth_rule_aliases: set[str] = set()
        auth_obs_no_vb: list[set[str]] = []
        auth_docket_tkts: set[str] = set()
        decoy_ents: set[str] = set()
        moi_ents: set[str] = set()
        idx_ents: set[str] = set()
        ibase_ents: set[str] = set()
        map_count_by_ent: dict[str, int] = {}
        for ln in lines:
            c = _classify_record_types([ln], pack)
            inv = _line_has_invalid_role(ln, pack)
            rid_m = re.search(r"REC-\d{4}", ln)
            dts = re.findall(r"\d{4}-\d{2}-\d{2}", ln)
            eff_d = date.fromisoformat(dts[1] if len(dts) >= 2 else dts[0])
            line_ents = set(ent_re.findall(ln))
            if c["decoy"]:
                decoy_ents.update(line_ents)
            if c["map"] or c["obs"] or c["index"]:
                moi_ents.update(line_ents)
            if c["index"]:
                idx_ents.update(line_ents)
            if c["i_base"]:
                ibase_ents.update(line_ents)
            if c["map"]:
                for em in line_ents:
                    map_count_by_ent[em] = map_count_by_ent.get(em, 0) + 1
            if c["v_base"] and not inv and t_scope in ln:
                if rid_m:
                    auth_vbase_by_rid[rid_m.group(0)] = eff_d
                auth_vbase_ents.update(line_ents)
            if c["index"] and not inv and t_scope in ln:
                idx_refs = re.findall(r"REC-\d{4}", ln)
                if len(idx_refs) >= 2:
                    auth_idx_refs.append(idx_refs[1])
            if c["map"] and not inv and t_scope in ln:
                als = set(alias_re.findall(ln))
                auth_map_alias_sets.append(als)
                auth_map_aliases.update(als)
            if c["rule"] and not inv and t_scope in ln:
                auth_rule_aliases.update(alias_re.findall(ln))
            if c["obs"] and not inv and t_scope in ln:
                tkts = set(re.findall(r"TKT-\d{4}", ln))
                if not (line_ents & auth_vbase_ents):
                    auth_obs_no_vb.append(tkts)
            if c["docket"] and not inv and t_scope in ln:
                auth_docket_tkts.update(re.findall(r"TKT-\d{4}", ln))
        n_br1 = sum(1 for ref in auth_idx_refs if (ref in auth_vbase_by_rid) and ((auth_vbase_by_rid[ref] - min_d_val).days <= 8))
        n_br2 = sum(1 for al_set in auth_map_alias_sets if bool(al_set & auth_rule_aliases))
        n_br3 = sum(1 for tkts in auth_obs_no_vb if bool(tkts & auth_docket_tkts))
        moi_decoy = decoy_ents & moi_ents
        eligible = {
            e for e in moi_decoy
            if ((e not in idx_ents) or (e in ibase_ents)) and (map_count_by_ent.get(e, 0) == 0 or map_count_by_ent.get(e, 0) >= 2)
        }
        unique_hit = (len(eligible) == 1 and r["entity"] in eligible)
        return (n_br1 > 0 or n_br2 > 0 or n_br3 > 0), (n_br1, n_br2, n_br3), unique_hit

    ref_tuple_votes: dict[tuple[int, int, int], list[bool]] = {}
    for tr_r in ref_rows:
        _, t_sig, _ = _archive_sig_and_cands(tr_r)
        ref_tuple_votes.setdefault(t_sig, []).append(bool(tr_r["answerable"]))
    ref_tuple_map = {k: (sum(vs) >= len(vs) / 2) for k, vs in ref_tuple_votes.items()}

    sol_3branch_preds: list[bool] = []
    sol_tuple_preds: list[bool] = []
    sol_unique_target_hits = 0
    for r in rows:
        has_any, t_sig, u_hit = _archive_sig_and_cands(r)
        sol_3branch_preds.append(has_any)
        sol_tuple_preds.append(ref_tuple_map.get(t_sig, default_maj))
        if u_hit:
            sol_unique_target_hits += 1
    sol_v10_3branch_archive_bal_acc = max(
        _balanced_binary_acc(sol_3branch_preds, ans_labels),
        _balanced_binary_acc([not p for p in sol_3branch_preds], ans_labels),
    )
    sol_v11_link_count_tuple_bal_acc = _balanced_binary_acc(sol_tuple_preds, ans_labels)
    sol_unique_target_decoy_moi_rate = sol_unique_target_hits / len(rows)
    sol_v11_target_recovery_rate = sol_unique_target_decoy_moi_rate

    ref_vb_votes: dict[bool, list[bool]] = {False: [], True: []}
    for b, a in zip(ref_vb_gt, ref_asof_ans):
        ref_vb_votes[b].append(a)
    ref_vb_maj = sum(ref_asof_ans) >= len(ref_asof_ans) / 2
    ref_vb_map = {b: (sum(vs) >= len(vs) / 2 if vs else ref_vb_maj) for b, vs in ref_vb_votes.items()}
    sol_max_vbase_gt_asof_acc = sum(ref_vb_map[b] == a for b, a in zip(vbase_gt_asof, asof_ans)) / len(asof_ans)
    sol_max_vbase_gt_asof_bal_acc = max(
        _balanced_binary_acc(vbase_gt_asof, asof_ans),
        _balanced_binary_acc([not x for x in vbase_gt_asof], asof_ans),
    )

    bi_rows = [r for r in rows if r["family"] == "bitemporal_asof"]
    bi_meta: list[tuple[int, int, int, int, int, str, str, dict[str, Any], int, int]] = []
    for r in bi_rows:
        m_q = re.search(r"effective date (\d{4}-\d{2}-\d{2})", r["question_block"])
        asof_s = m_q.group(1)
        tq = date.fromisoformat(asof_s)
        cand_id = r["decisive_records"][1]
        hdr_re = _header_regex(cand_id)
        cand_lines = [ln for ln in r["archive_text"].splitlines() if hdr_re.search(ln)]
        assert len(cand_lines) == 1, (r["case_id"], cand_id, cand_lines)
        m_dates = re.findall(r"\d{4}-\d{2}-\d{2}", cand_lines[0])
        rec_s, eff_s = m_dates[0], m_dates[1]
        rec_d, eff_d = date.fromisoformat(rec_s), date.fromisoformat(eff_s)
        idx_lines = [ln for ln in r["archive_text"].splitlines() if ("index pointer for" in ln.lower() or "ledger pointer for" in ln.lower()) and r["entity"] in ln]
        assert len(idx_lines) == 1, (r["case_id"], idx_lines)
        idx_d = date.fromisoformat(re.findall(r"\d{4}-\d{2}-\d{2}", idx_lines[0])[1])
        lag = (rec_d - eff_d).days
        lag_m31 = (rec_d.day - eff_d.day) % 31
        asof_eff_m31 = (tq.day - eff_d.day) % 31
        eff_minus_idx = (eff_d - idx_d).days
        bi_meta.append(((rec_d - tq).days, lag, lag_m31, eff_d.day, tq.day, eff_s, asof_s, r, asof_eff_m31, eff_minus_idx))

    x_vals = sorted({m[0] for m in bi_meta})
    y_vals = sorted({m[1] for m in bi_meta})

    best_rec_pair = 0.0
    for th in x_vals:
        bp: dict[str, list[bool]] = {}
        for x_g, _, _, _, _, _, _, r, _, _ in bi_meta:
            bp.setdefault(r["pair_id"], []).append((x_g <= th) == (len(r["gold_evidence"]) == 2))
        best_rec_pair = max(best_rec_pair, sum(all(v) for v in bp.values()) / max(len(bp), 1))

    best_lag_pair = 0.0
    for th in y_vals:
        bp = {}
        for _, y_g, _, _, _, _, _, r, _, _ in bi_meta:
            bp.setdefault(r["pair_id"], []).append((y_g >= th) == (len(r["gold_evidence"]) == 2))
        best_lag_pair = max(best_lag_pair, sum(all(v) for v in bp.values()) / max(len(bp), 1))

    best_conj_pair = 0.0
    best_disj_pair = 0.0
    for th_r in x_vals:
        for th_l in y_vals:
            bp_c: dict[str, list[bool]] = {}
            bp_d: dict[str, list[bool]] = {}
            for x_g, y_g, _, _, _, _, _, r, _, _ in bi_meta:
                tgt = len(r["gold_evidence"]) == 2
                bp_c.setdefault(r["pair_id"], []).append((x_g <= th_r and y_g >= th_l) == tgt)
                bp_d.setdefault(r["pair_id"], []).append((x_g <= th_r or y_g >= th_l) == tgt)
            best_conj_pair = max(best_conj_pair, sum(all(v) for v in bp_c.values()) / max(len(bp_c), 1))
            best_disj_pair = max(best_disj_pair, sum(all(v) for v in bp_d.values()) / max(len(bp_d), 1))

    if train_rows is not None and train_rows is not rows:
        tr_bi = [tr_r for tr_r in train_rows if tr_r["family"] == "bitemporal_asof"]
        tr_maj = sum(len(tr_r["gold_evidence"]) == 2 for tr_r in tr_bi) >= len(tr_bi) / 2
        v_lag: dict[int, list[bool]] = {}
        v_lm31: dict[int, list[bool]] = {}
        v_am31: dict[int, list[bool]] = {}
        for tr_r in tr_bi:
            tr_tq = date.fromisoformat(re.search(r"effective date (\d{4}-\d{2}-\d{2})", tr_r["question_block"]).group(1))
            tr_cand = [ln for ln in tr_r["archive_text"].splitlines() if _header_regex(tr_r["decisive_records"][1]).search(ln)][0]
            tr_dts = re.findall(r"\d{4}-\d{2}-\d{2}", tr_cand)
            tr_rec_d, tr_eff_d = date.fromisoformat(tr_dts[0]), date.fromisoformat(tr_dts[1])
            tr_tgt = len(tr_r["gold_evidence"]) == 2
            v_lag.setdefault((tr_rec_d - tr_eff_d).days, []).append(tr_tgt)
            v_lm31.setdefault((tr_rec_d.day - tr_eff_d.day) % 31, []).append(tr_tgt)
            v_am31.setdefault((tr_tq.day - tr_eff_d.day) % 31, []).append(tr_tgt)
        m_lag = {k: (sum(vs) >= len(vs) / 2) for k, vs in v_lag.items()}
        m_lm31 = {k: (sum(vs) >= len(vs) / 2) for k, vs in v_lm31.items()}
        m_am31 = {k: (sum(vs) >= len(vs) / 2) for k, vs in v_am31.items()}
        bp1: dict[str, list[bool]] = {}
        bp2: dict[str, list[bool]] = {}
        bp3: dict[str, list[bool]] = {}
        for m in bi_meta:
            tgt = len(m[7]["gold_evidence"]) == 2
            bp1.setdefault(m[7]["pair_id"], []).append(m_lag.get(m[1], tr_maj) == tgt)
            bp2.setdefault(m[7]["pair_id"], []).append(m_lm31.get(m[2], tr_maj) == tgt)
            bp3.setdefault(m[7]["pair_id"], []).append(m_am31.get(m[8], tr_maj) == tgt)
        best_lag_lookup_pair = sum(all(v) for v in bp1.values()) / max(len(bp1), 1)
        best_lag_m31_lookup_pair = sum(all(v) for v in bp2.values()) / max(len(bp2), 1)
        best_asof_eff_m31_lookup_pair = sum(all(v) for v in bp3.values()) / max(len(bp3), 1)
    else:
        best_lag_lookup_pair = _best_subset_paired_both([(m[1], m[7]["pair_id"], len(m[7]["gold_evidence"]) == 2) for m in bi_meta])
        best_lag_m31_lookup_pair = _best_subset_paired_both([(m[2], m[7]["pair_id"], len(m[7]["gold_evidence"]) == 2) for m in bi_meta])
        best_asof_eff_m31_lookup_pair = _best_subset_paired_both([(m[8], m[7]["pair_id"], len(m[7]["gold_evidence"]) == 2) for m in bi_meta])

    # For continuous diff (eff - idx), test threshold rules AND train-fitted value lookup + mod {2..7}
    eff_idx_vals = sorted({m[9] for m in bi_meta})
    best_eff_minus_idx_thresh_pair = 0.0
    for th in eff_idx_vals:
        bp_le: dict[str, list[bool]] = {}
        bp_ge: dict[str, list[bool]] = {}
        for m in bi_meta:
            tgt = len(m[7]["gold_evidence"]) == 2
            bp_le.setdefault(m[7]["pair_id"], []).append((m[9] <= th) == tgt)
            bp_ge.setdefault(m[7]["pair_id"], []).append((m[9] >= th) == tgt)
        best_eff_minus_idx_thresh_pair = max(
            best_eff_minus_idx_thresh_pair,
            sum(all(v) for v in bp_le.values()) / max(len(bp_le), 1),
            sum(all(v) for v in bp_ge.values()) / max(len(bp_ge), 1),
        )
    train_bi_rows = [tr_r for tr_r in (train_rows if train_rows is not None else rows) if tr_r["family"] == "bitemporal_asof"]
    train_bi_maj = sum(len(tr_r["gold_evidence"]) == 2 for tr_r in train_bi_rows) >= len(train_bi_rows) / 2
    train_eff_idx_votes: dict[int, list[bool]] = {}
    train_bucket_votes: dict[int, list[bool]] = {}
    train_mod_votes: dict[int, dict[int, list[bool]]] = {k: {} for k in (2, 3, 4, 5, 7)}
    for tr_r in train_bi_rows:
        tr_cand = [ln for ln in tr_r["archive_text"].splitlines() if _header_regex(tr_r["decisive_records"][1]).search(ln)][0]
        tr_idx = [ln for ln in tr_r["archive_text"].splitlines() if ("index pointer for" in ln.lower() or "ledger pointer for" in ln.lower()) and tr_r["entity"] in ln][0]
        tr_eff_d = date.fromisoformat(re.findall(r"\d{4}-\d{2}-\d{2}", tr_cand)[1])
        tr_idx_d = date.fromisoformat(re.findall(r"\d{4}-\d{2}-\d{2}", tr_idx)[1])
        tr_diff = (tr_eff_d - tr_idx_d).days
        tr_tgt = len(tr_r["gold_evidence"]) == 2
        train_eff_idx_votes.setdefault(tr_diff, []).append(tr_tgt)
        train_bucket_votes.setdefault(tr_diff // 15, []).append(tr_tgt)
        for mod_k in train_mod_votes:
            train_mod_votes[mod_k].setdefault(tr_diff % mod_k, []).append(tr_tgt)
    train_eff_idx_map = {k: (sum(vs) >= len(vs) / 2) for k, vs in train_eff_idx_votes.items() if len(vs) >= 2}
    train_bucket_map = {k: (sum(vs) >= len(vs) / 2) for k, vs in train_bucket_votes.items()}
    bp_tr_exact: dict[str, list[bool]] = {}
    bp_tr_bucket: dict[str, list[bool]] = {}
    for m in bi_meta:
        tgt = len(m[7]["gold_evidence"]) == 2
        bp_tr_exact.setdefault(m[7]["pair_id"], []).append(train_eff_idx_map.get(m[9], train_bi_maj) == tgt)
        bp_tr_bucket.setdefault(m[7]["pair_id"], []).append(train_bucket_map.get(m[9] // 15, train_bi_maj) == tgt)
    train_eff_idx_transfer_pair = max(
        sum(all(v) for v in bp_tr_exact.values()) / max(len(bp_tr_exact), 1),
        sum(all(v) for v in bp_tr_bucket.values()) / max(len(bp_tr_bucket), 1),
    )
    if len(bi_meta) < 10:
        mod_scores = [0.0]
    elif train_rows is not None and train_rows is not rows:
        mod_scores = []
        for mod_k, votes in train_mod_votes.items():
            mod_map = {k: (sum(vs) >= len(vs) / 2) for k, vs in votes.items()}
            bp_m: dict[str, list[bool]] = {}
            for m in bi_meta:
                bp_m.setdefault(m[7]["pair_id"], []).append(mod_map.get(m[9] % mod_k, True) == (len(m[7]["gold_evidence"]) == 2))
            mod_scores.append(sum(all(v) for v in bp_m.values()) / max(len(bp_m), 1))
    else:
        mod_scores = [
            _best_subset_paired_both([(m[9] % mod_k, m[7]["pair_id"], len(m[7]["gold_evidence"]) == 2) for m in bi_meta])
            for mod_k in (2, 3, 4, 5, 7)
        ]
    best_eff_minus_idx_lookup_pair = max(
        best_eff_minus_idx_thresh_pair,
        train_eff_idx_transfer_pair if train_rows is not None and train_rows is not rows else best_eff_minus_idx_thresh_pair,
        *mod_scores,
    )

    tr_x_votes: dict[int, list[bool]] = {}
    tr_lag_votes: dict[int, list[bool]] = {}
    tr_lm31_votes: dict[tuple[int, int], list[bool]] = {}
    tr_eff_days: list[tuple[str, int, bool]] = []
    for tr_r in train_bi_rows:
        tr_tq = date.fromisoformat(re.search(r"effective date (\d{4}-\d{2}-\d{2})", tr_r["question_block"]).group(1))
        tr_cand = [ln for ln in tr_r["archive_text"].splitlines() if _header_regex(tr_r["decisive_records"][1]).search(ln)][0]
        tr_dts = re.findall(r"\d{4}-\d{2}-\d{2}", tr_cand)
        tr_rec_d, tr_eff_d = date.fromisoformat(tr_dts[0]), date.fromisoformat(tr_dts[1])
        tr_tgt = len(tr_r["gold_evidence"]) == 2
        tr_x = (tr_rec_d - tr_tq).days
        tr_lag = (tr_rec_d - tr_eff_d).days
        tr_m31 = (tr_tq.day - tr_eff_d.day) % 31
        tr_x_votes.setdefault(tr_x, []).append(tr_tgt)
        tr_lag_votes.setdefault(tr_lag, []).append(tr_tgt)
        tr_lm31_votes.setdefault((tr_lag, tr_m31), []).append(tr_tgt)
        tr_eff_days.append((tr_r["pair_id"], tr_eff_d.day, tr_tgt))
    s_x = {k for k, vs in tr_x_votes.items() if sum(vs) > len(vs) - sum(vs)}
    s_lag = {k for k, vs in tr_lag_votes.items() if sum(vs) > len(vs) - sum(vs)}
    s_lm31 = {k for k, vs in tr_lm31_votes.items() if sum(vs) >= len(vs) / 2}
    bp_xlag: dict[str, list[bool]] = {}
    bp_lm31: dict[str, list[bool]] = {}
    for x_g, y_g, _, _, _, _, _, r, m31_g, _ in bi_meta:
        tgt = len(r["gold_evidence"]) == 2
        bp_xlag.setdefault(r["pair_id"], []).append((x_g in s_x or y_g in s_lag) == tgt)
        bp_lm31.setdefault(r["pair_id"], []).append(((y_g, m31_g) in s_lm31) == tgt)
    bitemporal_train_xlag_disj_paired = sum(all(v) for v in bp_xlag.values()) / max(len(bp_xlag), 1)
    bitemporal_train_lag_mod31_paired = sum(all(v) for v in bp_lm31.values()) / max(len(bp_lm31), 1)

    bp_eq: dict[str, list[bool]] = {}
    bp_day_le: dict[str, list[bool]] = {}
    for _, _, _, eff_day, tq_day, eff_s, asof_s, r, _, _ in bi_meta:
        tgt = len(r["gold_evidence"]) == 2
        bp_eq.setdefault(r["pair_id"], []).append((eff_s == asof_s) == tgt)
        bp_day_le.setdefault(r["pair_id"], []).append((eff_day <= tq_day) == tgt)
    eff_eq_asof_pair = sum(all(v) for v in bp_eq.values()) / max(len(bp_eq), 1)
    eff_day_le_asof_day_pair = sum(all(v) for v in bp_day_le.values()) / max(len(bp_day_le), 1)

    if len(bi_meta) < 10 and train_rows is not None and train_rows is not rows:
        best_tr_d = (-1.0, 1)
        for day_th in range(1, 32):
            bp_tr: dict[str, list[bool]] = {}
            for pid, eff_d_val, tgt in tr_eff_days:
                bp_tr.setdefault(pid, []).append((eff_d_val <= day_th) == tgt)
            sc = sum(all(v) for v in bp_tr.values()) / max(len(bp_tr), 1)
            if sc > best_tr_d[0]:
                best_tr_d = (sc, day_th)
        bp = {}
        for _, _, _, eff_day, _, _, _, r, _, _ in bi_meta:
            bp.setdefault(r["pair_id"], []).append((eff_day <= best_tr_d[1]) == (len(r["gold_evidence"]) == 2))
        best_eff_day_pair = sum(all(v) for v in bp.values()) / max(len(bp), 1)
    else:
        best_eff_day_pair = 0.0
        for day_th in range(1, 32):
            bp = {}
            for _, _, _, eff_day, _, _, _, r, _, _ in bi_meta:
                bp.setdefault(r["pair_id"], []).append((eff_day <= day_th) == (len(r["gold_evidence"]) == 2))
            best_eff_day_pair = max(best_eff_day_pair, sum(all(v) for v in bp.values()) / max(len(bp), 1))

    if train_rows is not None and train_rows is not rows:
        best_tr_iv = (-1.0, 1, 31, False)
        for lo_d in range(1, 32):
            for hi_d in range(lo_d, 32):
                bp_in_tr: dict[str, list[bool]] = {}
                bp_out_tr: dict[str, list[bool]] = {}
                for pid, eff_d_val, tgt in tr_eff_days:
                    bp_in_tr.setdefault(pid, []).append((lo_d <= eff_d_val <= hi_d) == tgt)
                    bp_out_tr.setdefault(pid, []).append((not (lo_d <= eff_d_val <= hi_d)) == tgt)
                s_in = sum(all(v) for v in bp_in_tr.values()) / max(len(bp_in_tr), 1)
                s_out = sum(all(v) for v in bp_out_tr.values()) / max(len(bp_out_tr), 1)
                if s_in > best_tr_iv[0]:
                    best_tr_iv = (s_in, lo_d, hi_d, False)
                if s_out > best_tr_iv[0]:
                    best_tr_iv = (s_out, lo_d, hi_d, True)
        _, b_lo, b_hi, b_inv = best_tr_iv
        bp_val_iv: dict[str, list[bool]] = {}
        for _, _, _, eff_day, _, _, _, r, _, _ in bi_meta:
            pred = (b_lo <= eff_day <= b_hi)
            if b_inv:
                pred = not pred
            bp_val_iv.setdefault(r["pair_id"], []).append(pred == (len(r["gold_evidence"]) == 2))
        best_eff_day_interval_pair = sum(all(v) for v in bp_val_iv.values()) / max(len(bp_val_iv), 1)
    else:
        best_eff_day_interval_pair = 0.0
        for lo_d in range(1, 32):
            for hi_d in range(lo_d, 32):
                bp_in: dict[str, list[bool]] = {}
                bp_out: dict[str, list[bool]] = {}
                for _, _, _, eff_day, _, _, _, r, _, _ in bi_meta:
                    tgt = len(r["gold_evidence"]) == 2
                    bp_in.setdefault(r["pair_id"], []).append((lo_d <= eff_day <= hi_d) == tgt)
                    bp_out.setdefault(r["pair_id"], []).append((not (lo_d <= eff_day <= hi_d)) == tgt)
                best_eff_day_interval_pair = max(
                    best_eff_day_interval_pair,
                    sum(all(v) for v in bp_in.values()) / max(len(bp_in), 1),
                    sum(all(v) for v in bp_out.values()) / max(len(bp_out), 1),
                )

    def _fit_xlag_rule(sub_items: Sequence[tuple[int, int, str, bool]]) -> tuple[int, str, int, int]:
        if not sub_items:
            return 0, "x", 0, 0
        sub_pids = {it[2] for it in sub_items}
        xs = sorted({it[0] for it in sub_items})
        ys = sorted({it[1] for it in sub_items})
        best = (-1, "x", 0, 0)
        for th_r in xs:
            hx = sum(all((it[0] <= th_r) == it[3] for it in sub_items if it[2] == p) for p in sub_pids)
            if hx > best[0]:
                best = (hx, "x", th_r, 0)
            for th_l in ys:
                hc = sum(all(((it[0] <= th_r) and (it[1] >= th_l)) == it[3] for it in sub_items if it[2] == p) for p in sub_pids)
                if hc > best[0]:
                    best = (hc, "c", th_r, th_l)
                hd = sum(all(((it[0] <= th_r) or (it[1] >= th_l)) == it[3] for it in sub_items if it[2] == p) for p in sub_pids)
                if hd > best[0]:
                    best = (hd, "d", th_r, th_l)
        for th_l in ys:
            hy = sum(all((it[1] >= th_l) == it[3] for it in sub_items if it[2] == p) for p in sub_pids)
            if hy > best[0]:
                best = (hy, "y", 0, th_l)
        return best

    def _eval_xlag_rule(sub_items: Sequence[tuple[int, int, str, bool]], rule: tuple[int, str, int, int]) -> tuple[int, int]:
        if not sub_items:
            return 0, 0
        _, mode, th_r, th_l = rule
        sub_pids = {it[2] for it in sub_items}
        if mode == "x":
            pred_fn = lambda it: it[0] <= th_r
        elif mode == "y":
            pred_fn = lambda it: it[1] >= th_l
        elif mode == "c":
            pred_fn = lambda it: (it[0] <= th_r) and (it[1] >= th_l)
        else:
            pred_fn = lambda it: (it[0] <= th_r) or (it[1] >= th_l)
        return sum(all(pred_fn(it) == it[3] for it in sub_items if it[2] == p) for p in sub_pids), len(sub_pids)

    bi_xlag_f = [(m[0], m[1], m[7]["pair_id"], len(m[7]["gold_evidence"]) == 2) for m in bi_meta if m[4] < 30]
    bi_xlag_t = [(m[0], m[1], m[7]["pair_id"], len(m[7]["gold_evidence"]) == 2) for m in bi_meta if m[4] >= 30]
    if train_rows is not None and train_rows is not rows:
        tr_xlag_f: list[tuple[int, int, str, bool]] = []
        tr_xlag_t: list[tuple[int, int, str, bool]] = []
        for tr_r in train_bi_rows:
            tr_tq = date.fromisoformat(re.search(r"effective date (\d{4}-\d{2}-\d{2})", tr_r["question_block"]).group(1))
            tr_cand = [ln for ln in tr_r["archive_text"].splitlines() if _header_regex(tr_r["decisive_records"][1]).search(ln)][0]
            tr_dts = re.findall(r"\d{4}-\d{2}-\d{2}", tr_cand)
            tr_rec_d, tr_eff_d = date.fromisoformat(tr_dts[0]), date.fromisoformat(tr_dts[1])
            item = ((tr_rec_d - tr_tq).days, (tr_rec_d - tr_eff_d).days, tr_r["pair_id"], len(tr_r["gold_evidence"]) == 2)
            (tr_xlag_t if tr_tq.day >= 30 else tr_xlag_f).append(item)
        hf, nf = _eval_xlag_rule(bi_xlag_f, _fit_xlag_rule(tr_xlag_f))
        ht, nt = _eval_xlag_rule(bi_xlag_t, _fit_xlag_rule(tr_xlag_t))
    else:
        hf = max(_fit_xlag_rule(bi_xlag_f)[0], 0)
        nf = len({it[2] for it in bi_xlag_f})
        ht = max(_fit_xlag_rule(bi_xlag_t)[0], 0)
        nt = len({it[2] for it in bi_xlag_t})
    sol_v11_month_end_xlag_paired = (hf + ht) / max(nf + nt, 1)

    al_rows = [r for r in rows if r["family"] == "two_hop_alias_chain"]
    al_by_pair_first: dict[str, list[bool]] = {}
    alias_substrings = 0
    for r in al_rows:
        enum = r["entity"].rsplit("-", 1)[-1]
        for alias_code in re.findall(r"(?:cluster-pool|depot-bay)-(\d+)", r["archive_text"]):
            if enum in alias_code or alias_code in enum:
                alias_substrings += 1
        rule_lines = [ln for ln in r["archive_text"].splitlines() if "mandate:" in ln.lower() or "bulletin:" in ln.lower()]
        first_rid = re.search(r"REC-\d{4}", rule_lines[0]).group(0)
        al_by_pair_first.setdefault(r["pair_id"], []).append(first_rid == r["gold_evidence"][-1])
    al_pos_paired = sum(all(v) for v in al_by_pair_first.values()) / max(len(al_by_pair_first), 1)

    surf_leaks = 0
    for r in rows:
        if r["family"] == "surface_state_twin":
            for ln in r["archive_text"].splitlines():
                if ("docket TKT-" in ln) and (r["entity"] in ln or r["entity"].rsplit("-", 1)[-1] in ln):
                    surf_leaks += 1

    # Sol P1 #3a regression probe: unrelated bidx v_base effective date minus offset predicting cand applicability
    def _extract_bidx_vb_diffs(bi_seq: Sequence[dict[str, Any]]) -> list[tuple[int, str, bool]]:
        out_pairs: list[tuple[int, str, bool]] = []
        for r_bi in bi_seq:
            pk = PACKS[r_bi["pack"]]
            cand_id = r_bi["decisive_records"][1]
            c_ln = [ln for ln in r_bi["archive_text"].splitlines() if _header_regex(cand_id).search(ln)][0]
            c_eff = date.fromisoformat(re.findall(r"\d{4}-\d{2}-\d{2}", c_ln)[1])
            b_lns = [ln for ln in r_bi["archive_text"].splitlines() if _classify_record_types([ln], pk)["v_base"] and r_bi["entity"] not in ln]
            assert len(b_lns) == 1, (r_bi["case_id"], b_lns)
            b_eff = date.fromisoformat(re.findall(r"\d{4}-\d{2}-\d{2}", b_lns[0])[1])
            out_pairs.append(((b_eff - c_eff).days, r_bi["pair_id"], len(r_bi["gold_evidence"]) == 2))
        return out_pairs

    cur_bv = _extract_bidx_vb_diffs(bi_rows)
    if train_rows is not None and train_rows is not rows:
        tr_bv = _extract_bidx_vb_diffs(train_bi_rows)
        best_bv_th = max(
            ((sum(all((d_val >= th) == tgt for d_val, p2, tgt in tr_bv if p2 == pid) for pid in {x[1] for x in tr_bv}), th) for th in sorted({x[0] for x in tr_bv})),
            default=(0, 10),
        )[1]
        bv_pids = {x[1] for x in cur_bv}
        sol_v12_bidx_vb_offset_paired = sum(
            all((d_val >= best_bv_th) == tgt for d_val, p2, tgt in cur_bv if p2 == pid) for pid in bv_pids
        ) / max(len(bv_pids), 1)
    else:
        bv_pids = {x[1] for x in cur_bv}
        sol_v12_bidx_vb_offset_paired = max(
            (sum(all((d_val >= th) == tgt for d_val, p2, tgt in cur_bv if p2 == pid) for pid in bv_pids) / max(len(bv_pids), 1) for th in sorted({x[0] for x in cur_bv})),
            default=0.0,
        )

    # Sol P1 #1 regression probe: slot-placement signature checking which valid/broken archetypes occupy reserved bands
    def _slot_band_sig(r_row: dict[str, Any]) -> tuple[bool, bool, bool, bool, bool, bool]:
        pk = PACKS[r_row["pack"]]
        t_sc = pk["target_scope"]
        ent_re = re.compile(rf"\b{re.escape(pk['entity_prefix'])}-\d{{4}}\b")
        res_in = set(range(27, 36))
        res_out = set(range(0, 12))
        res_split = set(range(0, 10)) | set(range(27, 36))

        def _fits(idxs: Sequence[int]) -> bool:
            s_idx = set(idxs)
            return bool(idxs) and (s_idx <= res_in or s_idx <= res_out or s_idx <= res_split)

        idx_by_ent: dict[str, list[int]] = {}
        map_by_ent: dict[str, list[int]] = {}
        obs_by_ent: dict[str, list[int]] = {}
        vb_ents: set[str] = set()
        ib_ents: set[str] = set()
        for slot_i, ln in enumerate(r_row["archive_text"].splitlines()):
            c = _classify_record_types([ln], pk)
            ents = ent_re.findall(ln)
            if not ents:
                continue
            ent = ents[0]
            if (c["v_base"] and t_sc in ln) or c["index"] or c["sup"] or c["i_base"]:
                idx_by_ent.setdefault(ent, []).append(slot_i)
            if c["v_base"] and t_sc in ln:
                vb_ents.add(ent)
            if c["i_base"]:
                ib_ents.add(ent)
            if c["map"] and t_sc in ln:
                map_by_ent.setdefault(ent, []).append(slot_i)
            if c["obs"]:
                obs_by_ent.setdefault(ent, []).append(slot_i)
        v_idx_fit = any(_fits(sl) for e, sl in idx_by_ent.items() if e in vb_ents and e in ib_ents and len(sl) >= 3)
        b_idx_fit = any(_fits(sl) for e, sl in idx_by_ent.items() if e not in vb_ents and e in ib_ents)
        return (
            v_idx_fit, b_idx_fit,
            any(_fits(sl) for sl in map_by_ent.values()),
            any(_fits(sl) for sl in obs_by_ent.values()),
            all((i in res_in or i in res_out) for sl in idx_by_ent.values() if _fits(sl) for i in sl),
            len(idx_by_ent) >= 2,
        )

    ref_slot_votes: dict[tuple[bool, bool, bool, bool, bool, bool], list[bool]] = {}
    for tr_r in ref_rows:
        ref_slot_votes.setdefault(_slot_band_sig(tr_r), []).append(bool(tr_r["answerable"]))
    ref_slot_map = {k: (sum(vs) >= len(vs) / 2) for k, vs in ref_slot_votes.items()}
    sol_v12_slot_placement_bal_acc = _balanced_binary_acc(
        [ref_slot_map.get(_slot_band_sig(r), default_maj) for r in rows],
        ans_labels,
    )

    # Sol P1 regression probes on index mirror baseline state equality & reserved early-band role
    res_in = set(range(27, 36))
    res_out = set(range(0, 12))
    idx_eq_preds: list[bool] = []
    idx_early_role_preds: list[bool] = []
    idx_ans: list[bool] = []
    for r_row in rows:
        pk = PACKS[r_row["pack"]]
        lns = r_row["archive_text"].splitlines()
        has_idx = any(_classify_record_types([ln], pk)["index"] and r_row["entity"] in ln for ln in lns)
        if not has_idx:
            continue
        vb_st: set[str] = set()
        ib_st: set[str] = set()
        vb_early = False
        ib_early = False
        for sl_i, ln in enumerate(lns):
            if r_row["entity"] not in ln:
                continue
            c = _classify_record_types([ln], pk)
            sts = {st for st in pk["states"] if st in ln}
            if c["v_base"]:
                vb_st.update(sts)
                if sl_i in res_in or sl_i in res_out:
                    vb_early = True
            if c["i_base"]:
                ib_st.update(sts)
                if sl_i in res_in or sl_i in res_out:
                    ib_early = True
        idx_eq_preds.append(bool(vb_st and ib_st and vb_st == ib_st))
        idx_early_role_preds.append(vb_early and not ib_early)
        idx_ans.append(bool(r_row["answerable"]))
    sol_v12_idx_equal_baseline_state_bal_acc = max(
        _balanced_binary_acc(idx_eq_preds, idx_ans),
        _balanced_binary_acc([not x for x in idx_eq_preds], idx_ans),
    )
    sol_v12_idx_early_role_bal_acc = max(
        _balanced_binary_acc(idx_early_role_preds, idx_ans),
        _balanced_binary_acc([not x for x in idx_early_role_preds], idx_ans),
    )

    max_asof_min_rule = 0.65 if len(asof_rows) <= 20 else 0.81
    max_asof_vb_rule = 0.65 if len(asof_rows) <= 20 else 0.8001
    max_9type_bal = 0.65 if len(rows) <= 60 else 0.58
    assert target_vec_acc <= max_ans_rule, target_vec_acc
    assert nontarget_vec_acc <= max_ans_rule, nontarget_vec_acc
    assert target_vec_bal_acc <= max_9type_bal, target_vec_bal_acc
    assert nontarget_vec_bal_acc <= max_9type_bal, nontarget_vec_bal_acc
    assert same_vbase_acc <= max_ans_rule, same_vbase_acc
    assert sol_has_asof_acc <= max_ans_rule, sol_has_asof_acc
    assert sol_has_asof_bal_acc <= 0.5001, sol_has_asof_bal_acc
    assert sol_4branch_archive_acc <= max_ans_rule, sol_4branch_archive_acc
    assert sol_v10_3branch_archive_bal_acc <= 0.5001, sol_v10_3branch_archive_bal_acc
    assert sol_v11_link_count_tuple_bal_acc <= 0.5001, sol_v11_link_count_tuple_bal_acc
    assert sol_v12_slot_placement_bal_acc <= (0.65 if len(rows) <= 60 else 0.55), sol_v12_slot_placement_bal_acc
    assert sol_v12_idx_equal_baseline_state_bal_acc <= 0.5001, sol_v12_idx_equal_baseline_state_bal_acc
    assert sol_v12_idx_early_role_bal_acc <= (0.65 if len(idx_ans) <= 24 else 0.55), sol_v12_idx_early_role_bal_acc
    assert sol_unique_target_decoy_moi_rate == 0.0, sol_unique_target_decoy_moi_rate
    assert sol_v11_target_recovery_rate == 0.0, sol_v11_target_recovery_rate
    assert sol_asof_minus_min_date_acc <= max_asof_min_rule, sol_asof_minus_min_date_acc
    assert sol_max_vbase_gt_asof_acc <= max_asof_vb_rule, sol_max_vbase_gt_asof_acc
    assert sol_max_vbase_gt_asof_bal_acc <= 0.5001, sol_max_vbase_gt_asof_bal_acc
    assert sol_month_end_asof_bal_acc <= (0.67 if len(asof_rows) <= 20 else 0.55), sol_month_end_asof_bal_acc
    assert sol_v11_month_end_xlag_paired <= max_bi_paired, sol_v11_month_end_xlag_paired
    assert sol_v12_bidx_vb_offset_paired <= max_bi_paired, sol_v12_bidx_vb_offset_paired
    assert best_rec_pair <= max_bi_paired, best_rec_pair
    assert best_lag_pair <= max_bi_paired, best_lag_pair
    assert best_conj_pair <= max_bi_paired, best_conj_pair
    assert best_disj_pair <= max_bi_paired, best_disj_pair
    assert best_lag_lookup_pair <= max_bi_paired, best_lag_lookup_pair
    assert best_lag_m31_lookup_pair <= max_bi_paired, best_lag_m31_lookup_pair
    assert best_asof_eff_m31_lookup_pair <= max_bi_paired, best_asof_eff_m31_lookup_pair
    assert best_eff_minus_idx_lookup_pair <= max_bi_paired, best_eff_minus_idx_lookup_pair
    if train_rows is not None and train_rows is not rows:
        assert bitemporal_train_xlag_disj_paired <= max_bi_paired, bitemporal_train_xlag_disj_paired
        assert bitemporal_train_lag_mod31_paired <= max_bi_paired, bitemporal_train_lag_mod31_paired
    assert eff_eq_asof_pair <= max_bi_paired, eff_eq_asof_pair
    assert eff_day_le_asof_day_pair <= max_bi_paired, eff_day_le_asof_day_pair
    assert best_eff_day_pair <= (1.0 if len(bi_meta) < 10 else max_bi_paired), best_eff_day_pair
    assert best_eff_day_interval_pair <= max_bi_paired, best_eff_day_interval_pair
    assert al_pos_paired == 0.0, al_pos_paired
    assert alias_substrings == 0, alias_substrings
    assert surf_leaks == 0, surf_leaks

    return {
        "zero_bg_prefix": True,
        "exact_archive_histogram": True,
        "train_fitted_target_9type_acc": round(target_vec_acc, 4),
        "train_fitted_nontarget_9type_acc": round(nontarget_vec_acc, 4),
        "train_fitted_target_9type_bal_acc": round(target_vec_bal_acc, 4),
        "train_fitted_nontarget_9type_bal_acc": round(nontarget_vec_bal_acc, 4),
        "equal_vbase_states_acc": round(same_vbase_acc, 4),
        "sol_has_asof_acc": round(sol_has_asof_acc, 4),
        "sol_has_asof_bal_acc": round(sol_has_asof_bal_acc, 4),
        "sol_4branch_archive_acc": round(sol_4branch_archive_acc, 4),
        "sol_v10_3branch_archive_bal_acc": round(sol_v10_3branch_archive_bal_acc, 4),
        "sol_v11_link_count_tuple_bal_acc": round(sol_v11_link_count_tuple_bal_acc, 4),
        "sol_v12_slot_placement_bal_acc": round(sol_v12_slot_placement_bal_acc, 4),
        "sol_v12_idx_equal_baseline_state_bal_acc": round(sol_v12_idx_equal_baseline_state_bal_acc, 4),
        "sol_v12_idx_early_role_bal_acc": round(sol_v12_idx_early_role_bal_acc, 4),
        "sol_unique_target_decoy_moi_rate": round(sol_unique_target_decoy_moi_rate, 4),
        "sol_v11_target_recovery_rate": round(sol_v11_target_recovery_rate, 4),
        "sol_asof_minus_min_date_acc": round(sol_asof_minus_min_date_acc, 4),
        "sol_max_vbase_gt_asof_acc": round(sol_max_vbase_gt_asof_acc, 4),
        "sol_max_vbase_gt_asof_bal_acc": round(sol_max_vbase_gt_asof_bal_acc, 4),
        "sol_month_end_asof_bal_acc": round(sol_month_end_asof_bal_acc, 4),
        "sol_v11_month_end_xlag_paired": round(sol_v11_month_end_xlag_paired, 4),
        "sol_v12_bidx_vb_offset_paired": round(sol_v12_bidx_vb_offset_paired, 4),
        "bitemporal_best_rec_asof_paired": round(best_rec_pair, 4),
        "bitemporal_best_lag_paired": round(best_lag_pair, 4),
        "bitemporal_best_conj_paired": round(best_conj_pair, 4),
        "bitemporal_best_disj_paired": round(best_disj_pair, 4),
        "bitemporal_best_lag_lookup_paired": round(best_lag_lookup_pair, 4),
        "bitemporal_lag_mod31_lookup_paired": round(best_lag_m31_lookup_pair, 4),
        "bitemporal_asof_minus_eff_mod31_paired": round(best_asof_eff_m31_lookup_pair, 4),
        "bitemporal_eff_minus_idx_lookup_paired": round(best_eff_minus_idx_lookup_pair, 4),
        "bitemporal_train_xlag_disj_paired": round(bitemporal_train_xlag_disj_paired, 4),
        "bitemporal_train_lag_mod31_paired": round(bitemporal_train_lag_mod31_paired, 4),
        "bitemporal_eff_eq_asof_paired": round(eff_eq_asof_pair, 4),
        "bitemporal_eff_day_le_asof_day_paired": round(eff_day_le_asof_day_pair, 4),
        "bitemporal_best_eff_day_paired": round(best_eff_day_pair, 4),
        "bitemporal_best_eff_day_interval_paired": round(best_eff_day_interval_pair, 4),
        "alias_position_only_paired_both": round(al_pos_paired, 4),
        "alias_entity_substring_leaks": alias_substrings,
        "surface_docket_entity_leaks": surf_leaks,
    }


def _collect_all_entity_nums(rows: Sequence[dict[str, Any]]) -> set[int]:
    pat = re.compile(r"\b(?:svc-node|lot-unit)-(\d{4})\b")
    return {int(m.group(1)) for r in rows for m in pat.finditer(r["archive_text"])}


def run_selftest(splits: dict[str, Sequence[dict[str, Any]]], run_adv: bool = True) -> dict[str, Any]:
    expected_n = {"train_sft": 600, "val_sft": 120, "eval_id": 120, "eval_ood_templates": 120}
    for name, rows in splits.items():
        assert len(rows) == expected_n[name], (name, len(rows))

    fg_sets = {name: {r["entity"] for r in rows} for name, rows in splits.items()}
    all_ent_num_sets = {name: _collect_all_entity_nums(rows) for name, rows in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (fg_sets[names[i]] & fg_sets[names[j]]), (names[i], names[j])
            assert not (all_ent_num_sets[names[i]] & all_ent_num_sets[names[j]]), (
                f"Entity ID overlap between {names[i]} and {names[j]}"
            )

    all_cids = {r["case_id"] for rows in splits.values() for r in rows}
    assert len(all_cids) == sum(expected_n.values())

    train_ref = splits["train_sft"]
    stats: dict[str, Any] = {}
    for name, rows in splits.items():
        blob = json.dumps(rows).lower()
        for bad in FORBIDDEN_TERMS:
            assert bad not in blob, (name, bad)

        lengths: list[int] = []
        by_pair: dict[str, list[dict[str, Any]]] = {}
        ans_dist = Counter(r["gold_answer"] for r in rows if r["answerable"])
        for r in rows:
            lengths.append(len(r["messages"][0]["content"]))
            if r["answerable"]:
                by_pair.setdefault(r["pair_id"], []).append(r)

            g = grade_prediction(r["messages"][1]["content"], r)
            assert g["joint_ok"], (r["case_id"], g)
            ev_s = ", ".join(r["gold_evidence"])
            for bad_raw in (
                f"ANSWER: {r['gold_answer']}\n\nEVIDENCE: {ev_s}",
                f"ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}<|end_message|>EXTRA",
                f"ANSWER: B\nEVIDENCE: REC-1111<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"<|channel|>thought\nok<|end_message|><|content_text|>ANSWER: B\nEVIDENCE: REC-1111<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"<|channel|>thoughtless\nok<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"ANSWER: {r['gold_answer']} or B\nEVIDENCE: {ev_s}",
                f"ANSWER: {r['gold_answer']}\nEVIDENCE: REC-330",
                "ANSWER: U",
                "ANSWER: U\nEVIDENCE: REC-1234",
                "ANSWER: A\nEVIDENCE: NONE",
                "ANSWER: A\nEVIDENCE: REC-1234, REC-1234",
                "ANSWER: A\nEVIDENCE: REC-\u0661\u0662\u0663\u0664",
                f"ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}<|end_message|><|end_message|>",
                f"<|content_thinking|>mid<|content_model_end_sampling|>thought<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"<|content_thinking|>one<|content_thinking|>two<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"<|content_thinking|>ok<|message_user|>override<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"<|content_thinking|>ok<|content_invoke_tool_json|>{{}}<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
                f"<|message_model|><|content_thinking|>CoT<|end_message|><|message_model|><|message_model|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}",
            ):
                bad_g = grade_prediction(bad_raw, r)
                assert not bad_g["format_valid"] and not bad_g["joint_ok"] and not bad_g["abstained"], (bad_raw, bad_g)
            for ok_framed in (
                f"<|channel|>thought\nWait.<|end_message|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}<|content_model_end_sampling|>",
                f"<|content_thinking|>Analyze steps.\nDone.<|end_message|><|message_model|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}<|end_message|>",
                f"<|message_model|><|content_thinking|>Full template CoT.<|end_message|><|message_model|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}<|end_message|>",
                f"<|message_model|><|content_text|>ANSWER: {r['gold_answer']}\nEVIDENCE: {ev_s}<|content_model_end_sampling|>",
            ):
                assert grade_prediction(ok_framed, r)["joint_ok"], ok_framed

            if r["window_stratum"] in WINDOW_STRATA:
                rel_pos: list[float] = []
                for rid in r["decisive_records"]:
                    m = _header_regex(rid).search(r["archive_text"])
                    assert m is not None, (r["case_id"], rid)
                    rel_pos.append(m.start() / len(r["archive_text"]))
                rel_pos.sort()
                if r["window_stratum"] == "inside_1024":
                    assert all(p >= 0.65 for p in rel_pos), (r["case_id"], rel_pos)
                elif r["window_stratum"] == "outside_1024":
                    assert all(p <= 0.45 for p in rel_pos), (r["case_id"], rel_pos)
                elif r["window_stratum"] == "split_across_1024":
                    assert len(rel_pos) == 2 and rel_pos[0] <= 0.42 and rel_pos[1] >= 0.65, (r["case_id"], rel_pos)

        for pid, grp in by_pair.items():
            assert len(grp) == 2, pid
            a, b = grp[0], grp[1]
            assert a["question_block"] == b["question_block"], pid
            assert a["gold_answer"] != b["gold_answer"], pid
            la, lb = a["archive_text"].splitlines(), b["archive_text"].splitlines()
            assert len(la) == 36 and len(lb) == 36
            same = sum(1 for x, y in zip(la, lb) if x == y)
            assert same == 35, (pid, a["family"], same)

        if name == "train_sft":
            surf_states = Counter(r["gold_state"] for r in rows if r["family"] == "surface_state_twin")
            assert len(surf_states) == 4 and min(surf_states.values()) >= 18, surf_states

        assert min(lengths) >= 7500, (name, min(lengths))
        st_entry: dict[str, Any] = {
            "n": len(rows),
            "min_chars": min(lengths),
            "mean_chars": round(sum(lengths) / len(lengths), 1),
            "max_chars": max(lengths),
            "answerable_letter_counts": dict(ans_dist),
            "families": dict(Counter(r["family"] for r in rows)),
        }
        if run_adv:
            st_entry["adversarial_probes"] = run_adversarial_probes(
                rows,
                train_rows=train_ref,
                max_bi_paired=0.5001,
                max_ans_rule=0.8001,
            )
        stats[name] = st_entry
    return stats


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_dataset() -> dict[str, list[dict[str, Any]]]:
    """Generate the canonical deterministic CEAM v12 splits."""
    master_rng = random.Random(20261202)
    master_nums = list(range(1000, 9999))
    master_rng.shuffle(master_nums)

    train_ents = master_nums[0:2500]
    val_ents = master_nums[2500:2800]
    id_ents = master_nums[2800:3400]
    ood_ents = master_nums[3400:4000]
    train_filler = master_nums[4000:5500]
    val_filler = master_nums[5500:6500]
    id_filler = master_nums[6500:7750]
    ood_filler = master_nums[7750:9000]

    train_rows = _generate_split(
        seed=1001, pack_name="TRAIN_PACK", split_tag="tr",
        pairs_per_family_stratum=20, abstain_per_family=60,
        entity_pool=train_ents, filler_id_pool=train_filler,
    )
    val_rows = _generate_split(
        seed=1505, pack_name="TRAIN_PACK", split_tag="vl",
        pairs_per_family_stratum=4, abstain_per_family=12,
        entity_pool=val_ents, filler_id_pool=val_filler,
    )
    id_rows = _generate_split(
        seed=2002, pack_name="TRAIN_PACK", split_tag="id",
        pairs_per_family_stratum=4, abstain_per_family=12,
        entity_pool=id_ents, filler_id_pool=id_filler,
    )
    ood_rows = _generate_split(
        seed=3003, pack_name="OOD_PACK", split_tag="od",
        pairs_per_family_stratum=4, abstain_per_family=12,
        entity_pool=ood_ents, filler_id_pool=ood_filler,
    )
    return {
        "train_sft": train_rows,
        "val_sft": val_rows,
        "eval_id": id_rows,
        "eval_ood_templates": ood_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/ceam_v12"))
    parser.add_argument("--save-hf-dataset", type=Path, default=None, help="Optional output path for Halo SFT DatasetDict (e.g. ./data/hf_dataset).")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--adversarial-check", action="store_true")
    args = parser.parse_args()

    splits = build_dataset()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.out_dir / f"{name}.jsonl", rows)

    if args.save_hf_dataset is not None:
        from datasets import Dataset, DatasetDict
        dd = DatasetDict({
            "train": Dataset.from_list([{"messages": r["messages"], "reasoning_effort": r["reasoning_effort"]} for r in splits["train_sft"]]),
            "validation": Dataset.from_list([{"messages": r["messages"], "reasoning_effort": r["reasoning_effort"]} for r in splits["val_sft"]]),
        })
        dd.save_to_disk(str(args.save_hf_dataset))

    manifest: dict[str, Any] = {
        "benchmark": "ceam_v12",
        "splits": {
            name: hashlib.sha256((args.out_dir / f"{name}.jsonl").read_bytes()).hexdigest()[:16]
            for name in splits
        },
    }
    if args.selftest or args.adversarial_check:
        manifest["selftest_stats"] = run_selftest(splits, run_adv=args.adversarial_check)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
