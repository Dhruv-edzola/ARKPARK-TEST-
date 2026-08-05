"""
Evaluation provenance — what was measured, what was not, and why.

The report must never present a placeholder as a measurement. That is a mechanism here,
not a disclaimer: every (model × language × track) cell gets an explicit status, the
document opens with the resulting matrix before any results, and `paper.py` routes every
metric through a gate that prints "Not run" instead of a number when the status is not
MEASURED.

Three statuses, and the distinction between the last two matters:

    MEASURED        rows exist on disk; carries n and the run id
    NOT_RUN         implemented and valid, but not executed — with the reason
    NOT_APPLICABLE  the model does not support that language, so there is nothing to run

Conflating those two would be misleading in opposite directions. "Assamese ×
Vaani-FastConformer-Odia" is not a gap in the evaluation — no such checkpoint exists.
"Odia × SraVaani with no HF_TOKEN" is a gap, and the reader needs to know it is one.

Pure functions over result rows and config. No I/O beyond what the caller passes in.
"""

from . import config

MEASURED = "MEASURED"
NOT_RUN = "NOT_RUN"
NOT_APPLICABLE = "NOT_APPLICABLE"

# Ordered worst-to-best for summarising a set of cells.
_RANK = {NOT_APPLICABLE: 0, NOT_RUN: 1, MEASURED: 2}

STATUS_LABEL = {
    MEASURED: "Measured",
    NOT_RUN: "Not run",
    NOT_APPLICABLE: "Not applicable",
}

TRACKS = {
    "A": "Controlled (synthetic)",
    "B": "Real (field recordings)",
}


def _reason_not_run(model_key: str, track: str) -> str:
    """Why a valid combination has no data. Specific beats generic."""
    subject = config.SUBJECT_MODELS.get(model_key) or {}
    needs = []
    if subject.get("gated"):
        needs.append(f"{subject['repo']} is gated")
    if track == "A":
        needs.append("Track A synthesis needs ai4bharat/IndicF5 (gated)")
    else:
        needs.append(f"Track B needs {config.REAL_DATA_REPO} (gated)")

    if not config.has_hf_token():
        return ("Not executed: HF_TOKEN is not set, and "
                + "; ".join(needs) + ".")
    return "Not executed in this run."


def build(rows: list[dict], model_keys: list[str] | None = None,
          langs: list[str] | None = None, tracks: tuple[str, ...] = ("A", "B"),
          run_id: str | None = None) -> dict:
    """Build the coverage matrix from the rows actually present.

    ``rows`` is every result row on disk for this run, across all tracks and languages.
    Cells with no rows are NOT_RUN unless the model cannot serve the language at all.
    """
    model_keys = model_keys or list(config.SUBJECT_KEYS)
    langs = langs or list(config.DEFAULT_LANGUAGES)

    # Index measured rows by (model, language, track).
    counts: dict[tuple, int] = {}
    errors: dict[tuple, int] = {}
    for r in rows:
        lang, track = r.get("language"), r.get("track")
        if lang is None or track is None:
            continue
        if "error" in r:
            for key in (r.get("models") or {}) or model_keys:
                base = key.split(":")[0]
                errors[(base, lang, track)] = errors.get((base, lang, track), 0) + 1
            continue
        for key in (r.get("models") or {}):
            base = key.split(":")[0]          # "model:decoder" → "model"
            counts[(base, lang, track)] = counts.get((base, lang, track), 0) + 1

    cells: dict[str, dict] = {}
    for mk in model_keys:
        supported = config.model_cfg(mk)["languages"]
        for lang in langs:
            for track in tracks:
                cell_id = f"{mk}|{lang}|{track}"
                if lang not in supported:
                    cells[cell_id] = {
                        "model": mk, "language": lang, "track": track,
                        "status": NOT_APPLICABLE, "n": 0, "errors": 0,
                        "reason": (
                            f"{config.model_cfg(mk)['label']} is not published for "
                            f"{config.lang_name(lang)}."
                        ),
                    }
                    continue
                n = counts.get((mk, lang, track), 0)
                cells[cell_id] = {
                    "model": mk, "language": lang, "track": track,
                    "status": MEASURED if n else NOT_RUN,
                    "n": n,
                    "errors": errors.get((mk, lang, track), 0),
                    "reason": "" if n else _reason_not_run(mk, track),
                    "run_id": run_id if n else None,
                }

    measured = [c for c in cells.values() if c["status"] == MEASURED]
    not_run = [c for c in cells.values() if c["status"] == NOT_RUN]
    n_a = [c for c in cells.values() if c["status"] == NOT_APPLICABLE]

    return {
        "run_id": run_id,
        "models": model_keys,
        "languages": langs,
        "tracks": list(tracks),
        "cells": cells,
        "counts": {MEASURED: len(measured), NOT_RUN: len(not_run),
                   NOT_APPLICABLE: len(n_a)},
        "utterances_measured": sum(c["n"] for c in measured),
        "any_measured": bool(measured),
        "fully_measured": not not_run,
        "hf_token_present": config.has_hf_token(),
        "headline": _headline(measured, not_run, n_a),
    }


def _headline(measured, not_run, n_a) -> str:
    """One sentence for the title block and running head."""
    if not measured and not_run:
        return ("FRAMEWORK ONLY — no benchmark has been executed. Every figure in this "
                "document is marked Not run.")
    if not_run:
        return (f"PARTIAL — {len(measured)} of {len(measured) + len(not_run)} valid "
                f"model/language/track combinations were measured.")
    return (f"COMPLETE — all {len(measured)} valid model/language/track combinations "
            f"were measured.")


# ── queries the report uses ──────────────────────────────────────────────────
def status_of(prov: dict, model_key: str, lang: str | None = None,
              track: str | None = None) -> str:
    """Best status across the cells matching the given filters.

    "Best" because a model measured on one language should not be reported as unmeasured
    overall — the per-language tables show where the data actually is.
    """
    best = None
    for c in prov["cells"].values():
        if c["model"] != model_key:
            continue
        if lang is not None and c["language"] != lang:
            continue
        if track is not None and c["track"] != track:
            continue
        if best is None or _RANK[c["status"]] > _RANK[best]:
            best = c["status"]
    return best or NOT_RUN


def is_measured(prov: dict, model_key: str, lang: str | None = None,
                track: str | None = None) -> bool:
    return status_of(prov, model_key, lang, track) == MEASURED


def measured_models(prov: dict) -> list[str]:
    """Models with at least one measured cell, in report order."""
    return [m for m in prov["models"] if is_measured(prov, m)]


def unmeasured_models(prov: dict) -> list[str]:
    return [m for m in prov["models"] if not is_measured(prov, m)]


def matrix_rows(prov: dict) -> list[dict]:
    """Rows for the Evaluation Status table: one per model × language, both tracks."""
    out = []
    for mk in prov["models"]:
        for lang in prov["languages"]:
            cells = {t: prov["cells"][f"{mk}|{lang}|{t}"] for t in prov["tracks"]}
            out.append({
                "model": mk,
                "model_label": config.model_cfg(mk)["label"],
                "language": lang,
                "language_label": config.lang_name(lang),
                "tracks": cells,
            })
    return out


def blocking_reasons(prov: dict) -> list[str]:
    """Distinct reasons, so the status section states each once rather than per cell."""
    seen: list[str] = []
    for c in prov["cells"].values():
        if c["status"] == NOT_RUN and c["reason"] and c["reason"] not in seen:
            seen.append(c["reason"])
    return seen
