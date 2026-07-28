"""
Phase 2 — autonomous round-trip benchmark for the Telugu Speech AI pipeline.

Known English → Sarvam Translate (reference Telugu) → Sarvam TTS (Telugu audio)
→ scored through BOTH our NeMo pipeline and Sarvam STT.

See CLAUDE.md and the plan for the full design. Entry point: ``python -m benchmark.run``.
"""

__all__ = ["config", "dataset", "sarvam", "metrics", "judge", "pipeline", "report"]
