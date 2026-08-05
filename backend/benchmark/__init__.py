"""
Engineering evaluation harness for ARTPARK's ASR models.

Subjects: SraVaani 1.0 (multilingual), Vaani-FastConformer-Odia and
whisper-large-v3-vaani-odia, evaluated for Odia and Assamese across two tracks —
controlled synthetic speech and real transcribed field recordings.
→ scored through BOTH our NeMo pipeline and Sarvam STT.

See CLAUDE.md and the plan for the full design. Entry point: ``python -m benchmark.run``.
"""

__all__ = ["config", "dataset", "sarvam", "metrics", "judge", "pipeline", "report"]
