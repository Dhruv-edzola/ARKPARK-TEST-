"""Enforce that the offline suite stays fast by staying free of heavy imports.

The offline suite exists to run in well under a second so it can be used as a tight
feedback loop. torch alone costs a couple of seconds and several hundred MB, and
transformers pulls torch in with it. Once one module imports either at the top level
— or a helper imports torch merely to *ask about* CUDA — the whole suite slows down
and the loop stops being useful.

This test is the guard. It was added after exactly that regression: a resource-
measurement helper imported torch on every call to read CUDA memory, which put torch
into every test run. If this fails, find the module that imported it and make the
import lazy or conditional rather than deleting this test.
"""

import subprocess
import sys
from pathlib import Path

# The model frameworks and data-loading stacks, chosen by measured import cost on
# this machine rather than by reputation:
#   transformers 2.12s · torch 1.37s · datasets 0.89s
# versus the legitimate test dependencies, which stay allowed:
#   soundfile 0.10s · scipy 0.09s · numpy 0.07s
# The audio tests genuinely need soundfile and scipy; blocking those would mean not
# testing the augmentation transforms at all, which is a worse trade than 0.2s.
HEAVY = ("torch", "torchaudio", "transformers", "nemo", "openai", "datasets",
         "librosa")

BACKEND = Path(__file__).resolve().parents[2]


_MARKER = "__HEAVY__:"


def _imports_after(statement: str) -> set[str]:
    """Run a statement in a clean interpreter, return which heavy modules loaded.

    The result is printed behind a sentinel because the statement may itself be a
    pytest run whose progress output would otherwise be parsed as module names.
    """
    code = (
        "import sys\n"
        f"{statement}\n"
        f"print('{_MARKER}' + ','.join(m for m in {HEAVY!r} if m in sys.modules))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(BACKEND),
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert proc.returncode == 0, (
        f"subprocess failed (rc={proc.returncode}):\n"
        f"{(proc.stdout or '')[-1500:]}\n{(proc.stderr or '')[-1500:]}"
    )
    line = next((l for l in (proc.stdout or "").splitlines()
                 if l.startswith(_MARKER)), None)
    assert line is not None, f"no marker in output:\n{(proc.stdout or '')[-1500:]}"
    return {m for m in line[len(_MARKER):].strip().split(",") if m}


def test_importing_the_package_is_light():
    """Importing benchmark modules must not pull in a model framework.

    Deliberately imports every analysis module by name rather than globbing, so a
    newly added module has to be added here consciously.
    """
    leaked = _imports_after(
        "import importlib\n"
        "for m in ('config','dataset','metrics','rubric','report','confidence',"
        "'sysmetrics','sarvam','runtime','judge','pipeline','asr','sravaani',"
        "'indictrans2','tts'):\n"
        "    importlib.import_module('benchmark.' + m)\n"
    )
    assert not leaked, f"heavy modules imported at module scope: {sorted(leaked)}"


def test_the_offline_test_suite_is_light():
    """The whole point: running the suite must not load torch.

    Ignores this file in the inner run — otherwise pytest would spawn pytest which
    would spawn pytest, forever.
    """
    leaked = _imports_after(
        "import pytest\n"
        "rc = pytest.main(['-q','--no-header','-p','no:cacheprovider',"
        "'--ignore=benchmark/tests/test_no_heavy_imports.py','benchmark/tests'])\n"
        "assert rc == 0, f'offline suite failed with rc={rc}'"
    )
    assert not leaked, (
        f"the offline suite imported {sorted(leaked)}. Find the module that did it "
        "and make the import lazy — do not delete this test."
    )
