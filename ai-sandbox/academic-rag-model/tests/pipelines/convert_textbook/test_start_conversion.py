"""start_conversion.sh must hand input names with spaces to Python as one argument.

The script %q-escapes every input name, so the retry loop has to re-parse those
escapes (eval). A bare `$REQUOTED_INPUTS` expansion splits `my\\ book.pdf` at the
space and keeps the backslash.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "pipelines" / "convert_textbook" / "start_conversion.sh"


def test_requoted_inputs_are_only_expanded_through_eval():
    text = SCRIPT.read_text(encoding="utf-8")
    uses = [ln for ln in text.splitlines() if "$REQUOTED_INPUTS" in ln and not ln.lstrip().startswith("#")]
    assert uses, "script no longer references REQUOTED_INPUTS"
    for ln in uses:
        assert ln.lstrip().startswith("eval "), ln


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_eval_construct_keeps_names_with_spaces_whole():
    # The script goes in on stdin: passing it with `-c` loses its inner quotes in
    # Windows' command-line quoting.
    probe = (
        'Q=$(printf "%q " "gs://b/my book.pdf" "gs://b/plain.pdf")\n'
        'show(){ for a in "$@"; do echo "[$a]"; done; }\n'
        'eval "show $Q"\n'
    )
    # Bytes in and out: text mode would turn the script's newlines into CRLF on Windows.
    done = subprocess.run(["bash", "-s"], input=probe.encode(), capture_output=True, check=True)
    assert done.stdout.decode().splitlines()[:2] == ["[gs://b/my book.pdf]", "[gs://b/plain.pdf]"]
