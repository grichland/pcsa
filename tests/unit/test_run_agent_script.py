"""scripts/run_agent.ps1 opens the phone mirror view-only and closes its own earlier mirrors, nothing else (8 Dec
2026: two control-enabled "pcsa phone" windows were alive while choices pcsa never tapped were played)."""

from __future__ import annotations

import re

from pcsa.common import paths

SCRIPT = (paths.repo_root() / "scripts" / "run_agent.ps1").read_text(encoding="utf-8")


def test_the_mirror_cannot_send_input() -> None:
    arguments = re.search(r"\$mirrorArguments = @\((.*)\)", SCRIPT)
    assert arguments is not None and '"--no-control"' in arguments[1] and '"--window-title"' in arguments[1]


def test_only_this_scripts_own_mirrors_are_closed() -> None:
    title = re.search(r'\$MirrorTitle = "([^"]+)"', SCRIPT)
    pattern = re.search(r"\$mirrorPattern = '([^']*)' \+ \[regex\]::Escape\(\$MirrorTitle\) \+ '([^']*)'", SCRIPT)
    assert title is not None and pattern is not None
    own = re.compile(pattern[1] + re.escape(title[1]) + pattern[2])
    assert own.search('"C:\\tools\\scrcpy.exe" --serial ZT422BDGSW --window-title "pcsa phone" --no-audio')
    assert not own.search('scrcpy.exe --serial ZT422BDGSW --window-title "my phone"')
    assert not own.search("scrcpy.exe --serial ZT422BDGSW --no-audio")
    closing = SCRIPT[SCRIPT.index("$mirrors = ") : SCRIPT.index("if ($Mirror) {")]
    assert "Name = 'scrcpy.exe'" in closing and "$_.CommandLine -match $mirrorPattern" in closing
    assert closing.count("Stop-Process") == 1 and "Stop-Process -Id $p.ProcessId" in closing
    assert closing.index("$mirrors = ") < closing.index("Stop-Process")
    assert SCRIPT.index("Stop-Process -Id $p.ProcessId -Force", SCRIPT.index("$mirrors = ")) < SCRIPT.index(
        "Start-Process -FilePath $Scrcpy"
    )  # the earlier window goes before the new one opens: never two
