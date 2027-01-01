"""scripts/next_version.sh decides what the release workflow publishes."""
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "next_version.sh"


@pytest.mark.parametrize("commits, tag", [
    ([], ""),
    (["docs: a", "ci: b", "chore(deps): c", "refactor(ui): d"], ""),
    (["docs: a", "fix(proxy): b"], "v1.4.10"),
    (["Tidy the start script"], "v1.4.10"),
    (["fix: a", "feat(prompt bank): b", "docs: c"], "v1.5.0"),
    (["feat: a", "fix(api)!: b"], "v2.0.0"),
    (["fix: a\n\nBREAKING CHANGE: config moved"], "v2.0.0"),
])
def test_next_version(tmp_path, commits, tag):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       check=True, capture_output=True)

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "feat!: before the last release")
    git("tag", "v1.4.9")
    for message in commits:
        git("commit", "-q", "--allow-empty", "-m", message)
    r = subprocess.run([str(SCRIPT)], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert r.stdout.strip() == tag
