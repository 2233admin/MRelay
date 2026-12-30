"""Nobody's keys in the source: the repository is public and the package goes to everyone."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "mrelay"
NAMED = re.compile(
    r"""(?i)(secret|api_?key|aes_key\w*|hmac\w*|password|private_?key)["']?\s*[:=]\s*["']([A-Za-z0-9+/=_-]{24,})["']"""
)
KNOWN = re.compile(
    r"sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)


def test_no_keys_in_the_source():
    found = []
    for path in SRC.rglob("*"):
        if path.suffix not in {".py", ".json", ".toml", ".yaml", ".yml", ".md", ".txt"} or not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if NAMED.search(line) or KNOWN.search(line):
                found.append(f"{path.relative_to(SRC)}:{number}")  # the place only, never the key
    assert not found, f"密钥写进了源码，挪到仓库外的文件里，再从那里读：{found}"
