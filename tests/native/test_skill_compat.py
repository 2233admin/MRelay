# SPDX-License-Identifier: GPL-3.0-only
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.skills.compat import expand_body
from MRelay.skills.invocation import parse_explicit_skill_invocation
from MRelay.skills.parser import parse_skill_file, SkillParseError


class SkillFormat(unittest.TestCase):
    def read(self, fields, body="Review selection"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "review" / "SKILL.md"
        path.parent.mkdir()
        path.write_text(f"---\n{fields}\n---\n{body}", encoding="utf-8-sig")
        return parse_skill_file(path)

    def test_lists(self):
        for tools in ("Read Bash(git diff *)", "Read, Bash(git diff *)",
                      "[Read, 'Bash(git diff *)']", "\n  - Read\n  - Bash(git diff *)"):
            skill = self.read("allowed-tools: " + tools)
            self.assertEqual(skill.allowed_tools, ("Read", "Bash(git diff *)"))
            self.assertEqual(skill.name, "review")
            self.assertEqual(skill.description, "Review selection")

    def test_controls(self):
        skill = self.read("user-invocable: false")
        registry = SimpleNamespace(resolve=lambda name: skill)
        self.assertIsNone(parse_explicit_skill_invocation("/review", registry))
        skill = self.read("disable-model-invocation: true")
        self.assertTrue(parse_explicit_skill_invocation("/review", registry))
        with self.assertRaises(SkillParseError):
            self.read("disable-model-invocation: maybe")

    def test_args_are_data(self):
        skill = self.read("description: QC", "$0|$ARGUMENTS[1]|$2|$ARGUMENTS|${CLAUDE_SKILL_DIR}")
        args = '"first part" $0'
        self.assertEqual(expand_body(skill, args), f"first part|$0||{args}|{skill.root}")


if __name__ == "__main__":
    unittest.main()
