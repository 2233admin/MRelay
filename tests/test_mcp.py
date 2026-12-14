# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the stdio transport using only a disposable project."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SERVER = Path(__file__).resolve().parents[1] / "mrelay_mcp.py"


class MCP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "reports").mkdir()
        self.report = self.root / "reports" / "20261214-115509-654321.json"
        self.report.write_text(json.dumps(dict(scene="样板间", camera="PRIVATE", missing=["PRIVATE"],
            issues={"negative_scale":["A"]}, objects=[
                dict(name="A", type="MESH", faces=12, file="PRIVATE"),
                dict(name="灯", type="LIGHT"), dict(name="/PRIVATE", type="MESH")])), encoding="utf8")
        job = self.root / "jobs" / ("a"*16) / "job.json"
        job.parent.mkdir(parents=True)
        job.write_text(json.dumps(dict(created="2026-12-14T01:30:05+00:00", kind="asset", status="done",
            prompt="PRIVATE", error="PRIVATE", result="PRIVATE", source="PRIVATE")),encoding="utf8")
        self.plan = dict(scene="样板间",action="GROUND",objects=["A"])

    def run_calls(self, calls):
        requests = [("initialize", dict(protocolVersion="2025-11-25",capabilities={},
                     clientInfo={"name":"unit","version":"1"})),
                    ("notifications/initialized",{}), ("tools/list",{})]
        requests += [("tools/call",dict(name=n,arguments=a)) for n,a in calls]
        messages = []
        for i,(method,params) in enumerate(requests):
            rec = dict(jsonrpc="2.0",method=method,params=params)
            if i!=1:
                rec["id"]=i
            messages.append(json.dumps(rec))
        out = subprocess.run([sys.executable, str(SERVER),"--root",str(self.root)],
            input="\n".join(messages)+"\n", capture_output=True, encoding="utf8",timeout=10,check=True)
        self.assertNotIn("PRIVATE",out.stdout)
        rows = [json.loads(line) for line in out.stdout.splitlines()]
        self.assertEqual([r["id"] for r in rows],[0, *range(2,len(requests))])
        self.assertEqual(rows[0]["result"]["protocolVersion"],"2025-11-25")
        self.assertEqual({t["name"] for t in rows[1]["result"]["tools"]},
                         {"scene_report","job_summary","propose_scene_action"})
        return [r["result"] for r in rows[2:]]

    def test_stdio(self):
        replies = self.run_calls([("scene_report",{}), ("job_summary",{}),
                                  ("propose_scene_action",self.plan), ("propose_scene_action",self.plan)])
        self.assertFalse(any(r["isError"] for r in replies))
        report, jobs, first, second = [json.loads(r["content"][0]["text"]) for r in replies]
        self.assertEqual(report["hidden"],1)
        self.assertEqual(report["objects"][0]["issues"],["negative_scale"])
        self.assertEqual(jobs["jobs"][0]["status"],"done")
        self.assertNotEqual(first["proposal"], second["proposal"])
        self.assertEqual(json.loads((self.root/first["proposal"]).read_text(encoding="utf8")), self.plan)
        self.assertTrue(first["pending"])

    def test_rejected(self):
        bad = [{"scene":"其他"},{"objects":[]},{"objects":["A","A"]},{"objects":["灯"]},
               {"objects":["B"]},{"objects":["../x"]},{"action":"EXEC"},{"path":"../out"}]
        replies = self.run_calls([("propose_scene_action",dict(self.plan,**change)) for change in bad]+[
            ("scene_report",{"root":".."}),("job_summary",{"limit":999}),("shell",{})])
        self.assertTrue(all(r["isError"] for r in replies))
        self.assertFalse((self.root/"proposals").exists())

    def test_link(self):
        external = self.root / "outside"
        external.mkdir()
        try:
            (self.root/"proposals").symlink_to(external,target_is_directory=True)
        except OSError:
            if sys.platform != "win32":
                self.skipTest("directory links unavailable")
            import _winapi
            _winapi.CreateJunction(str(external),str(self.root/"proposals"))
        self.assertTrue(self.run_calls([("propose_scene_action",self.plan)])[0]["isError"])
        self.assertFalse(list(external.iterdir()))


if __name__=="__main__":
    unittest.main()
