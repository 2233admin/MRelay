# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import json
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "turn_catalog", Path(__file__).resolve().parents[2] / "src/mrelay/infheart/native/mcp/turn_catalog.py")
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class TurnCatalogTests(unittest.TestCase):
    def setUp(self):
        self.turn = catalog.TurnCatalog()
        names = catalog.members(catalog.GROUPS) - {"web_fetch"}
        self.tools = [{"type": "function", "function": {"name": name, "description": "original"}}
                      for name in sorted(names)]

    def visible(self, text):
        tools = self.turn.filter(self.tools, catalog.select(text))
        return {t["function"]["name"]: t["function"]["description"] for t in tools}

    def test_pipeline_gate(self):
        for prompt in ("检查角色网格", "/mesh-workflow Body", "asset review"):
            self.assertIn("mrelay_pipeline_gate", self.visible(prompt))

    def test_modeling_step(self):
        self.assertIn("mrelay_model_step", self.visible("/mesh-workflow Body"))
        self.assertNotIn("mrelay_model_step", self.visible("当前选区制作计划 Rust 批量复核，不建模，不用脚本"))

    def test_review(self):
        names = self.visible("当前选区制作计划 Rust 批量复核，不建模，不用脚本")
        self.assertTrue({"mrelay_production", "mrelay_rust", "verify_scene_contract"} <= names.keys())
        self.assertFalse({"get_objects_summary", "get_clean_view3d_as_image", "run_python",
                          "web_search", "prepare_forma_model"} & names.keys())
        self.assertNotEqual(names["skill_load"], "original")
        self.assertTrue(all(t["function"]["description"] == "original" for t in self.tools))

    def test_discovery_is_transient_and_permission_filtered(self):
        self.assertNotIn("web_search", self.visible("搜索技能"))
        result = self.turn.discover(json.dumps({"query": "web"}))
        self.assertEqual(json.loads(result)["available_next_round"], ["web_search"])
        self.assertIn("web_search", self.visible("搜索技能"))
        self.assertNotIn("web_fetch", self.visible("联网"))
        self.turn = catalog.TurnCatalog()
        self.assertNotIn("web_search", self.visible("搜索技能"))

    def test_specific_requests(self):
        self.assertIn("web_search", self.visible("搜索网页"))
        self.assertIn("edit_scene_settings", self.visible("修改帧率"))
        self.assertIn("render_thumbnail_to_path", self.visible("生成缩略图"))
        self.assertIn("run_python", self.visible("当前选区制作计划 Rust 复核，使用 run_python"))
        self.assertIn("prepare_forma_model", self.visible("建模并检查场景"))


if __name__ == "__main__":
    unittest.main()
