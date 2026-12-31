import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from mrelay.agent import logic, proposals
from mrelay.agent import ops as _agent_ops  # noqa: F401
from mrelay.agent import runtime as runtime_mod
from mrelay.agent.runtime import Runtime
from mrelay.agent.skills import actions, content
from mrelay.agent.skills import logic as skill_logic
from mrelay.agent.skills import ops as _skill_ops  # noqa: F401
from mrelay.automation import logic as auto
from mrelay.conversation import logic as convo
from mrelay.conversation import ops as _conv_ops
from mrelay.core import audit, egress, procenv
from mrelay.core.ops import REGISTRY, Operation, Param, Result
from mrelay.scheduling import logic as sched
from mrelay.scheduling import ops as _sched_ops  # noqa: F401

BUNDLED = {
    "scene-health-check",
    "uv-and-texture-baking",
    "animation-keyframes",
    "material-authoring",
    "mesh-editing",
    "mrelay-3d-rsi-modeling",
    "node-graph-editing",
    "procedural-assets",
    "product-rendering",
    "render-troubleshooting",
    "scene-replication",
    "ai-studio-asset-loader",
    "blender-scripting-guidelines",
    "character-assets",
    "character-modeling",
    "hair-modeling",
    "hair-four-view",
    "addon-development",
    "computer-use",
    "lighting-setup",
    "create-agent-content",
    "create-role",
    "create-command-set",
    "create-workflow",
    "create-team",
    "scene-layout",
    "lookdev-turntable",
    "shot-breakdown",
    "toon-rendering",
    "model-reveal",
    "delivery-check",
}
ECHO = []
for _id, _run in (("test.echo", lambda c, v: ECHO.append(v["n"]) or Result(True, "echoed")),):
    if _id not in {op.id for op in REGISTRY.all()}:
        REGISTRY.add(
            Operation(
                id=_id,
                label=_id,
                description="echo",
                params=(Param("n", "int", "n", required=True, min=0, max=9),),
                run=_run,
            )
        )


class FakeLLM(BaseHTTPRequestHandler):
    plan_steps: ClassVar[list] = [{"op": "test.echo", "params": {"n": 2}}]

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._send({"data": [{"id": "local"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "response_format" in body:
            content_text = json.dumps({"steps": FakeLLM.plan_steps}, ensure_ascii=False)
        else:
            content_text = "回复：" + body["messages"][-1]["content"][-6:]
        self._send({"choices": [{"message": {"content": content_text}}]})

    def _send(self, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def env(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    port = server.server_address[1]
    runtime = Runtime(
        project_root=tmp_path,
        egress=egress.Policy(
            loopback_ports=frozenset({port}), log_path=tmp_path / ".mrelay" / "egress.jsonl"
        ),
        processes=procenv.Policy(log_path=tmp_path / ".mrelay" / "procs.jsonl"),
        llm_port=port,
    )
    runtime_mod.set_runtime(runtime)
    yield runtime
    runtime_mod.set_runtime(None)
    server.shutdown()
    server.server_close()


def run(op, raw, rt, actor="human"):
    return REGISTRY.invoke(op, raw, None, actor=actor, log_path=rt.log_path, project_root=rt.project_root)


def test_skill_actions_cover_every_bundled_skill():
    assert set(actions.ACTIONS) | set(actions.DROPPED) == BUNDLED
    assert not set(actions.ACTIONS) & set(actions.DROPPED)


def test_draft_plan_from_model_then_view(env):
    result = run("plan.draft", {"brief": "做一个测试", "team": False, "demo": False}, env)
    assert result.ok, result.message
    assert result.outputs["state"] == "proposed"
    assert (
        result.outputs["steps"][0]["op"] == "test.echo" and result.outputs["steps"][0]["status"] == "pending"
    )
    assert [v["plan_id"] for v in logic.views(audit.read(env.log_path))] == [result.outputs["plan_id"]]


def test_plan_with_unregistered_step_is_refused(env):
    FakeLLM.plan_steps = [{"op": "project.set_root", "params": {"root": "/tmp"}}]
    try:
        assert not run("plan.draft", {"brief": "x", "team": False, "demo": False}, env).ok
    finally:
        FakeLLM.plan_steps = [{"op": "test.echo", "params": {"n": 2}}]


def test_plan_view_after_approve_and_run(env):
    plan_id = run(
        "plan.propose",
        {"title": "t", "steps_json": json.dumps([{"op": "test.echo", "params": {"n": 4}}])},
        env,
        actor="agent",
    ).outputs["plan_id"]
    approved = run("plan.approve", {"plan_id": plan_id}, env)
    assert approved.outputs["state"] == "approved" and approved.outputs["steps"][0]["status"] == "next"
    done = run("plan.run_next", {"plan_id": plan_id}, env, actor="agent")
    assert done.ok and done.outputs["state"] == "done" and done.outputs["steps"][0]["status"] == "done"
    assert ECHO[-1] == 4


def test_revise_marks_old_plan(env):
    old = run(
        "plan.propose",
        {"title": "a", "steps_json": json.dumps([{"op": "test.echo", "params": {"n": 1}}])},
        env,
        actor="agent",
    ).outputs["plan_id"]
    result = run("plan.revise", {"plan_id": old, "note": "b"}, env)
    assert result.ok and result.outputs["old_plan_id"] == old and result.outputs["plan_id"] != old
    assert result.outputs["state"] == "proposed"
    assert logic.derive(audit.read(env.log_path))[old].status == "revised"


def test_conversation_send_persist_search_fork_draft(env):
    created = run("conversation.new", {}, env)
    cid = created.outputs["session"]
    answer = run("conversation.send", {"text": "你好世界", "scene_info": False, "reference": ""}, env)
    assert answer.ok and answer.outputs["session"] == cid
    _conv_ops._live[cid].thread.join(timeout=20)
    assert _conv_ops.progress(cid)["busy"] is False and _conv_ops.progress(cid)["error"] == ""
    record = convo.load(env.project_root, cid)
    assert record["turns"][0]["answer"].startswith("回复")
    assert len(record["turns"]) == 1 and record["session"]
    found = run("conversation.search", {"keyword": "你好"}, env, actor="agent")
    assert found.outputs["count"] == 1 and [row["id"] for row in json.loads(found.outputs["results"])] == [
        cid
    ]
    assert [row["id"] for row in convo.list_sessions(env.project_root)] == [cid]
    assert "你好世界" in run("conversation.draft", {}, env).outputs["draft"]
    fork = convo.fork(env.project_root, cid)
    assert fork["forked_from"] == cid and fork["turns"] == record["turns"] and fork["session"] == ""


def _settle(cid):
    chat = _conv_ops._live.get(cid)
    if chat is not None and chat.thread is not None:
        chat.thread.join(timeout=20)


def test_conversation_turn_edits_queue_and_metadata(env):
    cid = run("conversation.new", {}, env).outputs["session"]
    for text in ("第一问", "第二问"):
        assert run("conversation.send", {"text": text, "scene_info": False, "reference": ""}, env).ok
        _settle(cid)
    turns = convo.load(env.project_root, cid)["turns"]
    assert [t["question"] for t in turns] == ["第一问", "第二问"]

    assert run("conversation.regenerate", {"index": 1}, env).ok
    _settle(cid)
    assert [t["question"] for t in convo.load(env.project_root, cid)["turns"]] == ["第一问", "第二问"]

    assert run("conversation.edit_resend", {"index": 0, "text": "改过的"}, env).ok
    _settle(cid)
    # Editing turn 0 drops everything after it, so only the edited question remains.
    assert [t["question"] for t in convo.load(env.project_root, cid)["turns"]] == ["改过的"]
    assert not run("conversation.regenerate", {"index": 9}, env).ok

    assert run("conversation.delete_turn", {"index": 0}, env).ok
    assert convo.load(env.project_root, cid)["turns"] == []

    chat = _conv_ops._open(env, cid)
    chat.enqueue("待撤回")
    assert run("conversation.withdraw", {}, env).outputs["text"] == "待撤回"
    assert convo.load(env.project_root, cid)["pending"] == []

    assert run("conversation.send", {"text": "归档前", "scene_info": False, "reference": ""}, env).ok
    _settle(cid)
    assert run("conversation.rename", {"title": "新标题"}, env).ok
    assert run("conversation.pin", {"pinned": True}, env).ok
    assert run("conversation.archive", {"archived": True}, env).ok
    assert convo.search(env.project_root, "") == []
    rows = convo.search(env.project_root, "", include_archived=True)
    assert rows[0]["title"] == "新标题" and rows[0]["pinned"] and rows[0]["archived"]

    assert run("conversation.set_reply", {"style": "简洁", "language": "中文", "custom": "别用表格"}, env).ok
    record = convo.load(env.project_root, cid)
    assert record["style"] == "简洁" and record["language"] == "中文"
    assert "别用表格" in convo.reply_brief(record)

    assert not run("conversation.delete", {"confirm": False}, env).ok
    assert convo.current_id(env.project_root) == cid
    assert run("conversation.delete", {"confirm": True}, env).ok
    assert convo.current_id(env.project_root) == ""
    with pytest.raises(ValueError):
        convo.load(env.project_root, cid)


def test_conversation_queue_and_record_validation(env):
    record = convo.new_record()
    queued = dict(record, pending=[])
    queued = convo.queued_messages.enqueue(queued, "待发")
    convo.save(env.project_root, queued)
    loaded = convo.load(env.project_root, queued["id"])
    assert loaded["pending"][0]["text"] == "待发"
    with pytest.raises(ValueError):
        convo.load(env.project_root, "../../etc")


def test_open_question_holds_plan_until_answered(env):
    steps = json.dumps([{"op": "test.echo", "params": {"n": 1}}])
    plan = run("plan.propose", {"title": "a", "steps_json": steps}, env, actor="agent").outputs["plan_id"]
    asked = run(
        "question.ask",
        {"text": "选哪个？", "options_json": '["A", "B"]', "plan_id": plan},
        env,
        actor="agent",
    )
    assert asked.ok
    qid = asked.outputs["question"]
    held = run("plan.approve", {"plan_id": plan}, env)
    assert not held.ok and "提问" in held.message
    assert not run("question.answer", {"question": qid, "answer": "C"}, env).ok
    assert not run("question.answer", {"question": qid, "answer": "A"}, env, actor="agent").ok
    assert run("question.answer", {"question": qid, "answer": "A"}, env).ok
    assert not run("question.skip", {"question": qid}, env).ok
    assert run("plan.approve", {"plan_id": plan}, env).ok
    export = run("plan.export_markdown", {"plan_id": plan}, env)
    body = (env.project_root / export.outputs["path"]).read_text(encoding="utf-8")
    assert export.ok and body.startswith("# a") and "test.echo" in body


def test_question_can_be_skipped_and_free_text(env):
    free = run("question.ask", {"text": "目标尺寸？"}, env, actor="agent").outputs["question"]
    assert run("question.answer", {"question": free, "answer": "2 米"}, env).ok
    skipped = run("question.ask", {"text": "颜色？", "options_json": '["红"]'}, env, actor="agent")
    assert run("question.skip", {"question": skipped.outputs["question"]}, env).ok
    assert not run(
        "question.ask", {"text": "x", "options_json": '["a","b","c","d","e"]'}, env, actor="agent"
    ).ok


def test_held_back_run_becomes_card_and_approval_runs_it(env):
    from mrelay.agent import approvals

    if "test.merge_me" not in {op.id for op in REGISTRY.all()}:
        REGISTRY.add(
            Operation(
                id="test.merge_me",
                label="合并",
                description="test",
                run=lambda ctx, v: Result(True, "merged", {"n": v["n"]}),
                params=(Param("n", "int", "n", required=True),),
                undo=False,
                effect="merges",
            )
        )

    def gated(n):
        return REGISTRY.invoke(
            "test.merge_me",
            {"n": n},
            None,
            actor="agent",
            log_path=env.log_path,
            project_root=env.project_root,
            tier="需确认",
        )

    held = gated(7)
    assert not held.ok and held.outputs.get("pending") is True
    cards = approvals.pending(audit.read(env.log_path))
    assert [c["op"] for c in cards] == ["test.merge_me"] and cards[0]["params"] == {"n": 7}
    rejected = run("approval.reject", {"ref": cards[0]["ref"]}, env)
    assert rejected.ok and approvals.pending(audit.read(env.log_path)) == []
    assert not run("approval.approve", {"ref": cards[0]["ref"]}, env).ok

    gated(8)
    card = approvals.pending(audit.read(env.log_path))[0]
    approved = run("approval.approve", {"ref": card["ref"]}, env)
    assert approved.ok and approved.outputs["n"] == 8
    assert approvals.pending(audit.read(env.log_path)) == []


def test_attachments_copy_quote_then_clear_on_send(env, tmp_path):
    cid = run("conversation.new", {}, env).outputs["session"]
    notes = tmp_path / "notes.txt"
    notes.write_text("材料正文", encoding="utf-8")
    picture = tmp_path / "shot.png"
    picture.write_bytes(b"\x89PNG")
    added = run("conversation.attach", {"source": str(notes)}, env)
    assert added.ok
    assert run("conversation.attach", {"source": str(picture)}, env).ok
    record = convo.load(env.project_root, cid)
    kinds = {item["name"]: item["kind"] for item in record["attachments"]}
    assert kinds == {"notes.txt": "text", "shot.png": "image"}
    copied = env.project_root / record["attachments"][0]["path"]
    assert copied.is_file() and copied.read_text(encoding="utf-8") == "材料正文"
    assert run("conversation.send", {"text": "看附件", "scene_info": False, "reference": ""}, env).ok
    _settle(cid)
    record = convo.load(env.project_root, cid)
    assert "材料正文" in record["turns"][0]["context"] and "shot.png" in record["turns"][0]["context"]
    assert record["attachments"] == []
    assert not run("conversation.detach", {"attachment": "nope"}, env).ok


def test_detach_removes_the_copy(env, tmp_path):
    cid = run("conversation.new", {}, env).outputs["session"]
    source = tmp_path / "data.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    run("conversation.attach", {"source": str(source)}, env)
    item = convo.load(env.project_root, cid)["attachments"][0]
    copy = env.project_root / item["path"]
    assert copy.is_file()
    assert run("conversation.detach", {"attachment": item["id"]}, env).ok
    assert not copy.exists() and convo.load(env.project_root, cid)["attachments"] == []


def test_memory_is_project_scoped_and_needs_approval(env):
    from mrelay.memory import logic as mem
    from mrelay.memory import ops as _memory_ops  # noqa: F401

    assert run("memory.add", {"content": "单位用毫米", "kind": "事实", "tags": "单位, 规范"}, env).ok
    assert not run("memory.add", {"content": "单位用毫米"}, env).ok
    proposed = run(
        "memory.propose",
        {"entries_json": json.dumps([{"content": "默认焦距 50", "kind": "偏好"}, {"content": "单位用毫米"}])},
        env,
        actor="agent",
    )
    assert proposed.ok and proposed.outputs["count"] == 1
    data = mem.load(env.project_root)
    assert len(data["entries"]) == 1 and len(data["pending"]) == 1
    assert run("memory.approve", {"entry": data["pending"][0]["id"]}, env).ok
    eid = mem.load(env.project_root)["entries"][-1]["id"]
    assert run("memory.edit", {"entry": eid, "content": "单位统一用毫米", "kind": "流程", "tags": ""}, env).ok
    block = mem.prompt_block(env.project_root)
    assert "单位统一用毫米" in block and "[流程]" in block
    assert not run("memory.reject", {"entry": "mem-missing"}, env).ok
    assert run("memory.delete", {"entry": eid}, env).ok
    exported = run("memory.export", {}, env)
    assert exported.ok and (env.project_root / exported.outputs["path"]).is_file()
    assert not run("memory.approve", {"entry": "mem-x"}, env, actor="agent").ok


def test_schedule_add_due_run_remove(env):
    ident = run(
        "scheduling.add",
        {"brief": "每日", "kind": "daily", "at": "10:05", "minutes": 60, "date": "", "day": 0},
        env,
    ).outputs["id"]
    rows = sched.tasks(env.project_root)
    assert [r["id"] for r in rows] == [ident]
    assert sched.due(rows, now=4102444800.0)
    assert [row["id"] for row in sched.list_schedules(env.project_root)] == [ident]
    assert run("scheduling.toggle", {}, env).outputs["enabled"] is False
    assert not sched.due_now(env.project_root, now=4102444800.0)
    fired = run("scheduling.run_now", {"schedule": ident}, env)
    assert fired.ok and fired.outputs["state"] == "proposed"
    assert run("scheduling.remove", {"schedule": ident}, env).ok
    assert sched.tasks(env.project_root) == []


def test_skill_catalogue_and_chat_fill(env):
    rows = skill_logic.list_skills(env.project_root)
    assert {r["key"] for r in rows} == BUNDLED
    assert {r["action"] for r in rows if r["key"] == "mesh-editing"} == {"geometry.add_modifier"}
    text = run("skills.fill_chat", {"skill": "scene-health-check"}, env).outputs["text"]
    assert text


def test_save_content_checks_kind(env):
    doc = {"kind": "role", "id": "light", "name": "灯光", "mission": "核对曝光"}
    assert not run("skills.save_content", {"skill": "create-team", "document_json": json.dumps(doc)}, env).ok
    assert run("skills.save_content", {"skill": "create-role", "document_json": json.dumps(doc)}, env).ok
    assert len(list(content.catalog(env.project_root))) == 1


def test_replay_index_rules(env):
    folder = auto.replay_folder(env.project_root, "a" * 32)
    with pytest.raises(ValueError, match="no replay"):
        auto.frames(folder)
    folder.mkdir(parents=True)
    (folder / "frames.json").write_text(
        json.dumps([{"scene": "S", "role": "开始", "file": "0000.blend"}]), encoding="utf-8"
    )
    assert auto.frames(folder)[0]["file"] == "0000.blend"
    (folder / "frames.json").write_text(
        json.dumps([{"scene": "S", "role": "x", "file": "../x"}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invalid snapshot"):
        auto.frames(folder)


def test_proposal_read_and_apply(env):
    folder = env.project_root / ".mrelay" / "proposals"
    folder.mkdir(parents=True)
    name = "20260101-000000-000000-" + "b" * 32 + ".json"
    (folder / name).write_text(json.dumps({"op": "test.echo", "params": {"n": 5}}), encoding="utf-8")
    assert proposals.names(env.project_root) == [name]
    assert proposals.read(env.project_root, name)["op"] == "test.echo"
    with pytest.raises(ValueError):
        proposals.read(env.project_root, "../secret.json")
    read = run("mcp.read_proposal", {}, env)
    assert read.outputs["proposal"] == name and read.outputs["op"] == "test.echo"
    applied = run("mcp.apply_proposal", {"proposal": name}, env)
    assert applied.ok and applied.outputs["state"] == "proposed"
    assert (folder / (name[:-5] + ".applied")).is_file()
