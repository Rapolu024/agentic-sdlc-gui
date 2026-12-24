from pathlib import Path
import subprocess
import sys
import pytest
from sdlc.models import Artifact, Checklist, Review, Project
from sdlc.policy import read_project, export_candidate, safe_relative, validate_artifact
from sdlc.providers import ClaudeCode, Ollama
from sdlc.engine import Engine, decide, initial
from sdlc.store import Store
from sdlc.stages import STAGES

class Mock:
    """Deterministic workflow fixture. Approval is simulated, never evidence of quality."""
    def generate(self, task, payload, schema):
        source = payload["sources"][-1]["id"] if payload["stage"] == "context" else payload["sources"][0]["id"]
        stage = payload["stage"]
        item = dict(id=stage + "-1", detail="Mock " + stage, acceptance="Fixture only", evidence=[source])
        if schema is Checklist:
            return Checklist(checks=[item])
        if schema is Artifact:
            files = []
            if stage == "development":
                files = [{"path": "app.py", "content": "def ready():\n    return True\n"}]
            elif stage == "testing":
                files = [{"path":"tests/test_app.py","content":"import unittest\nfrom app import ready\nclass TestApp(unittest.TestCase):\n    def test_ready(self):\n        self.assertTrue(ready())\n"}]
            return Artifact(summary="Mock artifact for " + stage, items=[item], files=files)
        if schema is Review:
            return Review(verdict="approve", checked_ids=[x["id"] for x in payload["checklist"]["checks"]],
                          findings=[], explanation="Simulated review only")
        raise ValueError("Unexpected schema")

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def setup(tmp_path):
    project, sources = read_project(ROOT/"projects/mada")
    store = Store(tmp_path/"state.db")
    state = initial(project, sources, "mock")
    store.create(state)
    yield store, state
    store.close()

def test_six_stages_resume_and_export(setup, tmp_path):
    store, state = setup
    count = 0
    for stage in STAGES:
        engine = Engine(Mock(), Mock(), store)
        state = engine.run(store.load(state["id"]))
        assert state["status"] == "awaiting_approval"
        assert STAGES[state["phase"]] == stage
        state = decide(store, state, "approve", "Fixture approval")
        count += 1
    state = Engine(Mock(), Mock(), store).run(store.load(state["id"]))
    assert state["status"] == "complete"
    assert len(state["calls"]) == 18
    assert len(state["approved"]) == count == 6
    target = export_candidate(state["approved"], tmp_path/"candidate")
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=target, capture_output=True)
    assert result.returncode == 0
    with pytest.raises(FileExistsError):
        export_candidate(state["approved"], target)

class AlwaysRevise(Mock):
    def __init__(self): self.checklist_payloads = []
    def generate(self, task, payload, schema):
        if schema.__name__ == "Checklist":
            assert "candidate" not in payload and "previous_draft" not in payload
            self.checklist_payloads.append(payload)
        if schema is Review:
            return Review(verdict="revise", checked_ids=[payload["checklist"]["checks"][0]["id"]],
                          findings=[dict(check_id=payload["checklist"]["checks"][0]["id"],
                                         severity="major", explanation="Missing criterion",
                                         correction="Specify criterion", learning_topic="Acceptance criteria")],
                          explanation="Revision required")
        return super().generate(task, payload, schema)

def test_bounded_review_and_human_restart(setup):
    store, state = setup
    reviewer = AlwaysRevise()
    state = Engine(Mock(), reviewer, store).run(state)
    assert state["status"] == "needs_human"
    assert state["attempt"] == 2
    assert len(state["findings"]) == 3
    assert len(reviewer.checklist_payloads) == 1
    with pytest.raises(ValueError):
        decide(store, state, "approve", "Cannot override")
    state = decide(store, state, "revise", "Clarify scope")
    assert state["attempt"] == 0
    state = Engine(Mock(), Mock(), store).run(state)
    assert state["status"] == "awaiting_approval"

def test_rejected_run_does_not_continue(setup):
    store, state = setup
    engine = Engine(Mock(), Mock(), store)
    state = engine.run(state)
    state = decide(store, state, "reject", "Stop")
    assert engine.run(state)["status"] == "rejected"

def test_routing_final_mode(setup):
    store, state = setup
    state["project"]["approval"] = "final"
    state = store.save(state, "configuration")
    state = Engine(Mock(), Mock(), store).run(state)
    assert STAGES[state["phase"]].key == "testing"
    assert len(state["approved"]) == 4
    state = decide(store, state, "approve", "Mock tests")
    state = Engine(Mock(), Mock(), store).run(state)
    assert STAGES[state["phase"]].key == "security"
    assert state["status"] == "awaiting_approval"

def test_failed_execution_and_return_to_development(setup):
    store, state = setup
    for _ in range(4):
        state = Engine(Mock(), Mock(), store).run(state)
        state = decide(store, state, "approve", "Fixture")
    state = Engine(Mock(), Mock(), store).run(state)
    state["test_result"] = {"exit_code": 1, "output": "failed"}
    state = store.save(state, "test_execution")
    with pytest.raises(ValueError):
        decide(store, state, "approve", "Does not pass")
    state = decide(store, state, "restart-development", "Fix bug")
    assert state["phase"] == 3
    assert "development" not in state["approved"]
    assert state["test_result"] is None

def test_stale_state_rejected(setup):
    store, state = setup
    store.save(state, "first")
    with pytest.raises(RuntimeError):
        store.save(state, "stale")

def test_provider_failure_preserves_last_checkpoint(setup):
    store, state = setup
    class Broken(Mock):
        def generate(self, *args): raise RuntimeError("unavailable")
    with pytest.raises(RuntimeError):
        Engine(Broken(), Mock(), store).run(state)
    saved = store.load(state["id"])
    assert saved["next"] == "create"
    assert saved["checklist"]
    assert Engine(Mock(), Mock(), store).run(saved)["status"] == "awaiting_approval"

@pytest.mark.parametrize("path", ["../escape.py","/tmp/file.py",".git/config","x/.env","x\\evil.py","x/../bad.py","C:/file.py"])
def test_path_policy(path):
    with pytest.raises(ValueError):
        safe_relative(path, {".py"})

def test_unknown_evidence_and_files():
    artifact = Mock().generate("", {"sources":[{"id":"S01"}],"stage":"development"}, Artifact)
    with pytest.raises(ValueError):
        validate_artifact("development", artifact, {"S99"})
    with pytest.raises(ValueError):
        validate_artifact("requirements", artifact, {"S01"})

def test_mock_projects_independent():
    a, _ = read_project(ROOT/"projects/mada")
    b, _ = read_project(ROOT/"projects/template")
    assert a.goal != b.goal
    assert len(STAGES) == 6

def test_ollama_payload(monkeypatch):
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    import httpx
    expected = Mock().generate("", {"sources":[{"id":"S01"}], "stage":"requirements"}, Artifact)
    seen = []
    class Fake:
        def __init__(self, **kw): assert kw["trust_env"] is False
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, json):
            assert url == "http://127.0.0.1:11434/api/chat"
            assert json["format"] == Artifact.model_json_schema()
            seen.append(json)
            return httpx.Response(200, request=httpx.Request("POST", url), json={"message":{"content":expected.model_dump_json()}})
    monkeypatch.setattr(httpx,"Client",Fake)
    assert Ollama("fixture").generate("generate", {}, Artifact) == expected
    assert Ollama("fixture", think=False).generate("generate", {}, Artifact) == expected
    assert "think" not in seen[0] and seen[1]["think"] is False

def test_claude_cli_adapter(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    import json
    expected = Mock().generate("", {"sources":[{"id":"S01"}], "stage":"requirements"}, Artifact)
    def fake(args, **kw):
        assert kw["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:11434"
        assert kw["env"]["ANTHROPIC_API_KEY"] == ""
        assert kw["env"]["ANTHROPIC_AUTH_TOKEN"] == "ollama"
        assert "CLAUDE_CODE_USE_BEDROCK" not in kw["env"]
        assert args[args.index("--tools")+1] == ""
        assert "--disallowedTools" not in args
        assert args[args.index("--max-turns")+1] == "3"
        assert json.loads(args[args.index("--mcp-config")+1]) == {"mcpServers": {}}
        assert args[args.index("--setting-sources")+1] == ""
        assert "--strict-mcp-config" in args and "--no-session-persistence" in args
        assert "secret prompt" not in args
        assert json.loads(kw["input"])["task"] == "secret prompt"
        return subprocess.CompletedProcess(args, 0, json.dumps({"structured_output":expected.model_dump()}), "")
    monkeypatch.setattr(subprocess,"run",fake)
    assert ClaudeCode().generate("secret prompt", {}, Artifact) == expected

@pytest.mark.parametrize(("stdout", "message"), [
    ('{"subtype":"error_max_turns","result":"secret output"}', "turn limit"),
    ("secret output", "status 1"),
])
def test_claude_cli_failure_is_private(monkeypatch, stdout, message):
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    def fake(args, **kw):
        return subprocess.CompletedProcess(args, 1, stdout, "secret stderr")
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match=message) as exc:
        ClaudeCode().generate("secret prompt", {}, Artifact)
    assert "secret" not in str(exc.value)

def test_review_must_cover_all_checks(setup):
    store,state = setup
    class Incomplete(Mock):
        def generate(self, task, payload, schema):
            if schema is Review:
                return Review(verdict="approve", checked_ids=[], findings=[], explanation="Incomplete")
            return super().generate(task,payload,schema)
    with pytest.raises(ValueError):
        Engine(Mock(), Incomplete(), store).run(state)
    assert store.load(state["id"])["next"] == "review"

def test_secret_and_symlink_source_rejected(tmp_path):
    (tmp_path/"project.yaml").write_text("name: Demo\ngoal: Demo\ninputs: [README.md]\n")
    outside = tmp_path.parent / "outside-demo.txt"
    outside.write_text("outside")
    (tmp_path/"README.md").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        read_project(tmp_path)
    (tmp_path/"README.md").unlink()
    # Deliberately fake credential-shaped string.
    (tmp_path/"README.md").write_text("token = '" + "x"*24 + "'")
    with pytest.raises(ValueError, match="credential"):
        read_project(tmp_path)

def test_cli_gates_reports_and_export(tmp_path, capsys, monkeypatch):
    import sdlc.cli as cli
    monkeypatch.setattr(cli, "engine", lambda store, state: Engine(Mock(), Mock(), store))
    from sdlc.cli import main
    db = tmp_path/"run.db"
    def call(*args):
        main(["--db", str(db), *args])
        return capsys.readouterr().out
    out = call("start", str(ROOT/"projects/template"), "--live")
    run = out.splitlines()[0].split()[-1]
    for _ in range(4):
        call("decide", run, "approve", "--note", "Fixture inspection")
    with pytest.raises(SystemExit):
        call("decide", run, "approve", "--note", "Skipped test")
    call("decide", run, "approve", "--note", "Fixture not executed in Docker", "--accept-untested")
    with pytest.raises(SystemExit):
        call("export", run, str(tmp_path/"not-approved"))
    call("decide", run, "approve", "--note", "Fixture security review")
    call("export", run, str(tmp_path/"approved"))
    assert (tmp_path/"approved/app.py").is_file()
    import json
    report = json.loads((tmp_path/"learning-reports"/(run+".json")).read_text())
    assert report["status"] == "complete"
    assert len(report["stages_approved"]) == 6
    assert report["test_execution"] is None

def test_external_project_config_does_not_mutate_target(tmp_path, capsys, monkeypatch):
    import sdlc.cli as cli
    monkeypatch.setattr(cli, "engine", lambda store, state: Engine(Mock(), Mock(), store))
    from sdlc.cli import main
    target = tmp_path / "MADA"
    target.mkdir()
    (target / "README.md").write_text("# Existing blueprint")
    config = ROOT / "projects/mada/external.yaml"
    project, sources = read_project(target, config)
    assert project.name == "MADA existing repository"
    assert sources[1].text == "# Existing blueprint"
    assert sources[0].path == "external.yaml"
    main(["--db", str(tmp_path / "runs.db"), "start", str(target), "--config", str(config), "--live"])
    assert '"status": "awaiting_approval"' in capsys.readouterr().out
    assert list(target.iterdir()) == [target / "README.md"]

def test_missing_configuration_message(tmp_path, capsys):
    from sdlc.cli import main
    with pytest.raises(SystemExit) as exit_info:
        main(["--db", str(tmp_path / "runs.db"), "start", str(tmp_path), "--live"])
    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert "No README.md found" in error
    assert "Traceback" not in error

def test_external_config_preserves_source_path_policy(tmp_path):
    target = tmp_path / "MADA"
    target.mkdir()
    config = tmp_path / "external.yaml"
    config.write_text("name: Demo\ngoal: Demo\ninputs: [../outside.txt]\n")
    (tmp_path / "outside.txt").write_text("outside")
    with pytest.raises(ValueError, match="Disallowed path"):
        read_project(target, config)

def test_default_provider_timeout(monkeypatch):
    from sdlc.cli import provider_settings
    monkeypatch.delenv("SDLC_PROVIDER_TIMEOUT", raising=False)
    assert provider_settings()["timeout"] == 900.0


def test_provider_settings(monkeypatch):
    from sdlc.cli import provider_settings
    monkeypatch.setenv("SDLC_PROVIDER_TIMEOUT", "45")
    monkeypatch.setenv("SDLC_REVIEWER_MODEL", "qwen3.5:2b")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")
    assert provider_settings() == {"timeout": 45.0, "reviewer_model": "qwen3.5:2b", "runtime_version": 2}
    monkeypatch.setenv("SDLC_PROVIDER_TIMEOUT", "invalid")
    with pytest.raises(ValueError):
        provider_settings()


def test_claude_cli_timeout_is_private(monkeypatch):
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    def fake(args, **kw):
        raise subprocess.TimeoutExpired(["secret argument"], kw["timeout"], output="secret output", stderr="secret error")
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="timed out after 600 seconds") as exc:
        ClaudeCode(timeout=600).generate("secret prompt", {}, Artifact)
    assert "secret" not in str(exc.value)
    assert exc.value.__suppress_context__

def test_local_model_preflight(monkeypatch):
    from sdlc.providers import require_local_model
    entries = [{"name": "qwen3.5:2b", "details": {"format": "gguf"}, "size": 123}]
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"models": entries}
    class Client:
        def __init__(self, **kw):
            assert kw["trust_env"] is False
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, url):
            assert url == "http://127.0.0.1:11434/api/tags"
            return Response()
    monkeypatch.setattr("sdlc.providers.httpx.Client", Client)
    require_local_model("qwen3.5:2b")
    with pytest.raises(ValueError):
        require_local_model(None)
    with pytest.raises(ValueError):
        require_local_model("not-installed")
    entries[0]["remote_host"] = "example.invalid"
    with pytest.raises(ValueError):
        require_local_model("qwen3.5:2b")
    entries[0].pop("remote_host")
    entries[0]["details"]["format"] = "other"
    with pytest.raises(ValueError):
        require_local_model("qwen3.5:2b")
    entries[0]["details"]["format"] = "gguf"
    entries[0]["size"] = 0
    with pytest.raises(ValueError):
        require_local_model("qwen3.5:2b")

def test_old_mock_checkpoint_rejected():
    from sdlc.cli import engine
    with pytest.raises(ValueError, match="Mock checkpoints"):
        engine(None, {"mode": "mock"})

def test_native_reviewer_wiring():
    from sdlc.cli import engine
    state = {"mode": "live", "project": {"model": "qwen3.5"}, "provider_settings": {"timeout": 45.0, "reviewer_model": "qwen3.5:2b", "runtime_version": 2}}
    runner = engine(None, state)
    assert runner.creator.think is False
    assert isinstance(runner.creator, Ollama) and runner.creator.model == "qwen3.5"
    assert isinstance(runner.reviewer, Ollama) and runner.reviewer.model == "qwen3.5:2b"
    assert runner.reviewer.think is False
    with pytest.raises(ValueError, match="Old live checkpoints"):
        engine(None, {"mode": "live", "provider_settings": {"claude_model": "qwen3.5"}})
    with pytest.raises(ValueError, match="different provider settings"):
        engine(None, {"mode": "live", "provider_settings": {"reviewer_model": "qwen3.5:2b"}})

def test_ollama_rejects_truncated_response(monkeypatch):
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"done_reason": "length", "message": {"content": "secret"}}
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, json):
            assert json["options"]["num_ctx"] == 8192
            assert json["think"] is False
            return Response()
    monkeypatch.setattr("sdlc.providers.httpx.Client", Client)
    with pytest.raises(RuntimeError, match="truncated") as exc:
        Ollama("qwen3.5:2b", think=False).generate("task", {}, Artifact)
    assert "secret" not in str(exc.value)



@pytest.mark.parametrize("command", ["resume", "decide", "test"])
def test_old_live_checkpoint_is_not_mutated(tmp_path, command):
    from sdlc.cli import main
    db = tmp_path / "old.sqlite3"
    store = Store(db)
    store.create({"id": "old", "mode": "live", "provider_settings": {"claude_model": "qwen3.5"}})
    store.close()
    args = ["--db", str(db), command, "old"]
    if command == "decide":
        args += ["approve", "--note", "review"]
    with pytest.raises(ValueError, match="Old live checkpoints"):
        main(args)
    store = Store(db)
    assert store.load("old")["version"] == 0
    assert len(store.history("old")) == 1
    store.close()

def test_dashboard_observes_live_agent_and_results(setup, tmp_path):
    from sdlc.dashboard import list_runs, run_detail
    store, state = setup
    db = tmp_path / "state.db"
    run_id = state["id"]

    class Observed(Mock):
        last_metrics = {"eval_count": 42, "eval_duration": 2_000_000_000}

        def generate(self, task, payload, schema):
            detail = run_detail(db, run_id)
            active = detail["activities"][0]
            assert active["status"] == "running"
            assert active["phase"] == "requirements"
            assert "sources" not in detail
            return super().generate(task, payload, schema)

    state = Engine(Observed(), Observed(), store).run(state)
    detail = run_detail(db, run_id)
    assert detail["status"] == "awaiting_approval"
    assert len(detail["activities"]) == 3
    assert all(a["status"] == "complete" for a in detail["activities"])
    assert all(a["metrics"]["eval_count"] == 42 for a in detail["activities"])
    assert detail["review"]["verdict"] == "approve"
    assert detail["call_count"] == 3
    assert list_runs(db)[0]["id"] == run_id
    assert len(detail["stages"]) == 6

def test_dashboard_failure_and_legacy_db(setup, tmp_path):
    from sdlc.dashboard import run_detail, list_runs
    store, state = setup
    db = tmp_path / "state.db"

    class Broken(Mock):
        def generate(self, task, payload, schema):
            raise RuntimeError("private provider details")

    with pytest.raises(RuntimeError):
        Engine(Mock(), Broken(), store).run(state)
    detail = run_detail(db, state["id"])
    assert detail["activities"][0]["status"] == "failed"
    assert detail["activities"][0]["error_type"] == "RuntimeError"
    assert "private provider details" not in str(detail)
    with store.db:
        store.db.execute("DROP TABLE activities")
    assert not run_detail(db, state["id"])["telemetry_available"]
    assert list_runs(tmp_path / "missing.db") == []
    assert not (tmp_path / "missing.db").exists()

def test_dashboard_http_requires_csrf_for_mutations(setup, tmp_path):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    from sdlc.dashboard import handler_for
    store, state = setup
    db = tmp_path / "state.db"
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(db))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        for path in ("/", "/dashboard.js", "/dashboard.css", "/api/runs", "/api/runs/" + state["id"]):
            connection.request("GET", path)
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("Cache-Control") == "no-store"
            assert response.read()
        connection.request("GET", "/api/runs", headers={"Host": "external.example"})
        response = connection.getresponse()
        assert response.status == 403
        response.read()
        connection.request("POST", "/api/runs", body="{}",
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 403  # no CSRF token, no mutation
        response.read()
        assert store.load(state["id"])["version"] == 0
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join()

@pytest.mark.parametrize("preview", ["0", "1"])
def test_live_stream_is_visible_before_completion(setup, tmp_path, monkeypatch, preview):
    import json
    from sdlc.dashboard import run_detail
    store, state = setup
    db = tmp_path / "state.db"
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    monkeypatch.setenv("SDLC_LIVE_PREVIEW", preview)
    monkeypatch.setenv("SDLC_OLLAMA_NUM_CTX", "12288")
    observed = []

    class Stream:
        def __init__(self, request):
            self.request = request
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_lines(self):
            from sdlc.models import Checklist, Artifact, Review
            request = json.loads(self.request["messages"][1]["content"])
            schema = {"Checklist": Checklist, "Artifact": Artifact, "Review": Review}[self.request["format"]["title"]]
            expected = Mock().generate("", request["data"], schema).model_dump_json()
            first = expected[:18]
            yield json.dumps({"message": {"content": first, "thinking": "private trace"}, "done": False})
            activity = run_detail(db, state["id"])["activities"][0]
            assert activity["status"] == "running"
            assert activity["metrics"]["step"] == "generating"
            assert activity["metrics"]["characters"] == len(first)
            assert activity["metrics"]["context_size"] == 12288
            assert "private trace" not in str(activity)
            if preview == "1":
                assert activity["metrics"]["preview"] == first
            else:
                assert "preview" not in activity["metrics"]
            observed.append(activity["role"])
            yield json.dumps({"message": {"content": expected[18:]}, "done": False})
            yield json.dumps({"done": True, "done_reason": "stop", "eval_count": 40, "eval_duration": 1000000000})

    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def stream(self, method, url, json):
            assert method == "POST" and json["stream"] is True
            assert json["options"]["num_ctx"] == 12288
            return Stream(json)

    monkeypatch.setattr("sdlc.providers.httpx.Client", Client)
    result = Engine(Ollama("fixture", think=False), Ollama("fixture", think=False), store).run(state)
    assert result["status"] == "awaiting_approval"
    assert observed == ["independent_checklist", "creator", "reviewer"]
    detail = run_detail(db, state["id"])
    assert all("preview" not in a["metrics"] for a in detail["activities"])
    assert all(a["metrics"]["eval_count"] == 40 for a in detail["activities"])

@pytest.mark.parametrize("final", [None, {"done": True, "done_reason": "length"}])
def test_incomplete_stream_retains_checkpoint(setup, tmp_path, monkeypatch, final):
    import json
    from sdlc.dashboard import run_detail
    store, state = setup
    monkeypatch.setattr("sdlc.providers.require_local_model", lambda model: None)
    monkeypatch.setenv("SDLC_LIVE_PREVIEW", "1")
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def stream(self, *args, **kwargs): return self
        def raise_for_status(self): pass
        def iter_lines(self):
            yield json.dumps({"message":{"content":"partial response"}})
            if final: yield json.dumps(final)
    monkeypatch.setattr("sdlc.providers.httpx.Client", Client)
    with pytest.raises(RuntimeError, match="ended before completion|truncated"):
        Engine(Ollama("fixture"), Ollama("fixture"), store).run(state)
    assert store.load(state["id"])["version"] == 0
    detail = run_detail(tmp_path / "state.db", state["id"])
    assert detail["activities"][0]["status"] == "failed"
    assert "partial response" not in str(detail)

def test_creator_invalid_output_retried_once(setup):
    store, state = setup
    class FlakyCreator(Mock):
        def __init__(self):
            self.artifact_calls = 0
            self.corrections = []
        def generate(self, task, payload, schema):
            if schema is Artifact:
                self.artifact_calls += 1
                if self.artifact_calls == 1:
                    # Malformed/schema-invalid structured output, as a local
                    # model returning broken JSON would surface.
                    return Artifact.model_validate_json("{}")
                self.corrections.append(task)
            return super().generate(task, payload, schema)
    creator = FlakyCreator()
    state = Engine(creator, Mock(), store).run(state)
    assert state["status"] == "awaiting_approval"
    assert creator.artifact_calls == 2
    assert "Correction:" in creator.corrections[0]
    # The failed attempt is recorded, not silently dropped from telemetry.
    assert any(c.get("error_type") == "ValidationError" for c in state["calls"])

def test_oversized_prompt_refused_before_call(setup):
    store, state = setup
    class Guarded(Mock):
        context_size = 4096
        def __init__(self):
            self.calls = 0
        def generate(self, task, payload, schema):
            self.calls += 1
            return super().generate(task, payload, schema)
    state["sources"].append({"id": "S99", "path": "big.md",
                              "text": "x" * 40000, "sha256": "0" * 64})
    state = store.save(state, "oversized-fixture")
    provider = Guarded()
    with pytest.raises(ValueError, match="Prompt too large"):
        Engine(provider, provider, store).run(state)
    assert provider.calls == 0
    # Checkpoint retained at the first node; nothing was generated.
    assert store.load(state["id"])["next"] == "checklist"


def _gui_server(db, make_engine):
    import http.client, json, re, threading, time
    from http.server import ThreadingHTTPServer
    from sdlc.dashboard import handler_for
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(db, make_engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    conn.request("GET", "/")
    page = conn.getresponse().read().decode()
    csrf = re.search(r'name="csrf-token" content="([^"]+)"', page).group(1)
    def post(path, body=None, token=csrf):
        conn.request("POST", path, body=json.dumps(body or {}),
                     headers={"Content-Type": "application/json", "X-CSRF-Token": token})
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    def detail(run_id):
        conn.request("GET", "/api/runs/" + run_id)
        response = conn.getresponse()
        assert response.status == 200
        return json.loads(response.read())
    def wait_gate(run_id):
        deadline = time.time() + 15
        while time.time() < deadline:
            d = detail(run_id)
            if not d["operation"]["running"] and d["status"] in (
                    "awaiting_approval", "needs_human", "complete", "rejected"):
                assert d["operation"]["error"] is None, d["operation"]["error"]
                return d
            time.sleep(0.05)
        raise AssertionError("GUI operation did not finish")
    return server, conn, post, detail, wait_gate

def test_gui_full_workflow_gates_and_export(tmp_path):
    db = tmp_path / "gui.db"
    server, conn, post, detail, wait_gate = _gui_server(
        db, lambda store, state: Engine(Mock(), Mock(), store))
    try:
        status, _ = post("/api/runs", {"project_path": str(ROOT / "projects/template")},
                         token="wrong")
        assert status == 403
        status, data = post("/api/runs", {"project_path": str(ROOT / "projects/template")})
        assert status == 202
        run = data["run_id"]
        d = wait_gate(run)
        assert d["status"] == "awaiting_approval" and d["phase"] == 0
        status, data = post(f"/api/runs/{run}/decide", {"decision": "approve", "note": "  "})
        assert status == 400 and "note" in data["error"]
        for phase in range(4):
            status, _ = post(f"/api/runs/{run}/decide",
                             {"decision": "approve", "note": "Fixture inspection"})
            assert status == 202
            d = wait_gate(run)
            assert d["phase"] == phase + 1
        # Testing gate: untested approval refused without explicit acceptance.
        status, data = post(f"/api/runs/{run}/decide",
                            {"decision": "approve", "note": "Skipped tests"})
        assert status == 400 and "untested" in data["error"]
        status, _ = post(f"/api/runs/{run}/export",
                         {"destination": str(tmp_path / "early")})
        assert status == 400
        status, _ = post(f"/api/runs/{run}/decide",
                         {"decision": "approve", "note": "Fixture",
                          "accept_untested": True})
        assert status == 202
        assert wait_gate(run)["phase"] == 5
        status, _ = post(f"/api/runs/{run}/decide",
                         {"decision": "approve", "note": "Fixture security review"})
        assert status == 202
        assert wait_gate(run)["status"] == "complete"
        status, data = post(f"/api/runs/{run}/export",
                            {"destination": str(tmp_path / "candidate")})
        assert status == 200
        assert (tmp_path / "candidate/app.py").is_file()
        conn.request("GET", f"/api/runs/{run}/report")
        response = conn.getresponse()
        assert response.status == 200
        import json
        assert json.loads(response.read())["status"] == "complete"
    finally:
        conn.close(); server.shutdown(); server.server_close()

def test_gui_concurrent_operation_conflict(tmp_path):
    import threading
    release = threading.Event()
    def slow_engine(store, state):
        class Slow:
            def run(self, state):
                release.wait(10)
                return Engine(Mock(), Mock(), store).run(state)
        return Slow()
    server, conn, post, detail, wait_gate = _gui_server(tmp_path / "gui.db", slow_engine)
    try:
        status, data = post("/api/runs", {"project_path": str(ROOT / "projects/template")})
        assert status == 202
        run = data["run_id"]
        status, _ = post(f"/api/runs/{run}/resume")
        assert status == 409
        release.set()
        assert wait_gate(run)["status"] == "awaiting_approval"
    finally:
        release.set()
        conn.close(); server.shutdown(); server.server_close()


def test_folder_only_start_derives_config_from_readme(tmp_path):
    target = tmp_path / "MyApp"
    (target / "docs").mkdir(parents=True)
    (target / "README.md").write_text("# MyApp\n\nA task tracker with local storage.\n")
    (target / "docs" / "design.md").write_text("# Design\n\nSQLite storage.\n")
    (target / "notes.md").write_text("token = '" + "x" * 24 + "'\n")
    project, sources = read_project(target)
    assert project.name == "MyApp"
    assert "MyApp" in project.goal and "task tracker" in project.goal
    assert project.inputs == ["README.md", "docs/design.md"]  # secret doc skipped
    assert [source.id for source in sources] == ["S01", "S02"]
    assert not (target / "project.yaml").exists()  # nothing written to target
    assert project.approval == "phase" and project.model == "qwen3.5"

def test_explicit_missing_config_still_errors(tmp_path):
    (tmp_path / "README.md").write_text("# Demo\n")
    with pytest.raises(ValueError, match="Missing project configuration"):
        read_project(tmp_path, tmp_path / "nope.yaml")


def test_auto_inputs_fit_default_context_budget(tmp_path):
    target = tmp_path / "BigDocs"
    target.mkdir()
    (target / "README.md").write_text("# BigDocs\n\nSmall readme.\n" + "r" * 5000)
    (target / "a-guide.md").write_text("g" * 30000)
    (target / "b-notes.md").write_text("n" * 3000)
    project, sources = read_project(target)
    assert project.inputs[0] == "README.md"
    assert "a-guide.md" not in project.inputs  # too big for 8192 ctx, skipped
    assert "b-notes.md" in project.inputs
    assert sum(len(source.text) for source in sources) <= 20000
