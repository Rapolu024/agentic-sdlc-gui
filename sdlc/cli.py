"""Explicit human controls for starting, inspecting, approving and exporting.

The operation functions below are shared by the CLI and the local GUI
(dashboard) so human-gate rules cannot drift between interfaces.
"""
import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from .engine import Engine, initial, decide
from .providers import Ollama
from .policy import read_project, export_candidate
from .sandbox import run_tests
from .store import Store
from .stages import STAGES

def require_live_checkpoint(state):
    if state["mode"] != "live":
        raise ValueError("Mock checkpoints cannot be resumed; start a live run")
    if "reviewer_model" not in state.get("provider_settings", {}):
        raise ValueError("Old live checkpoints use a different reviewer; start a new run")
    if state.get("provider_settings", {}).get("runtime_version") != 2:
        raise ValueError("Old live checkpoints use different provider settings; start a new run")


def engine(store, state):
    require_live_checkpoint(state)
    settings = state["provider_settings"]
    timeout = settings.get("timeout", 900.0)
    return Engine(Ollama(state["project"]["model"], timeout=timeout, think=False),
                  Ollama(settings["reviewer_model"], timeout=timeout, think=False), store)

def provider_settings():
    # Persist local model and timeout settings in a run.
    raw_timeout = os.getenv("SDLC_PROVIDER_TIMEOUT", "900")
    try:
        timeout = float(raw_timeout)
    except ValueError as exc:
        raise ValueError("SDLC_PROVIDER_TIMEOUT must be a number of seconds (1-3600)") from exc
    if not 1 <= timeout <= 3600:
        raise ValueError("SDLC_PROVIDER_TIMEOUT must be between 1 and 3600 seconds")
    return {"timeout": timeout, "reviewer_model": os.getenv("SDLC_REVIEWER_MODEL") or "qwen3.5:2b", "runtime_version": 2}


def report(store, state):
    return dict(run=state["id"], status=state["status"], mode=state["mode"],
                stages_approved=list(state["approved"]), findings=state["findings"],
                review_calls=state["calls"], human_decisions=state["approvals"],
                test_execution=state["test_result"],
                learning_topics=sorted({f["learning_topic"] for f in state["findings"]}),
                events=[{"version": v, "event": event} for v,event,_ in store.history(state["id"])])

def write_learning_report(store, state, db_path):
    output = db_path.parent / "learning-reports"
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = output / (state["id"] + ".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report(store, state), indent=2), encoding="utf-8")
    temporary.replace(path)

class UsageError(ValueError):
    """User-correctable error: CLI shows usage, GUI returns HTTP 400."""

def create_run(store, project_path, config_path=None):
    """Validate inputs and persist a new live run; does not call models."""
    try:
        project, sources = read_project(Path(project_path),
                                        Path(config_path) if config_path else None)
        if os.getenv("SDLC_OLLAMA_MODEL"):
            project = project.model_copy(update={"model": os.environ["SDLC_OLLAMA_MODEL"]})
        settings = provider_settings()
    except (ValueError, OSError) as exc:
        raise UsageError(str(exc)) from exc
    state = initial(project, sources, "live")
    state["provider_settings"] = settings
    store.create(state)
    return state

def run_engine(store, state, db_path, make_engine=None):
    """Run the workflow to its next human gate and write the learning report."""
    state = (make_engine or engine)(store, state).run(state)
    write_learning_report(store, state, Path(db_path))
    return state

def prepare_decide(store, run_id, decision, note, accept_untested=False):
    """Apply a human decision synchronously; caller runs the engine next."""
    state = store.load(run_id)
    require_live_checkpoint(state)
    if decision not in ("approve", "revise", "reject", "restart-development"):
        raise UsageError("Unknown decision")
    if not isinstance(note, str) or not note.strip():
        raise UsageError("A human decision requires a note")
    if (decision == "approve" and state["phase"] == 4 and
            state["test_result"] is None and not accept_untested):
        raise UsageError("Execute tests first or explicitly accept untested "
                         "prototype using --accept-untested")
    note = note + (" [untested prototype accepted]" if accept_untested else "")
    return decide(store, state, decision, note)

def validate_test(state):
    require_live_checkpoint(state)
    if state["phase"] != 4 or state["status"] != "awaiting_approval":
        raise UsageError("Test execution is available at the testing approval gate")

def execute_test(store, state, db_path, make_engine=None):
    """Run Docker tests, then the reviewer, to the next human gate."""
    activity_id = store.activity_start(state["id"], "testing", "test_execution", state["attempt"])
    try:
        state["test_result"] = run_tests(state["approved"], state["draft"])
        state.update(status="running", next="review")
        state = store.save(state, "test_execution")
    except BaseException as exc:
        store.activity_finish(activity_id, "failed", error_type=type(exc).__name__)
        raise
    store.activity_finish(activity_id, "complete" if state["test_result"]["exit_code"] == 0 else "failed",
                          metrics={"exit_code": state["test_result"]["exit_code"]})
    return run_engine(store, state, db_path, make_engine)

def export_run(store, run_id, destination):
    state = store.load(run_id)
    if state["status"] != "complete":
        raise UsageError("Complete all six stages and human gates before export")
    return export_candidate(state["approved"], Path(destination))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("runs/workflows.db"))
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("project", type=Path, help="Target directory containing selected source files")
    start.add_argument("--config", type=Path, help="YAML configuration outside or inside the target directory (default: PROJECT/project.yaml)")
    start.add_argument("--live", action="store_true", required=True, help="Use local Ollama for creator and reviewer")
    for command in ("resume", "show", "report", "decide", "test", "export"):
        cmd = sub.add_parser(command)
        cmd.add_argument("run_id")
        if command == "decide":
            cmd.add_argument("decision", choices=["approve", "revise", "reject", "restart-development"])
            cmd.add_argument("--note", required=True)
            cmd.add_argument("--accept-untested", action="store_true")
        if command == "export":
            cmd.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    # Load only the framework working directory .env, never a target project .env.
    load_dotenv(dotenv_path=Path(".env"), override=False)
    # Disable tracing by default. No prompts are sent to a tracing service.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    store = Store(args.db)
    try:
        if args.command == "start":
            try:
                state = create_run(store, args.project, args.config)
            except UsageError as exc:
                parser.error(str(exc))
            print("Run ID:", state["id"], flush=True)
            state = run_engine(store, state, args.db, engine)
        else:
            try:
                if args.command == "resume":
                    state = store.load(args.run_id)
                    require_live_checkpoint(state)
                    state = run_engine(store, state, args.db, engine)
                elif args.command == "decide":
                    state = prepare_decide(store, args.run_id, args.decision,
                                           args.note, args.accept_untested)
                    state = run_engine(store, state, args.db, engine)
                elif args.command == "test":
                    state = store.load(args.run_id)
                    validate_test(state)
                    state = execute_test(store, state, args.db, engine)
                elif args.command == "export":
                    print(export_run(store, args.run_id, args.destination))
                    return
                elif args.command == "report":
                    print(json.dumps(report(store, store.load(args.run_id)), indent=2))
                    return
                elif args.command == "show":
                    print(json.dumps(store.load(args.run_id), indent=2))
                    return
            except UsageError as exc:
                parser.error(str(exc))
        print(json.dumps(dict(run_id=state["id"], mode=state["mode"], status=state["status"],
                              stage=STAGES[state["phase"]].key if state["phase"] < len(STAGES) else "done",
                              revision=state["attempt"], draft=state["draft"], review=state["review"],
                              test_result=state["test_result"]), indent=2))
    finally:
        store.close()

if __name__ == "__main__":
    main()
