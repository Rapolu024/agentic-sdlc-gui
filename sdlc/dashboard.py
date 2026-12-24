"""Local SDLC GUI: monitor plus human-gate controls.

Loopback only. Mutations require a per-session CSRF token and reuse the
shared CLI operations, so every human gate and safety rule still applies.
Long operations (local Ollama calls, Docker tests) run in a background
thread, one per run; the page polls activity as before.
"""
import argparse
import json
import os
import re
import secrets
import sqlite3
import threading
from contextlib import closing
from dotenv import load_dotenv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from importlib.resources import files
from .stages import STAGES
from .store import Store
from . import cli as ops

RUN_ID = re.compile(r"^[a-f0-9]{32}$")
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
          "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8")}

def _connect(path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection

def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

def _summary(state):
    phase = state["phase"]
    return {"id": state["id"], "project": state["project"]["name"],
            "phase": phase, "stage": STAGES[phase].key if phase < len(STAGES) else None,
            "status": state["status"], "next": state.get("next"),
            "mode": state["mode"], "attempt": state["attempt"],
            "approved": list(state["approved"]),
            "creator_model": state["project"].get("model"),
            "reviewer_model": state.get("provider_settings", {}).get("reviewer_model"),
            "call_count": len(state["calls"]), "version": state["version"]}

def list_runs(path):
    if not path.is_file():
        return []
    with closing(_connect(path)) as db:
        try:
            rows = db.execute("SELECT state FROM runs ORDER BY rowid DESC LIMIT 100").fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []
            raise
        return [_summary(json.loads(row["state"])) for row in rows]

def run_detail(path, run_id):
    if not RUN_ID.fullmatch(run_id) or not path.is_file():
        return None
    with closing(_connect(path)) as db:
        try:
            row = db.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return None
            raise
        if row is None:
            return None
        state = json.loads(row["state"])
        event_rows = db.execute("SELECT version,event FROM events WHERE run_id=? ORDER BY version DESC LIMIT 150", (run_id,)).fetchall()
        activities = []
        has_activity = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='activities'").fetchone()
        if has_activity:
            for row in db.execute("SELECT * FROM activities WHERE run_id=? ORDER BY started DESC LIMIT 150", (run_id,)):
                item = dict(row)
                item["metrics"] = json.loads(item["metrics"])
                if item["status"] == "running" and not _alive(item["pid"]):
                    item["status"] = "interrupted"
                if item["status"] != "running":
                    item["metrics"].pop("preview", None)
                item.pop("pid", None)
                activities.append(item)
        return {**_summary(state),
                "stages": [{"key": s.key, "creator": s.creator, "reviewer": s.reviewer} for s in STAGES],
                "activities": activities, "telemetry_available": bool(has_activity),
                "events": [dict(row) for row in event_rows],
                "calls": state["calls"], "draft": state.get("draft"),
                "checklist": state.get("checklist"), "review": state.get("review"),
                "artifacts": state["approved"], "findings": state["findings"],
                "decisions": state["approvals"], "test_result": state.get("test_result")}

class Operations:
    """One background operation per run; errors surface via run detail."""
    def __init__(self):
        self._lock = threading.Lock()
        self._active = set()
        self._errors = {}

    def claim(self, run_id):
        with self._lock:
            if run_id in self._active:
                return False
            self._active.add(run_id)
            self._errors.pop(run_id, None)
            return True

    def release(self, run_id):
        with self._lock:
            self._active.discard(run_id)

    def start(self, run_id, work):
        def target():
            try:
                work()
            except BaseException as exc:  # checkpoint retained; report, never hide
                with self._lock:
                    self._errors[run_id] = {"error_type": type(exc).__name__,
                                            "error": str(exc)[:500]}
            finally:
                self.release(run_id)
        threading.Thread(target=target, daemon=True,
                         name=f"sdlc-gui-{run_id[:8]}").start()

    def status(self, run_id):
        with self._lock:
            return {"running": run_id in self._active,
                    "error": self._errors.get(run_id)}


def handler_for(path, make_engine=None):
    operations = Operations()
    csrf_token = secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, content, mime, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(content)

        def _json(self, status, value):
            self._send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _host_ok(self):
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self._host_ok():
                self._json(403, {"error": "Local dashboard only"})
                return
            target = urlsplit(self.path).path
            try:
                if target in ASSETS:
                    name, mime = ASSETS[target]
                    content = files("sdlc").joinpath("web", name).read_bytes()
                    if name == "index.html":
                        content = content.replace(b"__CSRF_TOKEN__", csrf_token.encode())
                    self._send(200, content, mime)
                elif target == "/api/runs":
                    self._json(200, {"runs": list_runs(path), "database_exists": path.is_file()})
                elif target.startswith("/api/runs/") and target.endswith("/report"):
                    run_id = target.split("/")[-2]
                    if not RUN_ID.fullmatch(run_id) or not path.is_file():
                        self._json(404, {"error": "Run not found"})
                        return
                    store = Store(path)
                    try:
                        data = ops.report(store, store.load(run_id))
                    finally:
                        store.close()
                    self._send(200, json.dumps(data, indent=2).encode(),
                               "application/json; charset=utf-8",
                               {"Content-Disposition": f'attachment; filename="report-{run_id}.json"'})
                elif target.startswith("/api/runs/"):
                    detail = run_detail(path, target.split("/")[-1])
                    if detail:
                        detail["operation"] = operations.status(detail["id"])
                    self._json(200 if detail else 404, detail or {"error": "Run not found"})
                else:
                    self._json(404, {"error": "Not found"})
            except (sqlite3.Error, ValueError):
                self._json(503, {"error": "Database temporarily unavailable"})

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 65536:
                raise ops.UsageError("Request too large")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw or b"{}")
            except ValueError as exc:
                raise ops.UsageError("Invalid JSON body") from exc
            if not isinstance(data, dict):
                raise ops.UsageError("JSON object required")
            return data

        def _background(self, run_id, work):
            """work(store) runs in a thread with its own Store connection."""
            def target():
                store = Store(path)
                try:
                    work(store)
                finally:
                    store.close()
            operations.start(run_id, target)

        def do_POST(self):
            if not self._host_ok():
                self._json(403, {"error": "Local dashboard only"})
                return
            if not secrets.compare_digest(self.headers.get("X-CSRF-Token", ""), csrf_token):
                self._json(403, {"error": "Missing or invalid CSRF token; reload the page"})
                return
            target = urlsplit(self.path).path
            try:
                data = self._body()
                if target == "/api/runs":
                    project = data.get("project_path")
                    if not isinstance(project, str) or not project.strip():
                        raise ops.UsageError("Project folder path is required")
                    config = data.get("config_path") or None
                    if config is not None and not isinstance(config, str):
                        raise ops.UsageError("Config path must be text")
                    store = Store(path)
                    try:
                        state = ops.create_run(store, project.strip(), config)
                    finally:
                        store.close()
                    run_id = state["id"]
                    if not operations.claim(run_id):
                        self._json(409, {"error": "Operation already running for this run"})
                        return
                    self._background(run_id, lambda st: ops.run_engine(
                        st, st.load(run_id), path, make_engine))
                    self._json(202, {"run_id": run_id, "status": "running"})
                    return
                match = re.fullmatch(r"/api/runs/([a-f0-9]{32})/(decide|test|resume|export)", target)
                if not match:
                    self._json(404, {"error": "Not found"})
                    return
                run_id, action = match.groups()
                if action == "export":
                    destination = data.get("destination")
                    if not isinstance(destination, str) or not destination.strip():
                        raise ops.UsageError("Export destination folder is required")
                    if operations.status(run_id)["running"]:
                        self._json(409, {"error": "Operation already running for this run"})
                        return
                    store = Store(path)
                    try:
                        exported = ops.export_run(store, run_id, destination.strip())
                    finally:
                        store.close()
                    self._json(200, {"exported": str(exported)})
                    return
                if not operations.claim(run_id):
                    self._json(409, {"error": "Operation already running for this run"})
                    return
                try:
                    store = Store(path)
                    try:
                        if action == "decide":
                            ops.prepare_decide(store, run_id, data.get("decision"),
                                               data.get("note"),
                                               bool(data.get("accept_untested")))
                        elif action == "test":
                            ops.validate_test(store.load(run_id))
                        else:  # resume
                            ops.require_live_checkpoint(store.load(run_id))
                    finally:
                        store.close()
                except BaseException:
                    operations.release(run_id)
                    raise
                if action == "test":
                    self._background(run_id, lambda st: ops.execute_test(
                        st, st.load(run_id), path, make_engine))
                else:
                    self._background(run_id, lambda st: ops.run_engine(
                        st, st.load(run_id), path, make_engine))
                self._json(202, {"run_id": run_id, "status": "running"})
            except KeyError:
                self._json(404, {"error": "Run not found"})
            except (ops.UsageError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
            except sqlite3.Error:
                self._json(503, {"error": "Database temporarily unavailable"})
        def log_message(self, fmt, *args):
            pass  # Avoid noisy poll logs and accidental output of user content.
    return Handler

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("runs/workflows.db"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port between 1024 and 65535")
    os.umask(0o077)
    load_dotenv(dotenv_path=Path(".env"), override=False)
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(args.db))
    print(f"GUI: http://127.0.0.1:{args.port}", flush=True)
    print(f"Reading: {args.db.resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
