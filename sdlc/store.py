"""SQLite persistence. Run state and immutable event snapshots are transactional."""
import json
import sqlite3
import os
import time
import uuid
from pathlib import Path

class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, state TEXT NOT NULL, version INTEGER NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS events(run_id TEXT, version INTEGER, event TEXT, state TEXT, PRIMARY KEY(run_id, version))")
        self.db.execute("""CREATE TABLE IF NOT EXISTS activities(
            id TEXT PRIMARY KEY, run_id TEXT NOT NULL, phase TEXT NOT NULL,
            operation TEXT NOT NULL, role TEXT, model TEXT, attempt INTEGER NOT NULL,
            pid INTEGER NOT NULL, started REAL NOT NULL, finished REAL,
            status TEXT NOT NULL, metrics TEXT NOT NULL, error_type TEXT)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS activities_run ON activities(run_id, started)")
        self.db.commit()

    def close(self):
        self.db.close()

    def create(self, state):
        state["version"] = 0
        with self.db:
            self.db.execute("INSERT INTO runs VALUES(?,?,?)", (state["id"], json.dumps(state), 0))
            self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (state["id"], 0, "created", json.dumps(state)))

    def load(self, run_id):
        row = self.db.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError("Run does not exist")
        return json.loads(row[0])

    def save(self, state, event):
        old = state["version"]
        updated = {**state, "version": old + 1}
        data = json.dumps(updated, ensure_ascii=False)
        with self.db:
            row = self.db.execute("UPDATE runs SET state=?,version=? WHERE id=? AND version=?",
                                  (data, old+1, updated["id"], old))
            if row.rowcount != 1:
                raise RuntimeError("Run has changed; reload before continuing")
            self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (updated["id"], old+1, event, data))
        return updated

    def history(self, run_id):
        return [(v, event, json.loads(state)) for v,event,state in self.db.execute(
            "SELECT version,event,state FROM events WHERE run_id=? ORDER BY version", (run_id,))]

    def activity_start(self, run_id, phase, operation, attempt, role=None, model=None):
        """Commit immediately so another process can observe an in-flight node."""
        activity_id = uuid.uuid4().hex
        with self.db:
            # Mark an unfinished invocation abandoned when this run is resumed.
            self.db.execute(
                "UPDATE activities SET status='interrupted',finished=? "
                "WHERE run_id=? AND status='running' AND pid=?",
                (time.time(), run_id, os.getpid()))
            self.db.execute(
                "INSERT INTO activities VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (activity_id, run_id, phase, operation, role, model, attempt,
                 os.getpid(), time.time(), None, "running", "{}", None))
        return activity_id

    def activity_progress(self, activity_id, metrics):
        """Publish a throttled snapshot; it never changes workflow checkpoints."""
        with self.db:
            self.db.execute(
                "UPDATE activities SET metrics=? WHERE id=? AND status='running'",
                (json.dumps(metrics), activity_id))

    def activity_finish(self, activity_id, status, metrics=None, error_type=None):
        with self.db:
            self.db.execute(
                "UPDATE activities SET finished=?,status=?,metrics=?,error_type=? "
                "WHERE id=? AND status='running'",
                (time.time(), status, json.dumps(metrics or {}), error_type, activity_id))
