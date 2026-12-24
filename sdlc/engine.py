"""LangGraph routes one reusable creator/reviewer loop through all six roles."""
import copy
import json
import time
import sys
import uuid
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END
from pydantic import ValidationError
from .models import Artifact, Checklist, Review, Project
from .stages import STAGES
from .policy import validate_artifact
from .providers import Ollama

class GraphState(TypedDict):
    data: dict[str, Any]

def initial(project, sources, mode):
    return dict(id=uuid.uuid4().hex, project=project.model_dump(),
                sources=[s.model_dump() for s in sources], mode=mode, phase=0,
                next="checklist", status="running", attempt=0, approved={},
                checklist=None, draft=None, review=None, findings=[], approvals=[],
                feedback=[], test_result=None, calls=[])

class Engine:
    def __init__(self, creator, reviewer, store):
        self.creator, self.reviewer, self.store = creator, reviewer, store
        graph = StateGraph(GraphState)
        for name, fn in (("checklist", self.checklist), ("create", self.create), ("review", self.review), ("advance", self.advance)):
            graph.add_node(name, self.wrap(fn, name))
        routes = {n: n for n in ("checklist", "create", "review", "advance")}
        routes["stop"] = END
        graph.add_conditional_edges(START, self.route, routes)
        for node in ("checklist", "create", "review", "advance"):
            graph.add_conditional_edges(node, self.route, routes)
        self.graph = graph.compile()

    @staticmethod
    def route(state):
        d = state["data"]
        return d["next"] if d["status"] == "running" else "stop"

    def run(self, state):
        return self.graph.invoke({"data": state}, config={"recursion_limit": 200})["data"]

    def wrap(self, fn, name):
        def node(state):
            d = copy.deepcopy(state["data"])
            stage = STAGES[d["phase"]]
            roles = {"checklist": "independent_checklist", "create": "creator", "review": "reviewer"}
            provider = self.creator if name == "create" else self.reviewer if name in ("checklist", "review") else None
            activity_id = self.store.activity_start(
                d["id"], stage.key, name, d["attempt"], roles.get(name),
                getattr(provider, "model", None))
            before = len(d["calls"])
            title = f"{stage.key} / {roles.get(name, name)}"
            print(f"[SDLC] {title}: started (revision {d['attempt'] + 1})", file=sys.stderr, flush=True)
            previous_callback = None
            if isinstance(provider, Ollama):
                previous_callback = provider.progress
                def publish(metrics):
                    self.store.activity_progress(activity_id, metrics)
                    step = metrics["step"]
                    detail = f" — {metrics['characters']} response characters" if "characters" in metrics else ""
                    print(f"[SDLC] {title}: {step.replace('_', ' ')}{detail}", file=sys.stderr, flush=True)
                provider.progress = publish
            try:
                fn(d)
                updated = self.store.save(d, name)
            except BaseException as exc:
                # Never put raw prompts, invalid JSON, or secrets in telemetry.
                self.store.activity_finish(activity_id, "failed", error_type=type(exc).__name__)
                print(f"[SDLC] {title}: FAILED ({type(exc).__name__}); checkpoint retained", file=sys.stderr, flush=True)
                raise
            finally:
                if isinstance(provider, Ollama):
                    provider.progress = previous_callback
            metrics = d["calls"][-1] if len(d["calls"]) > before else {}
            self.store.activity_finish(activity_id, "complete", metrics=metrics)
            print(f"[SDLC] {title}: complete → {updated['status']}", file=sys.stderr, flush=True)
            return {"data": updated}
        return node

    @staticmethod
    def payload(d):
        stage = STAGES[d["phase"]]
        return dict(stage=stage.key, project=d["project"], sources=d["sources"],
                    approved_artifacts=d["approved"], human_feedback=d["feedback"],
                    test_execution=d["test_result"])

    @staticmethod
    def evidence(d):
        return {s["id"] for s in d["sources"]} | {f"{stage}:{item['id']}" for stage, artifact in d["approved"].items() for item in artifact["items"]}

    # Reserve output room so a prompt that exactly fills num_ctx is refused
    # up front instead of being silently truncated by Ollama.
    OUTPUT_RESERVE_TOKENS = 1024

    @classmethod
    def guard_context(cls, provider, task, payload):
        """Refuse oversized prompts before calling a local model.

        Providers without a known context size (test fixtures) are skipped.
        Token estimate is chars/4, deliberately approximate: the point is to
        fail loudly on clearly oversized payloads, not to meter exactly.
        """
        context_size = getattr(provider, "context_size", None)
        if not isinstance(context_size, int) or context_size <= 0:
            return
        chars = len(task) + len(json.dumps(payload, ensure_ascii=False, default=str))
        estimated = (chars + 3) // 4
        if estimated + cls.OUTPUT_RESERVE_TOKENS > context_size:
            raise ValueError(
                f"Prompt too large for local context: ~{estimated} tokens plus "
                f"{cls.OUTPUT_RESERVE_TOKENS} output reserve exceeds "
                f"num_ctx={context_size}; narrow the inputs or raise "
                "SDLC_OLLAMA_NUM_CTX")

    def call(self, d, provider, task, payload, schema, role):
        start = time.monotonic()
        try:
            result = provider.generate(task, payload, schema)
        except BaseException as exc:
            d["calls"].append(dict(phase=STAGES[d["phase"]].key, role=role,
                                   seconds=round(time.monotonic()-start, 3),
                                   attempt=d["attempt"], error_type=type(exc).__name__,
                                   **getattr(provider, "last_metrics", {})))
            raise
        d["calls"].append(dict(phase=STAGES[d["phase"]].key, role=role,
                               seconds=round(time.monotonic()-start, 3), attempt=d["attempt"],
                               **getattr(provider, "last_metrics", {})))
        return result

    def validated_call(self, d, provider, task, payload, schema, role, validate=None):
        """One corrective retry for invalid structured output, never more.

        Covers malformed/schema-invalid JSON (ValidationError from the
        provider) and semantic validation failures (ValueError from
        ``validate``: unknown evidence, incomplete checklist coverage, ...).
        Provider/configuration errors are not retried, and an invalid
        response never becomes an approval: a second failure propagates
        with the last checkpoint retained.
        """
        self.guard_context(provider, task, payload)
        correction = ""
        for retry in range(2):
            try:
                result = self.call(d, provider, task + correction, payload, schema, role)
            except ValidationError as exc:
                if retry:
                    raise
                correction = self._correction(exc)
                continue
            try:
                if validate is not None:
                    validate(result)
            except ValueError as exc:
                if retry:
                    raise
                correction = self._correction(exc)
                continue
            return result

    @staticmethod
    def _correction(exc):
        # Cap the echoed error so model output cannot bloat the retry prompt.
        detail = str(exc).splitlines()[0][:300] if str(exc) else ""
        return (f"\nCorrection: your previous response was invalid "
                f"({type(exc).__name__}: {detail}). Return only corrected "
                "schema-conforming JSON citing exact supplied evidence IDs.")

    def checklist(self, d):
        stage = STAGES[d["phase"]]
        # No creator draft or prior review supplied to independent checklist.
        def validate(result):
            ids = [x.id for x in result.checks]
            if len(ids) != len(set(ids)) or any(not set(x.evidence) <= self.evidence(d) for x in result.checks):
                raise ValueError("Invalid checklist evidence or duplicate checks")
        result = self.validated_call(d, self.reviewer, f"Act as {stage.reviewer}. Independently establish verification criteria. {stage.checks} Evidence IDs: {sorted(self.evidence(d))}",
                                     self.payload(d), Checklist, "independent_checklist", validate)
        d.update(checklist=result.model_dump(), next="create")

    def create(self, d):
        stage = STAGES[d["phase"]]
        payload = self.payload(d)
        payload.update(previous_draft=d["draft"], previous_review=d["review"])
        if stage.key == "development":
            selected = {ref for item in d["approved"]["context"]["items"] for ref in item["evidence"]}
            payload["sources"] = [s for s in payload["sources"] if s["id"] == "project-config" or s["id"] in selected]
            payload["selected_source_ids"] = [s["id"] for s in payload["sources"]]
        if stage.key == "testing":
            d["test_result"] = None
            payload["test_execution"] = None
        allowed = {s["id"] for s in payload["sources"]} | {f"{key}:{item['id']}" for key, artifact in d["approved"].items() for item in artifact["items"]}
        result = self.validated_call(d, self.creator, f"Act as {stage.creator}. Deliver {stage.deliverable} Evidence IDs: {sorted(self.evidence(d))}",
                                     payload, Artifact, "creator",
                                     lambda artifact: validate_artifact(stage.key, artifact, allowed))
        d.update(draft=result.model_dump(), next="review")

    def review(self, d):
        stage = STAGES[d["phase"]]
        payload = self.payload(d)
        payload.update(checklist=d["checklist"], candidate=d["draft"])
        expected = {x["id"] for x in d["checklist"]["checks"]}
        def validate(result):
            if set(result.checked_ids) != expected or len(result.checked_ids) != len(expected) or any(f.check_id not in expected for f in result.findings):
                raise ValueError("Review must address exactly the independent checklist")
        result = self.validated_call(d, self.reviewer, f"Act as {stage.reviewer}. Use the independent checklist and source evidence to scrutinize the candidate. {stage.checks} Escalate unresolved questions needing human decisions. Do not assert tests executed.",
                                     payload, Review, "reviewer", validate)
        d["review"] = result.model_dump()
        d["findings"].extend([{"stage": stage.key, "attempt": d["attempt"], **f.model_dump()} for f in result.findings])
        if result.verdict == "approve" and not d["draft"]["questions"]:
            if d["project"]["approval"] == "phase" or stage.key in ("testing", "security"):
                d.update(status="awaiting_approval")
            else:
                d["approvals"].append(dict(stage=stage.key, decision="automatic_review", note="Reviewer approved; final human approval still required"))
                d["next"] = "advance"
        elif result.verdict == "revise" and d["attempt"] < d["project"]["max_revisions"]:
            d.update(attempt=d["attempt"]+1, next="create")
        else:
            d.update(status="needs_human")

    def advance(self, d):
        stage = STAGES[d["phase"]]
        d["approved"][stage.key] = d["draft"]
        d.update(phase=d["phase"]+1, attempt=0, checklist=None, draft=None, review=None,
                 feedback=[], next="checklist")
        if d["phase"] == len(STAGES):
            d.update(status="complete", next="stop")

def decide(store, state, decision, note):
    d = copy.deepcopy(state)
    if d["status"] not in ("awaiting_approval", "needs_human"):
        raise ValueError("Run is not awaiting a human decision")
    stage = STAGES[d["phase"]].key
    if not note.strip():
        raise ValueError("A human decision requires a note")
    if decision == "approve":
        if d["status"] != "awaiting_approval":
            raise ValueError("Unresolved findings require revision")
        if stage == "testing" and d["test_result"] and d["test_result"]["exit_code"] != 0:
            raise ValueError("Failed tests require revision")
        d.update(status="running", next="advance")
    elif decision == "revise":
        d["feedback"].append(note)
        d.update(status="running", next="checklist", attempt=0, checklist=None)
        if stage == "testing":
            d["test_result"] = None
    elif decision == "restart-development":
        if stage not in ("testing", "security"):
            raise ValueError("Restart development from testing or security only")
        for key in ("development", "testing", "security"):
            d["approved"].pop(key, None)
        d.update(phase=3, status="running", next="checklist", attempt=0, checklist=None,
                 draft=None, review=None, test_result=None, feedback=[note])
    elif decision == "reject":
        d.update(status="rejected", next="stop")
    else:
        raise ValueError("Unknown decision")
    d["approvals"].append(dict(stage=stage, decision=decision, note=note,
                              tests=d.get("test_result")))
    return store.save(d, "human_" + decision)
