"""Validated interfaces between the six pairs."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Source(Strict):
    id: str
    path: str
    text: str
    sha256: str

class Project(Strict):
    name: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    inputs: list[str] = Field(min_length=1, max_length=30)
    constraints: list[str] = Field(default_factory=list)
    synthetic_only: bool = True
    max_revisions: int = Field(default=2, ge=0, le=5)
    model: str = "qwen3.5"
    approval: Literal["phase", "final"] = "phase"

class Item(Strict):
    id: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    acceptance: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)
    proposed: bool = False

class ProposedFile(Strict):
    path: str
    content: str = Field(max_length=60000)

class Artifact(Strict):
    summary: str = Field(min_length=1)
    items: list[Item] = Field(min_length=1, max_length=60)
    questions: list[str] = Field(default_factory=list)
    files: list[ProposedFile] = Field(default_factory=list, max_length=30)

    @model_validator(mode="after")
    def unique(self):
        if len({x.id for x in self.items}) != len(self.items):
            raise ValueError("Duplicate item identifiers")
        if len({x.path for x in self.files}) != len(self.files):
            raise ValueError("Duplicate paths")
        return self

class Checklist(Strict):
    checks: list[Item] = Field(min_length=1, max_length=60)

class Finding(Strict):
    check_id: str
    severity: Literal["blocker", "major", "minor"]
    explanation: str = Field(min_length=1)
    correction: str = Field(min_length=1)
    learning_topic: str = Field(min_length=1)

class Review(Strict):
    verdict: Literal["approve", "revise", "escalate"]
    checked_ids: list[str]
    findings: list[Finding]
    explanation: str

    @model_validator(mode="after")
    def consistent(self):
        if self.verdict == "approve" and any(f.severity != "minor" for f in self.findings):
            raise ValueError("Approval with major or blocker findings")
        if self.verdict == "revise" and not self.findings:
            raise ValueError("Revision requires findings")
        return self
