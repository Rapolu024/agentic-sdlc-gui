"""All project-independent role definitions live here."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Stage:
    key: str
    creator: str
    reviewer: str
    deliverable: str
    checks: str

STAGES = (
    Stage("requirements", "Requirements analyst", "Requirements validator",
          "Functional and nonfunctional requirements, constraints, explicit assumptions, open questions and measurable acceptance criteria.",
          "Coverage of original goals, contradictions, scope, ambiguous and missing requirements. Proposed requirements must be marked."),
    Stage("specification", "Solution architect", "Architecture reviewer",
          "Architecture, interfaces, data contracts, error handling, alternatives, trade-offs and requirement-to-design mapping.",
          "Every approved requirement has a design and testable criteria. Assess feasibility, failure modes and safety constraints."),
    Stage("context", "Context builder", "Context evaluator",
          "Task-specific context manifest, relevant source IDs, constraints, missing information, compression and isolation strategy.",
          "Relevance, completeness, source provenance, freshness and context budget. Check conflicting or untrusted content."),
    Stage("development", "Software developer", "Code reviewer",
          "Implement the approved feature as complete replacement file contents in files, with traceability and implementation notes. Do not include credentials or deployment actions.",
          "Review actual proposed file contents, correctness, maintainability, error paths, requirements and unsafe operations."),
    Stage("testing", "Test engineer", "Test auditor",
          "Generate unittest tests as complete files under tests/, map cases to requirements, include negative and boundary cases. Describe expected outcomes, never invent execution results.",
          "Examine actual test code and coverage, missing scenarios, meaningful assertions and absence of fabricated test results."),
    Stage("security", "Security engineer", "Security auditor",
          "Threat model, access boundaries, injection/privacy risks, mitigation evidence and unresolved security issues. Propose controls without claiming deployment or clinical validation.",
          "Audit actual approved code and tests; fail for unresolved material threats. Security code changes must return to development and be retested."),
)
