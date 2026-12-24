"""Explicit source allowlist and isolated proposed file export."""
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
import yaml
from .models import Project, Source, Artifact

ALLOWED_INPUT = {".md", ".txt", ".py", ".json", ".yaml", ".yml", ".toml", ".sql", ".csv"}
ALLOWED_OUTPUT = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".sql", ".html", ".css", ".js", ".ts", ".jsx", ".tsx"}
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{20,}|\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{24,}|\bAKIA[A-Z0-9]{16}\b|(?i:(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"][^'\"]{12,}['\"])")

def safe_relative(name: str, suffixes: set[str]) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not name or "\\" in name or ":" in name or path.is_absolute() or
        any(part in ("", ".", "..") or part.startswith(".") for part in name.split("/")) or
        path.suffix.lower() not in suffixes):
        raise ValueError(f"Disallowed path: {name}")
    return path

README_NAMES = ("README.md", "readme.md", "README.txt", "README")
# Sized for the default 8192-token context: sources plus prompt overhead,
# approved artifacts and the 1024-token output reserve must all fit.
AUTO_INPUT_BUDGET = 20000

def _readme_goal(text, folder_name):
    title, paragraph = "", []
    for line in text.splitlines():
        stripped = line.strip()
        if not title and stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            continue
        if title and stripped and not stripped.startswith(("#", "!", "[", "|", "```")):
            paragraph.append(re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", stripped))
            if sum(len(x) for x in paragraph) > 400:
                break
        elif paragraph and not stripped:
            break
    goal = f"Build the project described in the README of {folder_name}"
    if title:
        goal += f": {title}"
    if paragraph:
        goal += ". " + " ".join(paragraph)
    return goal[:600].strip()

def _auto_project(directory):
    """Folder-only start: derive config from README, write nothing to target."""
    readme = next((directory / name for name in README_NAMES
                   if (directory / name).is_file() and not (directory / name).is_symlink()), None)
    if readme is None:
        raise ValueError(
            f"No README.md found in {directory}. Add a README describing the "
            "project, or provide a project.yaml / --config configuration.")
    if readme.stat().st_size > 64000:
        raise ValueError("README exceeds the 64 KB input limit; select narrower inputs with a project.yaml")
    candidates = [readme]
    others = sorted(directory.glob("*.md")) + sorted((directory / "docs").rglob("*.md")) \
        if (directory / "docs").is_dir() else sorted(directory.glob("*.md"))
    for path in others:
        if path == readme or path.is_symlink() or any(part.startswith(".") for part in path.relative_to(directory).parts):
            continue
        candidates.append(path)
    inputs, total = [], 0
    for path in candidates[:12]:
        if not path.is_file() or path.stat().st_size > 64000:
            continue
        content = path.read_text(encoding="utf-8", errors="strict")
        if SECRET.search(content):
            if path == readme:
                raise ValueError(f"Possible credential in {path.name}")
            continue  # auto mode skips, never sends, secret-looking docs
        if total + len(content) > AUTO_INPUT_BUDGET and inputs:
            continue
        total += len(content)
        inputs.append(path.relative_to(directory).as_posix())
    project = Project(
        name=directory.name,
        goal=_readme_goal(readme.read_text(encoding="utf-8"), directory.name),
        inputs=inputs,
        constraints=["Work from the README and included documents only; ask questions where they are silent.",
                     "Synthetic or non-sensitive data only.",
                     "Propose files only; never modify the existing repository."],
        synthetic_only=True, max_revisions=2, model="qwen3.5", approval="phase")
    return project


def read_project(directory: Path, config_path: Path | None = None):
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError(f"Project directory does not exist: {directory}")
    # Relative --config paths are relative to the caller's working directory.
    # The source allowlist is always relative to the target project directory.
    explicit_config = config_path is not None
    config_path = config_path if explicit_config else directory / "project.yaml"
    if config_path.is_symlink():
        raise ValueError("Symlink configuration forbidden")
    if not config_path.is_file():
        if explicit_config:
            raise ValueError(f"Missing project configuration: {config_path}")
        # Folder-only start: no YAML needed, config derived from the README.
        project = _auto_project(directory)
        sources, total = [], 0
    else:
        if config_path.stat().st_size > 64000:
            raise ValueError("Project configuration exceeds the 64 KB input limit")
        config_text = config_path.read_text(encoding="utf-8")
        if SECRET.search(config_text):
            raise ValueError("Possible credential in configuration")
        project = Project.model_validate(yaml.safe_load(config_text))
        sources = [Source(id="project-config", path=config_path.name, text=config_text,
                          sha256=hashlib.sha256(config_text.encode()).hexdigest())]
        total = len(config_text)
    for index, name in enumerate(project.inputs, 1):
        path = directory / safe_relative(name, ALLOWED_INPUT)
        if not path.resolve().is_relative_to(directory) or any(p.is_symlink() for p in [path, *path.parents] if p != directory and p.is_relative_to(directory)):
            raise ValueError("Source must be a regular non-symlink file inside project")
        if not path.is_file() or path.stat().st_size > 64000:
            raise ValueError(f"Unsupported or oversized input: {name}")
        content = path.read_text(encoding="utf-8")
        if SECRET.search(content):
            raise ValueError(f"Possible credential in {name}")
        total += len(content)
        if total > 120000:
            raise ValueError("Source budget exceeded; select narrower inputs")
        sources.append(Source(id=f"S{index:02}", path=name, text=content,
                              sha256=hashlib.sha256(content.encode()).hexdigest()))
    return project, sources

def validate_artifact(stage: str, artifact: Artifact, evidence: set[str]):
    for item in artifact.items:
        if not set(item.evidence) <= evidence:
            raise ValueError(f"Unknown evidence for {item.id}")
    if stage not in ("development", "testing") and artifact.files:
        raise ValueError("Only development and testing can propose files")
    if stage in ("development", "testing") and not artifact.files:
        raise ValueError("Implementation/test artifact must contain files")
    for file in artifact.files:
        path = safe_relative(file.path, ALLOWED_OUTPUT)
        if stage == "testing" and path.parts[0] != "tests":
            raise ValueError("Testing agent may only write tests/")
        if SECRET.search(file.content):
            raise ValueError("Possible credential in proposed file")
    if SECRET.search(artifact.model_dump_json()):
        raise ValueError("Possible credential in artifact")

def export_candidate(approved: dict, destination: Path):
    # Only a new directory; never edit source, .git, workflows or existing files.
    files = {}
    for stage in ("development", "testing"):
        artifact = Artifact.model_validate(approved[stage])
        for file in artifact.files:
            safe_relative(file.path, ALLOWED_OUTPUT)
            if file.path in files:
                raise ValueError("Overlapping generated file paths")
            if SECRET.search(file.content):
                raise ValueError("Possible credential in candidate")
            files[file.path] = file.content
    destination.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name, content in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(content)
    return destination
