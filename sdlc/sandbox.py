"""Explicitly requested fixed test command in an isolated Docker container."""
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from .policy import export_candidate

def run_tests(approved, testing_draft, timeout=90):
    with tempfile.TemporaryDirectory() as directory:
        candidate = export_candidate({**approved, "testing": testing_draft}, Path(directory)/"candidate")
        name = "agentic-sdlc-" + uuid.uuid4().hex
        args = ["docker", "run", "--name", name, "--rm", "--pull=never", "--network=none",
                "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--pids-limit=64", "--memory=256m", "--cpus=1", "--user=65534:65534",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
                "--mount", f"type=bind,src={candidate},dst=/work,readonly",
                "-w", "/work", "-e", "PYTHONDONTWRITEBYTECODE=1",
                "python:3.12-slim", "python", "-m", "unittest", "discover", "-s", "tests", "-v"]
        candidate.chmod(0o755)
        for entry in candidate.rglob("*"):
            entry.chmod(0o755 if entry.is_dir() else 0o644)
        command = "python -m unittest discover -s tests -v (isolated Docker)"
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
            return {"exit_code": 124, "output": "Test timeout", "command": command}
        output = result.stdout + result.stderr
        # unittest exits 0 on an empty suite, which is not useful execution evidence.
        code = result.returncode or (0 if re.search(r"Ran [1-9][0-9]* tests? in", output) else 1)
        return {"exit_code": code, "output": output[-16000:], "command": command}
