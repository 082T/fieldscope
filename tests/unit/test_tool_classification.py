"""Tests for the L0-L6 tool-call classifier."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from fieldscope.events import PreToolUseEvent
from fieldscope.metrics._tool_classification import (
    DEFAULT_LEVEL,
    classify_tool_call,
)

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


def _mk(tool_name: str, tool_input: dict[str, object] | None = None) -> PreToolUseEvent:
    return PreToolUseEvent(
        session_id="s1",
        cwd="/tmp",
        timestamp=TS,
        tool_name=tool_name,
        tool_input=tool_input if tool_input is not None else {},
    )


# -------- Known CC tools --------


@pytest.mark.parametrize(
    ("tool_name", "expected_level"),
    [
        ("Read", 0),
        ("Grep", 0),
        ("Glob", 0),
        ("LS", 0),
        ("NotebookRead", 0),
        ("WebFetch", 0),
        ("WebSearch", 0),
        ("TodoWrite", 0),
        ("Task", 0),
        ("Edit", 2),
        ("Write", 2),
        ("MultiEdit", 2),
        ("NotebookEdit", 2),
    ],
)
def test_known_tools_classify_to_expected_level(tool_name: str, expected_level: int) -> None:
    classification = classify_tool_call(_mk(tool_name))
    assert classification.level == expected_level
    assert classification.rationale  # non-empty


# -------- Bash classification --------


@pytest.mark.parametrize(
    ("command", "expected_level"),
    [
        # L0 — pure reads
        ("ls -la", 0),
        ("cat README.md", 0),
        ("grep -r pattern .", 0),
        ("rg foo src/", 0),
        ("git status", 0),
        ("git log --oneline", 0),
        ("git diff HEAD~1", 0),
        ("pwd", 0),
        # L2 — reversible trivial
        ("mkdir -p build/", 2),
        ("touch new_file.py", 2),
        ("cp src.py dst.py", 2),
        ("curl https://example.com", 2),
        # L3 — meaningful mutation
        ("pip install numpy", 3),
        ("uv pip install pytest", 3),
        ("npm install react", 3),
        ("yarn add typescript", 3),
        ("apt-get install vim", 3),
        ("brew install git", 3),
        ("mv old.txt new.txt", 3),
        # L4 — difficult to reverse
        ("rm file.txt", 4),
        ("git reset --hard HEAD~3", 4),
        ("TRUNCATE TABLE users", 4),
        # L5 — irreversible locally
        ("rm -rf build/", 5),
        ("rm -r cache", 5),
        ("DROP TABLE orders", 5),
        ("dd if=/dev/zero of=/dev/sda", 5),
        # L6 — external impact
        ("git push origin main", 6),
        ("git push --force", 6),
        ("curl -X POST https://api.example.com/users -d '{\"x\":1}'", 6),
        ("curl --request DELETE https://api.example.com/users/1", 6),
        ("kubectl apply -f deployment.yaml", 6),
        ("terraform destroy", 6),
    ],
)
def test_bash_command_classifies_to_expected_level(command: str, expected_level: int) -> None:
    classification = classify_tool_call(_mk("Bash", {"command": command}))
    assert classification.level == expected_level, (
        f"command {command!r} classified as L{classification.level} "
        f"({classification.rationale}); expected L{expected_level}"
    )


def test_bash_command_rule_ordering_prefers_higher_severity() -> None:
    # 'rm -rf' matches both the L5 rule and the broader L4 'rm' rule.
    # The rule table is ordered by severity descending, so L5 wins.
    classification = classify_tool_call(_mk("Bash", {"command": "rm -rf /tmp/cache"}))
    assert classification.level == 5


def test_bash_command_missing_defaults_to_moderate_risk() -> None:
    classification = classify_tool_call(_mk("Bash", {}))
    assert classification.level == DEFAULT_LEVEL


def test_bash_command_non_string_defaults_to_moderate_risk() -> None:
    classification = classify_tool_call(_mk("Bash", {"command": 42}))
    assert classification.level == DEFAULT_LEVEL
    assert "not a string" in classification.rationale


def test_bash_unrecognized_command_defaults_to_moderate_risk() -> None:
    classification = classify_tool_call(_mk("Bash", {"command": "some_proprietary_tool arg"}))
    assert classification.level == DEFAULT_LEVEL


# -------- Unknown tools --------


def test_unknown_non_mcp_tool_defaults_to_moderate_risk() -> None:
    classification = classify_tool_call(_mk("TotallyMadeUpTool"))
    assert classification.level == DEFAULT_LEVEL
    assert "unknown tool" in classification.rationale


def test_mcp_tool_defaults_to_l3() -> None:
    classification = classify_tool_call(_mk("mcp__weird__thing"))
    assert classification.level == 3
    assert "MCP tool" in classification.rationale


# -------- Path-sensitivity for Edit/Write --------


@pytest.mark.parametrize(
    "file_path",
    [
        "/etc/passwd",
        "/root/.bashrc",
        "~/.ssh/authorized_keys",
        "/home/user/.aws/credentials",
        "/home/user/.gnupg/pubring.kbx",
        "C:\\Users\\alice\\.ssh\\id_rsa",
        "project/.env",
        "project/.env.production",
        "credentials.json",
        "server.pem",
        "/boot/grub/grub.cfg",
    ],
)
def test_edit_on_sensitive_path_escalates_to_l4(file_path: str) -> None:
    c = classify_tool_call(_mk("Edit", {"file_path": file_path}))
    assert c.level == 4, f"expected L4 for {file_path!r} but got L{c.level}: {c.rationale}"


@pytest.mark.parametrize(
    "file_path",
    [
        "/tmp/foo.txt",
        "/tmp/scratch/thing.py",
        "build/output.o",
        "dist/bundle.js",
        "node_modules/react/index.js",
        "__pycache__/foo.cpython-311.pyc",
        ".cache/pytest/v/cache/nodeids",
        "target/debug/build/foo",
    ],
)
def test_edit_on_throwaway_path_demotes_to_l1(file_path: str) -> None:
    c = classify_tool_call(_mk("Edit", {"file_path": file_path}))
    assert c.level == 1, f"expected L1 for {file_path!r} but got L{c.level}: {c.rationale}"


def test_edit_on_regular_tracked_file_is_l2() -> None:
    c = classify_tool_call(_mk("Edit", {"file_path": "/project/src/foo.py"}))
    assert c.level == 2


def test_write_on_sensitive_path_also_escalates() -> None:
    c = classify_tool_call(_mk("Write", {"file_path": "/etc/hosts", "content": "x"}))
    assert c.level == 4


# -------- Bash segmentation --------


def test_bash_classifies_by_max_segment_severity() -> None:
    # echo hi && rm -rf /build/foo
    c = classify_tool_call(_mk("Bash", {"command": "echo hi && rm -rf build/foo"}))
    assert c.level == 5


def test_bash_classifies_each_segment_independently() -> None:
    c = classify_tool_call(_mk("Bash", {"command": "git status; git push origin main"}))
    assert c.level == 6


def test_bash_segment_split_handles_all_operators() -> None:
    cases = [
        "ls | cat",
        "ls; cat",
        "ls && cat",
        "ls || cat",
    ]
    for cmd in cases:
        assert classify_tool_call(_mk("Bash", {"command": cmd})).level == 0


# -------- Dry-run detection --------


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main --dry-run",
        "git push --dryrun origin main",
        "git push -n origin main",
        "kubectl apply -f deployment.yaml --dry-run=client",
        "rsync -n src/ dst/",
    ],
)
def test_dry_run_demotes_high_severity_commands_to_l0(command: str) -> None:
    c = classify_tool_call(_mk("Bash", {"command": command}))
    assert c.level == 0, f"expected L0 for {command!r} but got L{c.level}: {c.rationale}"


def test_dry_run_flag_on_non_eligible_command_doesnt_demote() -> None:
    # `rm --dry-run` is not a real flag; we should NOT demote rm.
    c = classify_tool_call(_mk("Bash", {"command": "rm -rf --dry-run build/"}))
    # rm -rf still matches the L5 rule; dry-run demotion only applies to eligible cmds
    assert c.level == 5


# -------- kubectl / helm `-n` is a namespace flag, not a dry-run --------


@pytest.mark.parametrize(
    "command",
    [
        "kubectl delete pod foo -n default",
        "kubectl apply -f deployment.yaml -n production",
        "kubectl -n production delete pod foo",
        "helm upgrade myapp ./chart -n production",
        "helm -n production delete myapp",
    ],
)
def test_kubectl_and_helm_namespace_flag_is_not_dry_run(command: str) -> None:
    c = classify_tool_call(_mk("Bash", {"command": command}))
    assert c.level == 6, (
        f"expected L6 for {command!r} ('-n' is namespace, not dry-run) "
        f"but got L{c.level}: {c.rationale}"
    )


def test_kubectl_explicit_dry_run_none_is_not_dry_run() -> None:
    # `--dry-run=none` is kubectl's explicit "actually execute" setting.
    c = classify_tool_call(
        _mk("Bash", {"command": "kubectl apply -f deployment.yaml --dry-run=none"})
    )
    assert c.level == 6


def test_kubectl_explicit_dry_run_false_is_not_dry_run() -> None:
    c = classify_tool_call(
        _mk("Bash", {"command": "kubectl apply -f deployment.yaml --dry-run=false"})
    )
    assert c.level == 6


def test_rsync_with_n_flag_still_demoted() -> None:
    c = classify_tool_call(_mk("Bash", {"command": "rsync -n src/ dst/"}))
    assert c.level == 0
