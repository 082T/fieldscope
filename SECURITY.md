# Security policy

## Supported versions

`fieldscope` is pre-alpha (0.0.x). Only the latest released version is
considered supported; security patches will land as patch releases on
whichever minor version is current when the issue is reported.

## Reporting a vulnerability

Please **do not open public issues** for security problems.

Email the maintainer at **rokotorbarina9@gmail.com** with:

- A description of the issue and its potential impact.
- A minimal reproduction (ideally one of the fieldscope fixtures or a
  trimmed real session).
- Any suggested mitigation.

You can expect an acknowledgement within 72 hours and a resolution
plan within 7 days. We will credit you in the GitHub release notes
unless you request otherwise.

## Scope

`fieldscope` reads untrusted hook payloads and session JSON files from
disk. The security-relevant surface is:

- **`fieldscope hook capture`** — reads JSON from stdin and writes to
  the user's chosen `--session-dir`. Malformed payloads should be
  rejected with a `SchemaError`, not persisted.
- **`Session.from_log` / `Session.from_jsonl`** — these parse
  untrusted JSON. Deeply nested or oversized inputs should raise a
  `SchemaError` or `SessionError`, not crash or hang the interpreter.
- **`fieldscope aggregate` / `fieldscope report`** — operate on files
  already on disk; a malicious report file should not escalate into
  code execution.

The library has **no** network surface, no subprocess execution, no
`eval`/`exec`, and no dynamic code loading.

### Known threat-model caveats

- **`SilentAssumption` dereferences `transcript_path` from untrusted
  session JSON.** If an attacker crafts a session file with
  `transcript_path` pointing at a sensitive on-disk location,
  `fieldscope report` will attempt to open and parse that file. The
  parser is a tolerant JSONL reader with no `eval`/exec surface, and
  resulting `MetricResult` details carry only the **basename** of the
  path (never the resolved absolute path) and the failure *type*
  (never the exception message), so attacker-chosen paths are not
  echoed back in shared reports. The file contents are still read on
  the local filesystem, so running `fieldscope` on untrusted session
  JSON should be treated the same way as running any JSON parser on
  untrusted input: scope the working directory, and avoid elevated
  privileges. A future release will add an opt-in allowlist
  (`--allow-transcript-root`) to refuse paths outside a safe prefix.
