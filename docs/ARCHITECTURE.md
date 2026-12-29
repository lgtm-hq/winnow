# Winnow Architecture

This document describes module boundaries, layering, and patterns for the `winnow-media`
package. Binding decisions live in
[ADR 0001: API-First Platform, CLI-First Phasing](adr/0001-api-first-platform.md).

## Goals

- Keep business logic in the `winnow/` core package, testable without subprocess or
  HTTP.
- Treat CLI and HTTP API as thin adapters over shared pipeline and service APIs.
- Publish OpenAPI as the stable integration contract for automation and future UI.
- Split code by domain from day one — no grab-bag `utils/` directory.

## Current package layout

The repository ships one Python package (`winnow/`) distributed on PyPI as
`winnow-media`. Only the skeleton below exists today; domain modules listed later are
planned, not implemented.

```text
winnow/
├── __init__.py          # package version
├── _image_open.py       # the one place an image file is opened
├── cli.py               # Click entry point (adapter)
├── exceptions.py        # WinnowError hierarchy
├── py.typed             # PEP 561 typed-package marker
└── models/              # Pydantic v2 domain models (implemented)
    ├── __init__.py      # public re-exports for winnow.models
    ├── config.py        # WinnowConfig stub
    ├── duplicates.py    # DuplicateGroup, DuplicatePair, QualityScore
    ├── enums.py         # HashAlgorithm, SortOrder, MediaCategory, FileAction
    ├── media.py         # MediaFile, MediaMetadata, MediaType
    └── pipeline.py      # PipelineStep, RunMetadata, PipelineResult
```

The CLI exposes `winnow`, `winnow --help`, and `winnow --version` only. No media
workflows, service layer, or HTTP API exist yet.

## Layering model

Winnow uses three layers. Dependency arrows point inward — adapters may call core; core
never imports adapters.

Media workflows enter core through pipeline entrypoints. Pipeline steps orchestrate
domain services, and adapters may call non-workflow service APIs only for narrow
surfaces such as health, config, or report reads. In the target-state diagram below, the
domain modules (`dedup`, `media`, `hash`, `report`) are the service packages.

```mermaid
flowchart TB
  subgraph adapters["Adapters (planned + partial)"]
    CLI["winnow/cli.py"]
    API["winnow/api/ (planned)"]
  end

  subgraph core["Core (partial)"]
    Models["winnow/models/"]
    Services["winnow/*/ services (planned)"]
    Pipeline["winnow/pipeline/ (planned)"]
  end

  subgraph infra["Infrastructure (planned)"]
    FS["winnow/fs/"]
    Config["winnow/config/"]
    Security["winnow/security/"]
  end

  CLI --> Pipeline
  API --> Pipeline
  CLI --> Config
  API --> Config
  Pipeline --> Services
  Pipeline --> Config
  Services --> Models
  Services --> FS
  Services --> Config
  FS --> Security
  Security --> Models
```

Adapters may read `config/` directly for bootstrapping only (loading and validating
settings at startup); domain logic receives configuration through services and the
pipeline rather than reading it ad hoc.

| Layer                    | Responsibility                                      | Must not contain              |
| ------------------------ | --------------------------------------------------- | ----------------------------- |
| Adapters                 | Parsing, routing, presentation, HTTP mapping        | Domain rules, file mutations  |
| Core pipeline + services | Workflow entrypoints, orchestration, dedup, reports | Click options, FastAPI routes |
| Infrastructure           | Config load, path checks, atomic I/O, caches        | Business policy beyond safety |

See [ADR 0001](adr/0001-api-first-platform.md) for phasing: Phase 1 ships CLI + API;
Phase 2 UI talks HTTP only.

## Domain models (implemented)

All shared data shapes use **Pydantic v2**. Settings models are frozen and store
sequences as tuples. Use `winnow.config.with_changes(config, changes)` to validate
dotted keys together and return a new configuration. Enumerations use **`StrEnum` with
`auto()`** so JSON/OpenAPI values stay stable.

| Module                 | Types                                     | Role                              |
| ---------------------- | ----------------------------------------- | --------------------------------- |
| `models/enums.py`      | `HashAlgorithm`, `SortOrder`, …           | Cross-cutting enums               |
| `models/config.py`     | `WinnowConfig`                            | Config surface (loader not wired) |
| `models/media.py`      | `MediaType`, `MediaMetadata`, `MediaFile` | Scanned files + metadata          |
| `models/duplicates.py` | `QualityScore`, `DuplicatePair`, …        | Duplicate detection results       |
| `models/pipeline.py`   | `PipelineStep`, `RunMetadata`, …          | Run lifecycle and aggregates      |

`WinnowConfig` is a schema stub: defaults and validation only. Filesystem loading via
`.winnow-config.yaml` lands in the config epic ([#3][epic-3]).

Models are exported from `winnow.models` for adapters and tests. Prefer importing public
names from there rather than deep submodule paths.

## Exception hierarchy (implemented)

All recoverable failures inherit from `WinnowError` in `winnow/exceptions.py`. Each
error carries structured `ErrorContext` (`operation`, `file_path`, `details`) for
logging and API responses.

```text
WinnowError
├── ConfigError
├── MediaError
├── HashError
├── ImageReadError       # private to _image_open.py; each caller maps it
├── CacheError
├── PipelineError
├── SecurityError
└── DuplicateError
```

Standards (enforced in code review and ADR 0001):

- Catch specific exceptions; never bare `except:`.
- Chain underlying errors with `raise ... from ...` when wrapping.
- Use context managers for files and other resources requiring cleanup.
- Strict mypy with zero `# type: ignore`.

Map domain errors to CLI exit codes or HTTP problem details in adapters only — do not
leak transport concerns into core modules.

## How winnow dates a file

`winnow/media/resolve_date.py` decides a file's capture date from its evidence
([ADR 0003](adr/0003-evidence-model.md)). It is a pure function: it reads no file, no
clock and no host timezone. Each decision names its rule, the observations it used, the
ones it set aside with a reason, and a certainty (CONFIRMED, PROBABLE, WEAK or NONE).
The full rules are in [ADR 0004](adr/0004-capture-date-resolver.md).

Edit, copy, arrival, upload, release, digitizing, recording, container and filesystem
times never date a file. Evidence collected while the file changed dates nothing
(`stale-evidence`). The first rule below with usable evidence fires. The numbers only
show the order; ADR 0004 and the code number the rules as #396 does, so cite a rule by
its id:

1. `exif-original-offset`: EXIF or XMP `DateTimeOriginal` with an offset from the file.
2. `quicktime-creationdate`: `com.apple.quicktime.creationdate` with its offset.
3. `exif-original-wallclock`: `DateTimeOriginal` without an offset, kept as a wall
   clock. A native EXIF original here still outranks a zoned XMP copy.
4. `iptc-xmp-date-created`: IPTC 2:55/2:60 or XMP `photoshop:DateCreated`.
5. `gps-only`: the GPS fix, only when it is the only capture evidence (WEAK).
6. `sidecar-takeout`: Google Takeout `photoTakenTime`, once #402 records a verified
   unique association; until then sidecar dates are hints.
7. `sidecar-xmp`: an XMP sidecar's original or created date, on the same condition.
8. `png-creation-time`: PNG text `Creation Time` (WEAK).
9. `filename-pattern`: a camera file-name pattern, when the policy allows it (WEAK).
10. `undated`: nothing above.

The camera's native EXIF original is the authority for the written date and time: an
embedded XMP copy of the original never replaces it, at any rank. A disjoint zoned copy
is a contradiction. A zoned copy of a naive EXIF original is only an incomparable hint.
Other candidates of one rule must overlap exactly and write the same calendar date,
unless they state the same instant. Candidates that disagree give `conflicting-capture`
and no date. A lower embedded value that disagrees lowers certainty one level. A
disagreeing GPS fix or file name is only a hint, and a reset-like midnight that is
contradicted dates nothing. A wall clock is compared with an instant only as two
representations of one property (two `DateCreated` fields, two originals, or a zoned
EXIF original and its XMP copy), by the readings they write. No timezone is ever
derived. A digitized time is decided separately and never fills the capture date.
Nothing prints decisions yet (#397).

## Planned domain modules

The table maps **planned** package areas to GitHub epics. Paths follow domain names from
ADR 0001; nothing below exists in the tree yet unless noted.

| Planned path            | Epic           | Scope                                         |
| ----------------------- | -------------- | --------------------------------------------- |
| `winnow/config/`        | [#3][epic-3]   | YAML loader, schema, validation               |
| `winnow/security/`      | [#3][epic-3]   | Path validation, symlink policy               |
| `winnow/fs/`            | [#3][epic-3]   | Atomic moves/copies, backup helpers           |
| `winnow/media/`         | [#4][epic-4]   | Format registry, image/video/audio processors |
| `winnow/hash/`          | [#6][epic-6]   | Perceptual hashing, content + metadata cache  |
| `winnow/dedup/`         | [#5][epic-5]   | Hamming grouping, quality comparator          |
| `winnow/pipeline/`      | [#7][epic-7]   | Steps, saga, `PipelineContext`, plugins       |
| `winnow/report/`        | [#8][epic-8]   | SQLite v2 schema, exports, local preview      |
| `winnow/cli/` (package) | [#9][epic-9]   | Subcommands; `cli.py` remains entry point     |
| `winnow/api/`           | [#11][epic-11] | FastAPI app, jobs, OpenAPI export             |

Optional later areas: `winnow/classify/` ([#10][epic-10]), face recognition
([#12][epic-12]), native batch hasher ([#13][epic-13]). Phase 2 web UI ([#14][epic-14])
consumes HTTP only.

### Boundary rules

- `config/` owns loading and merging settings into `WinnowConfig`; it does not scan
  media.
- `media/` extracts metadata and normalizes formats; it does not decide duplicate
  keep/delete policy. Audio and video facts come only from `ffprobe`, started through
  the shared runner in `media/_ffprobe.py` with fixed argument vectors and absolute
  paths. The audio reader (`media/audio.py`) never reads media bytes in Python: it hands
  the file to `ffprobe` without its name, runs each call in its own process group
  bounded in time and output, and reports anything `ffprobe` does not establish as
  unknown (rules in #400 and its amendments).
- `media/` types a file by its content first. Only when no content rule recognises it
  does the extension decide, and that answer comes from the registry's own formats and
  then winnow's versioned extension table (`media/_extension_table.py`), never from the
  host. That table holds only extensions winnow already typed by name, so no extension
  becomes media by name alone. The host's `mimetypes` table, which differs between
  machines and Python versions, is asked only by a registry built with
  `use_mime_fallback=True`, through a private table; importing winnow never changes the
  process-wide `mimetypes` table. The extension signal names the table that answered
  (`table=winnow/1`, `table=registry`, `table=host-mime` or `table=none`) (#464).
- `hash/` computes digests and manages caches; it does not group duplicates.
- `dedup/` compares hashes and scores quality; it does not move files.
- `pipeline/` orchestrates steps and reversible file ops; individual steps delegate to
  domain services.
- `api/` and CLI handlers call the same service functions with typed models — no
  duplicated logic.

## Organize pipeline (planned)

The primary workflow runs five steps. The `PipelineStep` enum in `models/pipeline.py`
defines the contract today:

| Step | Enum value      | Planned responsibility                                               |
| ---- | --------------- | -------------------------------------------------------------------- |
| 1    | `DISCOVERY`     | Walk source roots, apply filters, emit `MediaFile` list              |
| 2    | `METADATA`      | Enrich files via `media/` processors                                 |
| 3    | `SCAN`          | Hash content (`hash/`), dated layout (epic [#7][epic-7] "Execution") |
| 4    | `DEDUPLICATION` | Group duplicates, rank quality, propose actions                      |
| 5    | `REPORTING`     | Persist run metadata, export report artifacts                        |

Naming note: the `SCAN` enum value corresponds to the step epic [#7][epic-7] calls
"Execution"; content hashing itself is scoped by epic [#6][epic-6], and the final split
between steps 3 and 4 is not yet settled.

`PipelineResult` aggregates `RunMetadata`, completed steps, duplicate groups, counts,
and non-fatal error strings. Step implementations will live under
`winnow/pipeline/steps/` (not present yet).

### Command and saga patterns (planned)

Reversible file changes use a **command** pattern (Move, Copy, Delete, CreateDir) plus a
**saga** backed by a SQLite transaction log ([#7][epic-7]). Commands record enough state
to undo; the saga coordinates commit and rollback across steps. File mutations go
through `winnow/fs/` atomic helpers, not ad hoc `shutil` calls in adapters.

### SQLite stores

Every SQLite store (report today; the saga log of [#7][epic-7] and the API job queue of
[#11][epic-11] next) records the schema versions it has applied in a `schema_version`
table, one row per version. `winnow/storage/` is the shared home for this persistence
plumbing: `apply_schema` runs a store's baseline DDL on a fresh database, applies
in-code `Migration` steps one transaction at a time to an older database, and rejects a
database newer than the running build. Migrations are plain SQL tuples kept next to the
store's DDL (`winnow/report/schema.py:MIGRATIONS`); there is no ORM or Alembic. Bumping
a store's schema version means updating the baseline to the new shape **and** appending
the migration that takes the previous version there. Each store wraps `StorageError` in
its own domain error.

### PipelineContext / dependency injection (planned)

`PipelineContext` (planned in `winnow/pipeline/`) is the composition root for a run:
config, caches, hashers, media services, and report writers are constructed once and
passed into steps. This avoids circular imports between CLI subcommands and keeps tests
able to inject fakes without Click or FastAPI.

### Plugin registry and event bus (planned)

Epic [#7][epic-7] adds a plugin protocol and event bus so optional extras (e.g.
`winnow[face]`) register hooks without editing core steps. Plugins initialize in
topological order; events announce step boundaries for metrics and extensions. No plugin
API exists in the repository yet.

## API-first adapters (planned)

The FastAPI layer ([#11][epic-11]) mirrors CLI capabilities:

- Health and config endpoints share `WinnowConfig` models.
- Long-running organize jobs enqueue work executed by the same pipeline entrypoints the
  CLI invokes synchronously.
- Report query routes read the SQLite v2 schema from the report epic.
- OpenAPI schema is exported in CI as a contract test artifact.

Adapters translate transport input/output only. Request bodies and responses reuse
Pydantic models from `winnow/models/` (and generated API wrappers where needed).

## Module dependency diagram (target state)

Solid lines reflect intended dependencies once Phase 1 epics land. Dashed lines are
optional extras.

```mermaid
flowchart LR
  CLI[cli] --> Pipeline
  API[api] --> Pipeline
  Pipeline --> Dedup[dedup]
  Pipeline --> Media[media]
  Pipeline --> Hash[hash]
  Pipeline --> Report[report]
  Report --> Storage[storage]
  Dedup --> Hash
  Dedup --> Media
  Media --> FS[fs]
  Hash --> FS
  Pipeline --> FS
  FS --> Security[security]
  Security --> Models[models]
  Pipeline --> Config[config]
  CLI --> Config
  API --> Config
  Classify[classify] -.-> Media
  Face[face] -.-> Media
  Native[native] -.-> Hash
```

## Adding new code

1. Extend or add Pydantic models under `winnow/models/` when the data shape is shared.
2. Implement domain logic in the appropriate planned module (or a new domain module —
   never `utils/`).
3. Wire orchestration in `winnow/pipeline/` when the change affects run flow.
4. Expose via CLI and/or API only after the service API is stable and tested.
5. Record architectural shifts in a new ADR under `docs/adr/`.

### Size and responsibility

- One responsibility per module. If a module needs section comments to navigate, split
  it.
- Soft ceiling of ~400 lines per module. Docstring-heavy safety-critical modules may
  justify slightly more; argue the exception in review.
- Keep functions within the enforced complexity budgets: mccabe `C901` at most 10, plus
  the `PLR0911`/`PLR0912`/`PLR0913`/`PLR0915` limits enforced by ruff. Decompose by
  default; a targeted `noqa` is acceptable only where decomposition would hurt clarity
  and the inline comment states the justification.
- Tests assert behavior. Do not mirror source data tables into test expectations.

## Related documentation

- [ADR index](adr/README.md)
- [ADR 0001: API-First Platform, CLI-First Phasing](adr/0001-api-first-platform.md)
- [Contributing](../CONTRIBUTING.md)
- [Open issues](https://github.com/lgtm-hq/winnow/issues) and epic labels (`core`,
  `pipeline`, `api`, …)

[epic-3]: https://github.com/lgtm-hq/winnow/issues/3
[epic-4]: https://github.com/lgtm-hq/winnow/issues/4
[epic-5]: https://github.com/lgtm-hq/winnow/issues/5
[epic-6]: https://github.com/lgtm-hq/winnow/issues/6
[epic-7]: https://github.com/lgtm-hq/winnow/issues/7
[epic-8]: https://github.com/lgtm-hq/winnow/issues/8
[epic-9]: https://github.com/lgtm-hq/winnow/issues/9
[epic-10]: https://github.com/lgtm-hq/winnow/issues/10
[epic-11]: https://github.com/lgtm-hq/winnow/issues/11
[epic-12]: https://github.com/lgtm-hq/winnow/issues/12
[epic-13]: https://github.com/lgtm-hq/winnow/issues/13
[epic-14]: https://github.com/lgtm-hq/winnow/issues/14
