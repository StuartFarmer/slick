# Changelog

All notable changes to this project will be documented in this file.

## [0.3.0] - 2026-09-11

### Added
- `Session` for bounded tool conversations, typed results, interaction history,
  and snapshots, with native provider continuation where supported.
- SQLite-backed `Inbox` request/reply channels and `@workflow`/`Workflow` for
  recording awaited operations and recovering interrupted workflows.
- OpenAI, Anthropic, OpenRouter, LiteLLM, Codex CLI, and Claude CLI providers
  behind explicit provider instances; API SDKs are optional extras.
- Ordinary Python functions and bound methods as tools, plus `@tool` and `Tool`
  for explicit tool metadata and invocation.
- Prompting-pattern examples, a paper planner with review and revision, and a
  coding harness with workspace tools, checks, repair budgets, and a Textual UI.
- A README quick start demonstrating a typed paper-to-plan function.

### Changed
- `@prompt` generates before running its Python body. `output_type=` controls
  parsing; optional keyword-only `generated` receives the validated result.
  Calls require exactly one of `provider=` or `session=`.
- Providers return `(text, tool_requests)`. `Prompt`, `render`, and `parse`
  remain independently usable rendering and validation operations.
- Examples use decorators and Session bookkeeping while keeping retrieval,
  validation, state changes, and orchestration in ordinary Python.
- Coding harness version-2 saves retain conversation data without replaying tools.

### Removed
- Legacy model/provider aliases, registry commands, and implicit provider selection.
- Prompt caching, logging, output-file handling, and automatic parse repair.
- Decorator inspection attributes `.source()`, `.template_name`, and `.returns`;
  `.render()`, function annotations, and docstrings remain available.

## [0.2.0]

Rewritten around one primitive: a prompt is a typed Python function whose
docstring is a Jinja template.

### Added
- `@prompt` (`slick.prompts`): parameters as template variables, a Jinja
  template file as the prompt, return annotation as the output contract, body as
  optional computed context. Structured returns via `pydantic.TypeAdapter` with
  a `{{ output_format }}` schema slot and a parse-and-repair loop.
- `@prompt(template="name.md.j2")` resolves against `TEMPLATE_ROOT` (default
  `prompts/`), so `{% include %}` and friends compose across files and the
  docstring is free to be documentation. Templates load per call, so editing one
  needs no restart. Omitting `template=` keeps the docstring as the template.
  Inspect either with `.source()` and `.template_name`.
- Content-addressed run logging under `LOG_DIR`, doubling as a cache.
- CLI-backed models (`slick.models`): `ClaudeModel`, `CodexModel`, and default
  resolution via `set_default()` / `$SLICK_BACKEND` / `$SLICK_MODEL`.
- `slick model` and `slick call` CLI commands.

### Removed
- `llm_step` / `llm_step_async` and the LangChain dependency. Both were broken:
  the provider factory's result was discarded and `ChatOpenAI` rebuilt
  unconditionally, so every call went to OpenAI; and Pydantic returns raised
  `TemplateSyntaxError` because `str.format` brace-escaping was applied to a
  Jinja template. Structured output, parsing, and repair now live in `@prompt`,
  which is what LangChain was there for.
- `slick.providers` (7 provider classes) — unreachable from the above bug, and
  superseded by `Model.call(prompt) -> str` as the whole model interface.
- `slick.config` — TOML/user/project config layers that were stub `return {}`.
- `slick models list|providers|set-default|show-default|test`. `set-default`
  could not work: it mutated in-memory state and the process then exited.
- Streaming. It defaulted to on and wrote to stdout from library code.

## [0.1.0] - Initial release
- Initial project scaffolding
