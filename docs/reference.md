# API reference

[Start here](../README.md) · [How-to guides](how-to.md) · [Concepts](concepts.md)

Import core APIs from `slick`, concrete providers from `slick.providers`, and
tool preparation helpers from `slick.tools`.

- [Prompts](#prompts)
- [Providers](#providers)
- [Tools](#tools)
- [Sessions](#sessions)
- [Errors](#errors)
- [Command-line interface](#command-line-interface)
- [Workflows](#workflows)
- [Inbox](#inbox)

## Prompts

### `prompt(fn=None, *, template=None, output_type=None, max_turns=20)`

Decorator; supports `@prompt` and `@prompt(...)` on functions and methods.

| Parameter | Meaning |
| --- | --- |
| `template` | File under `slick.prompts.TEMPLATE_ROOT`. When omitted, use the function's docstring as Jinja. |
| `output_type` | Pydantic-compatible type for generated output. `None` returns raw text. Independent of the function's return annotation. |
| `max_turns` | Positive integer limiting model calls when using a session. Default: `20`. |

Call the decorated function with exactly one of `provider=` or `session=`:

```python
result = summarize(document, provider=provider)
result = await async_summarize(document, session=session)
```

`def` uses `provider.call` or `session.run`; `async def` uses `provider.acall`
or `session.arun`. Slick does not bridge unsupported sync/async modes.
With `provider=`, make one call and discard returned tool requests. With
`session=`, run the tool conversation and parse its final answer.

Function arguments and defaults become template variables. A bound instance is
available as `instance`. `provider`, `session`, and `generated` are reserved;
declare `generated` only as a keyword-only parameter, and never supply it yourself.

For a supplied `output_type`, the template receives `schema` and `output_format`.
The decorator appends JSON instructions unless the rendered prompt already
contains `# Output Format`. The response is parsed before the body executes.
Returning `None` or `...` passes the generated value through; any other body
result replaces it. Exceptions propagate without automatic repair or retries.

`function.render(*args, **kwargs)` renders without executing the provider or body.
For an async declaration, await it. For a bound method, supply the instance
explicitly to `.render`, for example `await Planner.assess.render(planner, paper)`.

### `render(template, /, **variables) -> str`

Render a template file without a model call or schema injection. Jinja includes,
macros, imports, and inheritance share the same root. Missing variables raise
`jinja2.UndefinedError`; missing files raise `jinja2.TemplateNotFound`.
Leading and trailing whitespace is stripped.

`slick.prompts.TEMPLATE_ROOT` defaults to `Path("prompts")`, relative to the
working directory. It is process-global and read on each render.

### `Prompt(template)`

Store a template filename. `Prompt("answer.j2")(**variables)` is equivalent to
`render("answer.j2", **variables)`. Construction does not read the file; calling
it renders synchronously. `provider` and `output` are ordinary template variables
here, with no execution or file-writing behavior.

### `parse(text, returns=str)`

For `str`, return text unchanged. For other Pydantic-compatible types, validate
JSON and return the typed value. Does not extract JSON from Markdown or repair it.

```python
from slick import parse

assert parse("[1, 2]", list[int]) == [1, 2]
assert parse("hello") == "hello"
```

## Providers

| Class | Installation extra | Credentials |
| --- | --- | --- |
| `OpenAIAPI(model, ...)` | `slick-ai[openai]` | `OPENAI_API_KEY` via the SDK |
| `AnthropicAPI(model, ...)` | `slick-ai[anthropic]` | `ANTHROPIC_API_KEY` via the SDK |
| `OpenRouterAPI(model, ...)` | `slick-ai[openai]` | `api_key=` or `OPENROUTER_API_KEY` |
| `LiteLLMAPI(model, ...)` | `slick-ai[litellm]` | `api_key=` or the selected provider's environment credentials |
| `CodexCLI(...)`, `ClaudeCLI(...)` | Base `slick-ai` | Installed CLI's authentication |

`slick-ai[api]` installs both OpenAI and Anthropic SDKs. The LiteLLM extra requires
Python 3.10–3.14 and selects LiteLLM 1.100.x. SDK imports are deferred until calls.
API model IDs are required and passed through; Slick has no model catalog.

### API configuration

`OpenAIAPI` and `AnthropicAPI` accept keyword-only `timeout=60`,
`max_output_tokens=2048`, and `max_retries=0`. `OpenRouterAPI` accepts those
and `api_key=None`; an explicit key takes precedence over the environment.
It uses the OpenAI SDK with the OpenRouter endpoint; model IDs are supplied
in OpenRouter's `PROVIDER/MODEL` form.

`LiteLLMAPI` accepts keyword-only `api_base=None`, `api_key=None`, `timeout=60`,
`max_retries=0`, and `options=None`. It calls the LiteLLM SDK in-process and
does not start a proxy or inference server. Use `options` for settings such as
`temperature` and `max_tokens`; no output token limit is set by default.
Options override request defaults, then explicit `api_base` and `api_key` win.
Options are passed through without copying or validation; keep them compatible
with a non-streaming, single-response call.

OpenAI, Anthropic, and OpenRouter calls create and close SDK clients per request.
LiteLLM manages its own clients and SDK state. `max_retries` controls SDK retries;
Slick does not add a retry loop.

### Single calls

All built-in providers inherit `Provider`:

```python
text, requests = provider.call(context, tools=None, tool_results=None)
text, requests = await provider.acall(context, tools=None, tool_results=None)
```

`context` is text. `tools` is a list of functions, bound methods, or `Tool`
objects. `tool_results` is a list of result dictionaries. Both are keyword-only.
Calls return `(str, list[ToolRequest])` and retain no history. They extract
available text and tool requests; a single call can return partial text.

`provider.prompt(prompt, /, *, output_type=None, tools=None, tool_results=None,
**variables)` and async `aprompt(...)` render a `Prompt`, call once, and return
`(parsed_value, requests)`. A supplied output type provides `schema` to the
template but does **not** append format instructions. Include them explicitly:

```jinja
Extract the numbers from {{ document }}.
Return only JSON matching {{ schema | tojson }}.
```

With `output_type=None`, text passes through unchanged. These methods neither
execute nor track tool requests.

For a custom provider, implement `call` and/or `acall` returning `(text, requests)`.
Support `tools=` and `tool_results=` for sessions or inherited prompt methods.
Inheritance is optional; subclass `Provider` to reuse `prompt`/`aprompt`.
`identity()` returns `{"provider": self.provider, "model": self.model}` and
requires those attributes; ordinary custom calls do not need it.

API providers also expose `turn`/`aturn`, with the same tool arguments plus
`continuation=None`. These return `text`, `requests`, `status`, and `continuation`
in a dictionary. Status is `tools`, `continue`, `complete`, or `incomplete`.
`Session.run/arun` manages this protocol, preserving native messages and opaque
continuation fields. Continuation requires the same provider identity and model.

### CLI configuration

`Command(command, model=None, timeout=3600, *, workdir=None)` sends context on
stdin and reads stdout. Commands use shell-style argument splitting without
starting a shell. `CodexCLI(command="codex", **kwargs)` and
`ClaudeCLI(command=..., **kwargs)` accept the same configuration; omitting `model`
uses the CLI's default.

`call`/`acall` return `(final_text, [])` and ignore Python tools and tool results.
`execute(prompt, workdir=None, sandbox="read-only")` and async `aexecute(...)`
return `ExecutionResult` with string attributes `final_message` and `transcript`.
Per-call `workdir` overrides the configured directory. Codex extracts the last
agent message from its JSONL output; Command and Claude return stdout.

Codex receives the `sandbox` flag. Claude ignores that argument: its default
command is `claude -p --output-format text --permission-mode bypassPermissions`.
Supply a different `command=` when you need different Claude permissions.
Generic `Command` also does not enforce a sandbox.

Async timeout or cancellation kills and reaps the subprocess; on POSIX it also
targets its process group. Cancellation propagates. Timeout and nonzero exit
raise `ProviderError`.

## Tools

`@tool`, `@tool()`, or `@tool(name=None, description=None)` wraps a function as
a `Tool`. Defaults come from the function's name and docstring. The wrapper is
invoked through `.invoke` or `.ainvoke`, not a direct function call.

`Tool(function, *, name, description)` requires explicit metadata.
`prepare_tools(functions)` in `slick.tools` returns a dictionary keyed by tool
name; existing wrappers are retained, and the last duplicate name wins.
Preparation builds schemas without executing the functions.

| Member | Behavior |
| --- | --- |
| `name`, `description` | Model-facing metadata. |
| `parameters` | A detached JSON Schema derived from function annotations. |
| `invoke(arguments)` | Call a sync function once with `**arguments`; return serialized text. |
| `await ainvoke(arguments)` | Await an async function or run a sync function inline. |

Arguments are not validated or converted by the wrapper. Nested dictionaries
remain dictionaries; return annotations are not enforced. String results pass
through, and other values use Pydantic's JSON serialization. A serialization
failure occurs after execution and does not undo effects.

### Tool dictionaries

`ToolRequest` and `ToolResult` are TypedDict annotations for these ordinary values:

```python
request = {"id": "lookup-1", "name": "lookup", "arguments": {"topic": "templates"}}
result = {"request": request, "content": "Templates live in prompts/.", "is_error": False}
```

`ToolRequest.arguments` may also hold a raw JSON string. Optional `argument_error`
records a decoding failure. `slick.tools.make_request(id, name, raw)` decodes
string arguments and retains malformed JSON with that error. `ToolResult.content`
is already serialized text; do not encode it again. `is_error` defaults to false
when omitted. Direct provider calls do not enforce uniqueness or validate these
dictionaries.

## Sessions

`Session(*, provider=None, tools=None)` registers tools and owns conversation
data. All operations on an instance must be sequential.

| Method | Result and behavior |
| --- | --- |
| `run(prompt=None, /, *, output_type=None, max_turns=20, **variables)` | Run a sync tool conversation; return the final parsed value. Requires sync tools. |
| `await arun(...)` | Async equivalent; supports async and sync tools. |
| `await acall(context, *, provider=None)` | One call returning `(text, requests)`; sends exactly the context supplied and ready results. |
| `prompt(prompt, /, *, output_type=None, provider=None, **variables)` | Render a `Prompt`, call once synchronously, record, then return `(parsed_value, requests)`. |
| `await aprompt(...)` | Async equivalent of `prompt`. |
| `await resolve(request)` | Execute a matching current request, or return its recorded result. |
| `await resolve_pending()` | Execute outstanding requests sequentially; return newly produced results. |
| `cancel_pending(reason)` | Mark unstarted work as failed without executing it; return those results. Reason must be nonblank. |
| `to_dict()` | Return a detached JSON-compatible snapshot between operations. |
| `Session.from_dict(data, *, provider=None, tools=None)` | Validate and restore a snapshot, binding the supplied live resources. Performs no calls or tool execution. |

`run`/`arun` accept a `Prompt` with variables or rendered text without variables.
For raw text, `output_type` controls parsing only: include format instructions
yourself. For a `Prompt`, it also supplies `schema` to the template.

Automatic runs execute tools and continue until a final answer. Only that answer
is parsed. `max_turns` is a positive integer limiting additional model calls,
not tools. Budget exhaustion raises `RuntimeError`, leaving the last turn's
tools unexecuted. Omit `prompt` to resume; supply `output_type` again if needed.
Failed final parsing retains the response; resume without an output type to
retrieve the raw text. Incomplete native responses raise `RuntimeError` instead
of returning partial answers. Inspect history before deciding how to recover.

Manual methods do not execute tools or replay history. Resolve or cancel pending
requests before the next call. Ready results are marked submitted only after a
response is recorded. A per-call `provider=` override affects that manual call
only. Manual prompt methods record the raw response before parsing, so a parsing
error leaves history and pending tools accessible.

Tool errors become error results. Async tool cancellation records an interrupted
result and propagates, leaving later requests pending. Resolving a request again
does not repeat completed work within the current exchange.

| Property | Contents |
| --- | --- |
| `history` | Detached list of exchanges: `context`, `text`, and `work`. Each work item has `request`, `result` (or `None`), and `submitted`. |
| `pending_requests` | Detached list of current requests without results. |
| `ready_results` | Detached list of completed results awaiting submission. |
| `tools` | Fresh list of registered `Tool` objects. |

Snapshots contain `history` and optional native `continuation` and pending `run`
state. They exclude live resources and arbitrary application state. Reconnect the
same API provider kind/model to resume a native conversation. Snapshot validation
rejects unknown fields and inconsistent work records.

## Errors

| Error | Meaning |
| --- | --- |
| `pydantic.ValidationError` | Generated output, a restored snapshot, or a typed inbox reply failed validation. |
| Jinja exceptions | Missing variables, missing files, or invalid template syntax. |
| `ProviderError` | API request/decoding failure or CLI timeout/nonzero exit; underlying exceptions are retained as causes where applicable. |
| `ToolError` | Definition, execution, or result serialization failure. Attributes: `name`, `phase`; original exception retained as cause where applicable. |
| `WorkflowError` | Unsupported workflow, incompatible replay, or an already-owned run. Subclass of `ValueError`. |
| `TypeError`, `ValueError` | Invalid arguments, missing execution resources, or unresolved tool work. |
| `RuntimeError` | Overlapping session operations, turn limit, or incomplete automatic conversation. |

`PromptError` remains exported but the current decorator does not raise it when
a direct provider call returns tool requests; it discards those requests.

## Command-line interface

```text
slick --version
slick call [PROMPT] --provider {openai,anthropic,openrouter,litellm,codex,claude}
           [--model MODEL] [--api-base URL] [--output PATH]
```

Omitting `PROMPT` reads stdin. API providers require `--model`; CLI models are
optional. `--api-base` is supported only with `litellm`. Responses print to stdout;
`--output` also writes UTF-8 text, creating parent directories. Empty input,
configuration errors, handled provider failures, and returned tool requests exit
with status `2`. Successful calls exit with `0`.

## Workflows

`@workflow` marks an async function for replay inside
`async with Workflow(path, *, run_id, inputs=None, version="1")`.
Outside a context, the function executes normally. Source must be readable, and
`@workflow` must be the decorator closest to the function definition.

`path` is a persistent SQLite file. `run_id` and `version` are nonblank strings.
`inputs` contains JSON-serializable business data, not live providers. Reopening
a run requires matching inputs and version; changes require a new run ID.

Completed awaited calls return saved results; unfinished calls execute. Return
annotations restore typed results. Unannotated results must be JSON-native.
`Inbox.request` uses its `output_type` and receives a stable key automatically.
Session arguments and bound Session methods save snapshots with results.
`Session.arun` checkpoints individual model turns and tools. Other object
mutations and sessions hidden in object attributes are not automatically restored.

Supported bodies include assignments, expressions, `if`, ordinary `for`/`while`,
`break`, `continue`, `return`, `raise`, and direct awaited async function calls.
Nested definitions, comprehensions, generators, `try`/`with`, async iteration,
and nested await expressions are unsupported. For parallel work, await an
ordinary async helper that performs it; the helper's final result is one checkpoint.

Replay reruns code between awaits, so it must be deterministic. External effects
belong inside awaited operations and need their own idempotency when repetition
would be harmful. Changed workflow source or recorded output schemas are rejected;
template and helper changes need an application-owned version policy. Only one
local worker can own a run. Journals and adjacent lock files are retained.

## Inbox

`Inbox(path, *, poll_interval=0.1)` exchanges JSON through a persistent local
SQLite file. The path cannot be empty or `:memory:`; the interval must be finite
and positive. Processes share a database file, not a network service.

| Method | Behavior |
| --- | --- |
| `await request(message, *, output_type=None, key=None)` | Publish and wait for a retained reply; optionally validate it. A stable key reconnects to the same message/reply. |
| `pending()` | List `(reply_endpoint, decoded_message)` pairs for unanswered requests, oldest first; does not claim or consume them. |
| `send(channel, message)` | Send JSON or a Pydantic model to the opposite endpoint. |
| `new_channel()` | Create a channel and return one endpoint address. |
| `peer(channel)` | Return the opposite endpoint address. |
| `await recv(channel)` | Consume this endpoint's oldest message and return decoded JSON. |

For keyed requests, different content under the same key raises `ValueError`.
Reuse the output type on recovery. The first reply wins; identical resubmission
is harmless, while a conflicting reply raises `ValueError`. Invalid typed replies
are retained as rejected submissions, reopen the request, and raise
`ValidationError`. Cancellation leaves published requests available to responders.

Ordinary `recv` messages are removed on receipt, with no acknowledgement or
redelivery. A waiting cancellation does not consume a message. Apply a deadline
with `asyncio.wait_for`. Save channel addresses yourself; retained requests and
replies have no automatic expiry.
