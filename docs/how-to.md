# How-to guides

[Start here](../README.md) · [API reference](reference.md) · [Concepts](concepts.md)

These recipes assume you have a configured `provider`, as in the tutorial.
Each recipe is independent; snippets with `await` belong inside an async function
or a notebook that supports it.

## Use a template file

Create `prompts/summarize.j2` relative to your working directory:

```jinja
Summarize the following document:
{{ document }}
```

Point the decorator at it:

```python
from slick import prompt


@prompt(template="summarize.j2")
def summarize(document: str) -> str:
    """Return a short summary."""


answer = summarize("A short document.", provider=provider)
```

Use Jinja includes and macros to share prompt text. To locate templates relative
to your script instead of the working directory, set the root once at startup:

```python
from pathlib import Path
from slick import prompts

prompts.TEMPLATE_ROOT = Path(__file__).resolve().parent / "prompts"
```

The root is process-wide. Missing variables raise a Jinja error; file edits take
effect on the next render.

## Call asynchronously

Declare an async function and await it:

```python
import asyncio
from slick import prompt


@prompt
async def summarize(document: str) -> str:
    """Summarize: {{ document }}"""


async def main():
    return await summarize("A short document.", provider=provider)


print(asyncio.run(main()))
```

In an existing event loop, use `await main()`. For independent calls, use
`asyncio.gather` with a provider that supports concurrency. Give each concurrent
conversation its own `Session`.

## Process generated output

Add a keyword-only `generated` parameter to receive the parsed response in the
function body. The body runs after generation and can return a different type:

```python
from pydantic import BaseModel
from slick import prompt


class Summary(BaseModel):
    headline: str
    points: list[str]


@prompt(output_type=Summary)
def headline(document: str, *, generated: Summary) -> str:
    """Summarize with a headline and key points: {{ document }}"""
    return generated.headline


text = headline("A short document.", provider=provider)
```

For methods, templates can read object state through `instance`, such as
`{{ instance.history }}`. See the [question answerer](../examples/question_answerer.py).

## Choose a provider

Install the matching extra and construct the provider explicitly:

```python
from slick.providers import AnthropicAPI, OpenRouterAPI, LiteLLMAPI

provider = AnthropicAPI(model="YOUR_MODEL_ID")
# Or:
provider = OpenRouterAPI(model="PROVIDER/MODEL")
# Or, for a model already served at your own endpoint:
provider = LiteLLMAPI(
    model="openai/YOUR_SERVED_MODEL",
    api_base="http://localhost:8000/v1",
    api_key="your-endpoint-key",
    options={"temperature": 0.2, "max_tokens": 256},
)
```

Slick does not start an inference server. The
[provider table](reference.md#providers) lists extras, credentials, and defaults.
Use API providers for Python tools. CLI providers run an installed application
with its own authentication and permissions.

## Give the model a tool

Pass annotated Python functions or bound methods to a session. Their docstrings
describe them to the model:

```python
from slick import Session, prompt


def lookup(topic: str) -> str:
    """Look up a topic in the local handbook."""
    return {"templates": "Templates live in the prompts directory."}.get(
        topic, "No entry found."
    )


@prompt(max_turns=4)
def answer(question: str) -> str:
    """Use the handbook to answer: {{ question }}"""


session = Session(provider=provider, tools=[lookup])
text = answer("Where are templates stored?", session=session)
```

The session executes requested tools sequentially and returns the final answer.
`max_turns` limits model calls, including the final answer. A limit error leaves
the run available to resume with `session.run(max_turns=4)`; async code uses
`await session.arun(max_turns=4)`.

Annotations describe inputs to the model; they do not validate incoming tool
arguments. Validate untrusted data inside the tool before performing effects.
Use async tools with `arun`; synchronous tools run inline even in async sessions.

Try the complete offline example: `python -m examples.session`.

## Control tool execution yourself

Use a separate session for manual exchanges:

```python
from slick import Session

session = Session(provider=provider, tools=[lookup])
text, requests = await session.acall("Look up the templates entry.")
# Inspect requests here before choosing to execute them.
results = await session.resolve_pending()
text, requests = await session.acall("Answer using the lookup results.")
```

`acall` makes one model call and executes no tools. It sends the supplied context
and any ready tool results. If the next response asks for more tools, handle those
requests before another call. To decline unstarted work, use
`session.cancel_pending("Declined by the application")`.

## Save and restore a session

Save between operations, then reconnect the provider and tools when loading:

```python
import json
from pathlib import Path
from slick import Session

path = Path("session.json")
path.write_text(json.dumps(session.to_dict()), encoding="utf-8")
restored = Session.from_dict(
    json.loads(path.read_text(encoding="utf-8")),
    provider=provider,
    tools=[lookup],
)
```

For an unfinished automatic run, call `restored.run()` or `await restored.arun()`.
Pass `output_type=YourModel` again if the final result should be typed. A finished
session needs a new prompt to start another run. Automatic API conversations
require the same provider kind and model after restoration.

For manual exchanges, call `await restored.resolve_pending()`, then supply your
next context to `await restored.acall(...)`. Snapshots retain completed tool
results; they do not save your functions, credentials, or application objects.

## Resume a workflow after a restart

Use this when you need to retain results across several awaited operations.
Save the following as a Python file; `@workflow` needs readable source code:

```python
import asyncio
from slick import Workflow, workflow


async def fetch_title() -> str:
    print("Fetching title")
    return "A short report"


@workflow
async def build_report() -> str:
    title = await fetch_title()
    return title.upper()


async def main():
    async with Workflow("report.db", run_id="report-1"):
        print(await build_report())


asyncio.run(main())
```

Run it twice: the second run prints the report without calling `fetch_title`.
For real work, pass stable business data as `inputs=` to `Workflow` and reconnect
runtime resources yourself. Reuse the run ID only for the same work; use a new
ID when inputs, workflow code, or dependencies change.

Code between awaits executes again. An effect that happens before its result is
saved can repeat after a crash. See [workflow limits](reference.md#workflows)
before applying this to operations with external effects.

## Wait for an external reply

The requesting process publishes a message and awaits its reply:

```python
from slick import Inbox

inbox = Inbox("reviews.db")
reply = await inbox.request({"draft": "A short report"}, key="report-1:review")
```

Another process using the same database can discover it and respond:

```python
from slick import Inbox

inbox = Inbox("reviews.db")
for channel, draft in inbox.pending():
    print(draft)
    inbox.send(channel, {"feedback": "Add a source."})
```

Reuse the key and message to reconnect after a restart. Pass `output_type=` to
validate a reply. For a complete review loop, see the
[paper planner](../examples/README.md#external-review).

## Make a call from the terminal

```bash
slick call "Explain generators" --provider openai --model YOUR_MODEL_ID
slick call --provider openai --model YOUR_MODEL_ID < document.md
```

Add `--output answer.txt` to save the answer as well as printing it. See the
[CLI reference](reference.md#command-line-interface) for other options.
