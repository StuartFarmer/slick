# Concepts

[Start here](../README.md) · [How-to guides](how-to.md) · [API reference](reference.md)

## Render, call, parse

Slick connects three operations:

1. **Render:** Jinja turns your template and data into text.
2. **Call:** a provider sends that text to a model and returns text plus any tool requests.
3. **Parse:** Pydantic converts JSON into the Python type you requested.

You can use each operation separately through `render`, `provider.call`, and
`parse`. `Prompt` holds a template filename and renders it when called.
The `@prompt` decorator connects all three operations behind a function call.

With `@prompt`, generation happens before the Python body. A `generated`
parameter lets the body inspect or transform the result. Calculate inputs before
calling the function; the body cannot prepare data for a generation that already
happened.

## Types describe the result's shape

`output_type=Summary` tells Slick to parse the response as a `Summary`. A return
annotation describes the function's eventual result, which may change during
postprocessing. The two types can differ.

The decorator adds schema instructions to the prompt, then validates the reply
locally. This does not constrain generation at the provider or establish whether
an answer is true. Your application checks domain facts, such as whether a cited
quotation occurs in the supplied document.

Lower-level `provider.prompt` and `session.aprompt` calls make `schema` available
to the template but do not append instructions. Their templates must request
the desired output format themselves.

## Providers execute; sessions retain state

A provider holds configuration: model, timeout, and related settings. Its
`call` and `acall` methods perform a single exchange and return
`(text, tool_requests)`. They do not execute Python tools or remember a conversation.

A `Session` records exchanges and tracks requested tools and their results.
It offers two ways to work:

| Mode | Who controls the conversation? |
| --- | --- |
| `acall`, `prompt`, `aprompt` | Your application supplies each context and explicitly resolves or cancels tools. |
| `run`, `arun`, or a decorated function called with `session=` | The session advances the conversation, executes tools, and stops at a final answer or turn limit. |

Manual calls send exactly the context you supply; recording history does not
automatically put it into the next prompt. Automatic runs retain API-native
messages, including opaque continuation data. Custom providers with only
`call`/`acall` receive a text transcript instead.

Keep manual exchanges and automatic conversations in separate sessions. Reuse an
automatic session for follow-ups; create a fresh one for an independent task.
A session permits one operation at a time.

## Persistence saves data and completed work

A session snapshot stores conversation data and tool bookkeeping. Loading it
reconnects that data to the provider and tools you supply. It does not restore
arbitrary Python objects or save itself to disk.

A `Workflow` journal records results of awaited calls. On recovery, Python runs
the function again and uses saved results at completed await points. Branches,
loops, and other code still execute. A crash between an external effect and its
checkpoint can repeat that effect, so replay is not an exactly-once guarantee.

An `Inbox` lets another local process reply through a shared SQLite database.
Keyed requests retain replies for recovery. Ordinary channel messages are consumed
when received. The application decides what a reply means and what happens next.

These features are optional. A single prompt function needs only a provider;
add a session for tools or conversation state, and persistence when the application
needs to survive a restart.
