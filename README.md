# Slick

Turn Jinja prompts into ordinary Python functions that return typed results.
Slick renders the prompt, calls a provider, and validates the response. Your
application supplies the data and decides what to do next.

## Install

Requires Python 3.10 or newer. For this tutorial, install the OpenAI extra:

```bash
pip install 'slick-ai[openai]'
export OPENAI_API_KEY='your-api-key'
```

Other [providers](docs/reference.md#providers) include Anthropic, OpenRouter,
LiteLLM, and installed Codex and Claude CLIs.

## Write your first prompt

Save this as `summarize.py`. Replace `YOUR_MODEL_ID` with a model available to
your account, then run `python summarize.py`.

```python
from slick import prompt
from slick.providers import OpenAIAPI


@prompt
def summarize(document: str) -> str:
    """Summarize this document in one sentence:
    {{ document }}
    """


provider = OpenAIAPI(model="YOUR_MODEL_ID")
answer = summarize(
    "Slick combines Jinja templates, model providers, and Pydantic validation.",
    provider=provider,
)
print(answer)
```

The docstring is a Jinja template. Slick fills in `document`, makes one model
call, and returns its text. The function needs no implementation beyond the
prompt. Inspect what will be sent without making a call:

```python
print(summarize.render("A short document."))
```

## Return structured data

Replace the function above with this definition, keeping the provider and call:

```python
from pydantic import BaseModel


class Summary(BaseModel):
    headline: str
    points: list[str]


@prompt(output_type=Summary)
def summarize(document: str) -> Summary:
    """Summarize this document with a headline and key points:
    {{ document }}
    """
```

Now `answer` is a `Summary`; use `answer.headline`, `answer.points`, or
`answer.model_dump_json(indent=2)`. `output_type` adds JSON instructions to the
prompt and validates the reply. A return annotation alone does not enable
structured output. Invalid JSON or a value that fails validation raises
`pydantic.ValidationError`.

## Next steps

- [How-to guides](docs/how-to.md): template files, async calls, providers, tools,
  sessions, and recovery.
- [API reference](docs/reference.md): signatures, defaults, return values, and errors.
- [Concepts](docs/concepts.md): how prompts, providers, and sessions fit together.
- [Runnable examples](examples/README.md): application patterns and a paper planner.

From a checkout, run `python -m examples.core` for an offline demonstration with
fixed responses and no credentials.

## Development

```bash
poetry install --with dev
poetry run pytest
poetry run ruff check slick tests examples
```
