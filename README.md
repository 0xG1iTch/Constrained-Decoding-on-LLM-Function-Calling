# Constrained Decoding for LLM Function Calling

A Python CLI that turns natural-language requests into structured function calls with `Qwen/Qwen3-0.6B`. Give it a catalog of functions and a list of requests. It writes one JSON record per request, with the selected function and the arguments a downstream program can pass to it.

## Quick start

Use Python 3.10 or later and `uv`. Run these commands from the project directory.

```bash
uv sync
uv run python -m src
```

The first run downloads the model weights if they aren’t already cached. Inference runs locally. With the bundled inputs, the result is written to `data/output/function_calls.json`. [Function catalog](data/input/functions_definition.json) · [Example requests](data/input/function_calling_tests.json)

## Example

The input file contains a JSON array of requests.

```json
[
  {"prompt": "What is the sum of 2 and 3?"}
]
```

The output keeps the original request and supplies the function name and typed arguments.

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2, "b": 3}
  }
]
```

## Use your own functions

Your function catalog is a JSON array. Each definition has a name, a description, a parameter map, and a return type. Parameters support `string`, `boolean`, `integer`, and `number`.

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers and return their sum.",
    "parameters": {
      "a": {"type": "number"},
      "b": {"type": "number"}
    },
    "returns": {"type": "number"}
  }
]
```

```bash
uv run python -m src \
  --functions_definition functions.json \
  --input prompts.json \
  --output calls.json
```

## How it works

1. **Load the inputs.** Pydantic checks the requests and function definitions. [Input parsing](src/parser.py)
2. **Choose a function.** Qwen scores the available functions using their descriptions. When choices score closely, it checks how likely the request is under each function description. [Selection and decoding](src/decoder.py)
3. **Decode the arguments.** The decoder restricts each token to a valid continuation for the declared type. The model’s scores pick among the allowed tokens. The decoder can use literal numbers and quoted text from the request as candidates, and Qwen can rank reusable regex patterns or generate a new one.
4. **Validate and save.** The CLI checks that every call preserves the request and matches the selected function’s required keys and types. It writes the output only after the full batch passes. [CLI](src/__main__.py)

The vocabulary index speeds up token matching, and the local SDK reuses the model’s attention cache when decoding extends an existing token sequence. In one CPU run with cached weights, all 11 bundled requests produced the expected schema-valid calls in 67.8 seconds. [Vocabulary index](src/vocab_parser.py) · [Local model SDK](llm_sdk/llm_sdk/__init__.py)
