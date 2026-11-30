"""Run constrained function calling for a batch of prompts."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from llm_sdk import Small_LLM_Model

from .decoder import ConstrainedDecoder
from .models import FunctionCallResult
from .parser import load_function_definitions, load_prompts


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the function calling pipeline."""
    parser = argparse.ArgumentParser(
        description="Constrained Decoding LLM Function Calling Pipeline"
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="Path to input functions definition JSON file.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to input test prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calls.json",
        help="Path where output JSON results will be written.",
    )
    return parser.parse_args()


def _write_results(
    output_path: Path, results: list[FunctionCallResult]
) -> None:
    """Write a complete output file before replacing an existing result."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, delete=False
    )
    temporary_path = Path(output.name)
    try:
        with output:
            json.dump(
                [result.model_dump() for result in results],
                output,
                indent=2,
                allow_nan=False,
            )
            output.write("\n")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    """Execute the main constrained decoding pipeline."""
    args = parse_args()

    func_def_path = Path(args.functions_definition)
    input_path = Path(args.input)
    output_path = Path(args.output)

    results: list[FunctionCallResult] = []
    try:
        print("Loading function definitions and test prompts...")
        definitions = load_function_definitions(func_def_path)
        prompts = load_prompts(input_path)
        definitions_by_name = {
            definition.name: definition for definition in definitions
        }
        if prompts:
            if not definitions:
                raise ValueError(f"{func_def_path}: no functions defined")

            print("Initializing LLM model and vocabulary...")
            model = Small_LLM_Model()
            decoder = ConstrainedDecoder(
                model=model,
                vocab_file_path=Path(model.get_path_to_vocab_file()),
                function_definitions=definitions,
            )
            print(f"Processing {len(prompts)} test prompt(s)...")
            for index, entry in enumerate(prompts, start=1):
                print(f" [{index}/{len(prompts)}] Generating structured call...")
                try:
                    result = FunctionCallResult.model_validate_json(
                        decoder.generate(entry.prompt)
                    )
                    if result.prompt != entry.prompt:
                        raise ValueError("generated prompt differs from input")
                    definition = definitions_by_name.get(result.name)
                    if definition is None:
                        raise ValueError(f"unknown function {result.name!r}")
                    result.validate_arguments(definition)
                except Exception as exc:
                    raise ValueError(f"prompt {index}: {exc}") from exc
                results.append(result)

        _write_results(output_path, results)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nPipeline execution complete! Results saved to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
