import sys
import json
import argparse
from pathlib import Path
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
        default="data/output/function_calling_results.json",
        help="Path where output JSON results will be written.",
    )
    return parser.parse_args()

def main() -> None:
    """Execute the main constrained decoding pipeline."""
    args = parse_args()

    func_def_path = Path(args.functions_definition)
    input_path = Path(args.input)
    output_path = Path(args.output)

    function_definitions = load_function_definitions(func_def_path)
    prompts = load_prompts(input_path)

    print("Initializing LLM model and VocabParser...")
    model = Small_LLM_Model()
    path = model.get_path_to_vocab_file()

    decoder = ConstrainedDecoder(
        model=model,
        vocab_file_path=path,
        function_definitions=function_definitions,
    )

    results: list[dict] = []
    print(f"Processing {len(prompts)} test prompt(s)...")

    for i, p in enumerate(prompts, start=1):
        print(f" [{i}/{len(prompts)}] Generating structured call for prompt: '{p.prompt}'")
        raw_json_output = decoder.generate(prompt=p.prompt)
        try:
            parsed_dict = json.loads(raw_json_output)
            validated_result = FunctionCallResult.model_validate(parsed_dict)
            results.append(validated_result.model_dump())
        except (json.JSONDecodeError, ValueError) as e:
            print(f"  Warning: Generation output failed parsing validation: {e}", file=sys.stderr)
            results.append({
                "prompt": p.prompt,
                "raw_output": raw_json_output,
                "error": str(e)
            })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nPipeline execution complete! Results saved to: {output_path}")

if __name__ == "__main__":
    main()
