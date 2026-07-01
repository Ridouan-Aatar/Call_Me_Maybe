import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple
from .model import Model
from .validation import validate
from .ground_truth import GROUND_TRUTH, evaluate


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed argument namespace.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Function calling tool using constrained decoding."
        )
    )

    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="Path to the functions definition JSON file.",
    )

    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to the input prompts JSON file.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calls.json",
        help="Path to the output JSON file.",
    )

    parser.add_argument(
        "--use_smol",
        action="store_true",
        help="Use SmolLM instead of default Qwen model.",
    )

    return parser.parse_args()


def check_duplicated_keys(
    pairs: List[Tuple[str, Any]]
) -> Dict[str, Any]:
    """Reject JSON objects with duplicate keys.

    Args:
        pairs: List of (key, value) pairs from the JSON parser.

    Returns:
        Dict built from pairs.

    Raises:
        ValueError: If a duplicate key is found.
    """

    obj: Dict[str, Any] = {}

    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key: {key}")
        obj[key] = value

    return obj


def load_json(path: str) -> List[Any]:
    """Load and parse a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON content as a list.
    """

    try:
        with open(path, "r") as f:
            json_file: List[Any] = (
                json.load(f, object_pairs_hook=check_duplicated_keys))
            return json_file
    except FileNotFoundError:
        print(f"Error: file not found: {path}")
        sys.exit(1)

    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in {path}: {e}")
        sys.exit(1)

    except OSError as e:
        print(f"Error: could not read {path}: {e}")
        sys.exit(1)


def save_json(path: str, data: List[Any]) -> None:
    """Save data to a JSON file, creating directories if needed.

    Args:
        path: Output file path.
        data: Data to serialise.
    """

    try:
        directory = os.path.dirname(path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(path, "w") as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
            )

    except OSError as e:
        print(f"Error: could not write to {path}: {e}")
        sys.exit(1)


def main() -> None:
    """Run the full function calling pipeline."""
    args = parse_args()

    functions = load_json(args.functions_definition)
    prompts = load_json(args.input)

    val_funcs, val_prompts = validate(functions, prompts)

    model = Model(val_funcs, val_prompts, args.use_smol)

    print("Model"
          f"{'Qwen/Qwen3-0.6B' if not args.use_smol else model.SMOL_MODEL}")
    print(f"Functions  : {len(val_funcs)}")
    print(f"Prompts    : {len(val_prompts)}")
    print(f"Input      : {args.input}")
    print(f"Output     : {args.output}")
    print("-" * 50)

    start = time.time()
    results = model.run()
    duration = time.time() - start

    save_json(args.output, results)

    # accuracy — only if ground truth covers all prompts
    metrics = None
    if len(results) == len(GROUND_TRUTH):
        metrics = evaluate(results)

    print("-" * 50)
    print(f"Processed  : {len(results)}/{len(val_prompts)}")
    print(f"Time       : {duration:.1f}s")

    if duration > 300:
        print("Warning    : exceeded 5 minute limit")

    print(f"Output     : {args.output}")

    if metrics:
        print("-" * 50)
        print("\n── accuracy ──────────────────────")
        print(f"  name accuracy   : {metrics['name_accuracy']}%  "
              f"({metrics['name_correct']}/{metrics['total']})")
        print(f"  params accuracy : {metrics['params_accuracy']}%  "
              f"({metrics['params_correct']}/{metrics['total']})")
        print(f"  full accuracy   : {metrics['full_accuracy']}%")
        print("-" * 50)
        print("\n── details ───────────────────────")
        for d in metrics["details"]:
            if d["params_ok"]:
                status = "PASS"
            elif d["name_ok"]:
                status = "PARTIAL"
            else:
                status = "FAIL"
            print(f"  [{status:<7}] {d['prompt'][:45]:<45}"
                  f" -> {d['got']}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperation interrupted, abort !!!")

    except Exception as e:
        print(f"\nUnexpected error happened: {e} !!!")
