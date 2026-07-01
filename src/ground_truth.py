from typing import Any, Dict, List, Mapping

GroundTruthItem = Dict[str, Any]

GROUND_TRUTH: List[GroundTruthItem] = [
    {
        "prompt": "What is the sum of 2 and 3?",
        "expected_name": "fn_add_numbers",
        "expected_parameters": {"a": 2.0, "b": 3.0}
    },
    {
        "prompt": "What is the sum of 265 and 345?",
        "expected_name": "fn_add_numbers",
        "expected_parameters": {"a": 265.0, "b": 345.0}
    },
    {
        "prompt": "Greet shrek",
        "expected_name": "fn_greet",
        "expected_parameters": {"name": "shrek"}
    },
    {
        "prompt": "Greet john",
        "expected_name": "fn_greet",
        "expected_parameters": {"name": "john"}
    },
    {
        "prompt": "Reverse the string 'hello'",
        "expected_name": "fn_reverse_string",
        "expected_parameters": {"s": "hello"}
    },
    {
        "prompt": "Reverse the string 'world'",
        "expected_name": "fn_reverse_string",
        "expected_parameters": {"s": "world"}
    },
    {
        "prompt": "What is the square root of 16?",
        "expected_name": "fn_get_square_root",
        "expected_parameters": {"a": 16.0}
    },
    {
        "prompt": "Calculate the square root of 144",
        "expected_name": "fn_get_square_root",
        "expected_parameters": {"a": 144.0}
    },
    {
        "prompt": "Replace all numbers in 'Hello 34 I'm 233 years old' "
        "with NUMBERS",
        "expected_name": "fn_substitute_string_with_regex",
        "expected_parameters": {
            "source_string": "Hello 34 I'm 233 years old",
            "regex": r"(\d+)",
            "replacement": "NUMBERS"
        }
    },
    {
        "prompt": "Replace all vowels in 'Programming is fun' with asterisks",
        "expected_name": "fn_substitute_string_with_regex",
        "expected_parameters": {
            "source_string": "Programming is fun",
            "regex": "[aeiouAEIOU]",
            "replacement": "*"
        }
    },
    {
        "prompt": "Substitute the word 'cat' with 'dog' in "
        "'The cat sat on the mat with another cat'",
        "expected_name": "fn_substitute_string_with_regex",
        "expected_parameters": {
            "source_string": "The cat sat on the mat with another cat",
            "regex": "cat",
            "replacement": "dog"
        }
    },
]


def params_match(got: Mapping[str, Any],
                 expected: Mapping[str, Any]) -> bool:
    """Check whether two parameter dicts match.

    Numbers are compared with a tolerance of 1e-3.
    Strings are stripped before comparison.

    Args:
        got: The parameters produced by the model.
        expected: The ground truth parameters.

    Returns:
        True if all keys and values match, False otherwise.
    """
    if got.keys() != expected.keys():
        return False
    for key in expected:
        g, e = got[key], expected[key]
        if isinstance(e, (float, int)):
            try:
                if abs(float(g) - float(e)) > 1e-3:
                    return False
            except (ValueError, TypeError):
                return False
        else:
            # for strings like regex, strip and compare
            if str(g).strip() != str(e).strip():
                return False
    return True


def evaluate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute accuracy metrics by comparing results to GROUND_TRUTH.

    Scores one point for correct function name, and one additional
    point if all parameters also match.

    Args:
        results: List of dicts produced by Model.run().

    Returns:
        Dict with accuracy percentages and per-prompt details.
    """

    total = len(GROUND_TRUTH)
    correct_name = 0
    correct_params = 0
    details = []

    for result, truth in zip(results, GROUND_TRUTH):

        res_name = result.get("name")
        res_params = result.get("parameters", {})

        name_ok = res_name == truth["expected_name"]
        params_ok = False

        if name_ok:
            correct_name += 1

            params_ok = params_match(
                res_params,
                truth["expected_parameters"]
            )
            if params_ok:
                correct_params += 1

        details.append({
            "prompt":      truth["prompt"],
            "expected":    truth["expected_name"],
            "got":         res_name,
            "name_ok":     name_ok,
            "params_ok":   params_ok,
        })

    name_accuracy = round(correct_name / total * 100, 1) if total > 0 else 0.0
    params_accuracy = (round(correct_params / total * 100, 1)
                       if total > 0 else 0.0)
    full_accuracy = round((name_accuracy + params_accuracy) / 2, 1)

    return {
        "total":           total,
        "name_correct":    correct_name,
        "params_correct":  correct_params,
        "name_accuracy":   name_accuracy,
        "params_accuracy": params_accuracy,
        "full_accuracy":   full_accuracy,
        "details":         details,
    }
