import os
import json
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ["HF_HOME"] = ".huggingface_cache"

from llm_sdk import Small_LLM_Model  # noqa: E402


class Model:
    """Translates natural language prompts into structured function calls.

    Uses constrained decoding to guarantee 100% valid JSON output
    and near-perfect function selection accuracy.
    """

    SMOL_MODEL = "HuggingFaceTB/SmolLM-360M-Instruct"

    def __init__(
        self,
        functions: List[Dict[str, Any]],
        prompts: List[Dict[str, Any]],
        use_smol: bool = False
    ) -> None:
        """Initialise the model and precompute all structural tokens.

        Args:
            functions: Validated list of function definition dicts.
            prompts: Validated list of prompt dicts.
            use_smol: If True, use SmolLM instead of Qwen.
        """

        self.functions = functions
        self.prompts = prompts

        self.model: Small_LLM_Model = (Small_LLM_Model() if not use_smol else
                                       Small_LLM_Model(
                                           model_name=self.SMOL_MODEL))

        self.__token_to_id: Dict[str, int] = {}
        try:
            vocab_path = self.model.get_path_to_vocab_file()
            with open(vocab_path, 'r') as f:
                vocab = json.load(f)
            self.__token_to_id = vocab

        except FileNotFoundError:
            print(f"Error: file not found: {vocab_path}")
            sys.exit(1)

        except json.JSONDecodeError as e:
            print(f"Error: invalid JSON in {vocab_path}: {e}")
            sys.exit(1)

        except OSError as e:
            print(f"Error: could not read {vocab_path}: {e}")
            sys.exit(1)

        self.__ALLOWED_NUMS: str = "0123456789.-,"

        self.__num_encoders: List[int] = [
            self.__encode_one(c) for c in self.__ALLOWED_NUMS
        ]

        self.__stop_num_ids: List[int] = [
            self.__encode_one(s) for s in [",", "}"]
        ]

        self.__stop_string: List[str] = ['"']

        self.__bool_tokens: Dict[str, List[int]] = {
            "true": self.__encode("true"),
            "false": self.__encode("false"),
        }

        self.__func_encoders: List[List[int]] = [
            self.__encode(fn["name"]) for fn in self.functions
        ]

        self.__open_brace: List[int] = self.__encode("{ ")
        self.__comma: List[int] = self.__encode(", ")
        self.__close_brace: List[int] = self.__encode(" }")

        self.__struct: Dict[str, List[int]] = {
            "open": self.__encode("{ "),
            "prompt": self.__encode('"prompt": "'),
            "name": self.__encode('", "name": "'),
            "params": self.__encode('", "parameters": '),
            "close": self.__encode(" }"),
        }

    def __encode(self, text: str) -> List[int]:
        """Encode a string to a list of token IDs."""
        return self.model.encode(text).flatten().tolist()

    def __encode_one(self, text: str) -> int:
        """Encode a single character or short string to one token ID.

        Uses the vocabulary lookup first for speed.

        Args:
            text: String to encode.

        Returns:
            Single token ID.
        """

        token_id = self.__token_to_id.get(text)
        if token_id is not None:
            return token_id
        return self.__encode(text)[0]

    def __decode(self, tokens: List[int]) -> str:
        """Decode a list of token IDs to a string."""
        return self.model.decode(tokens)

    def __build_prompt(self, user_prompt: str) -> str:
        """Build the full prompt string from a user request and functions.

        Args:
            user_prompt: The natural language request.

        Returns:
            Formatted prompt string ready for the model.
        """

        text = "User request:\n"
        text += user_prompt + "\n\n"

        text += "Available functions:\n"
        for fn in self.functions:
            text += (
                f"- {fn['name']}: {fn['description']} "
                f"{fn['parameters']}\n"
            )

        text += (
            "\nReturn only JSON with keys: prompt, name, parameters "
            "(DO NOT add other parameters that doesnt "
            "respect the definitions )"
        )
        return text

    @staticmethod
    def __extract_token_n(
        comp_tokens: List[List[int]],
        n: int,
    ) -> List[int] | None:
        """Return all valid token IDs at position n across active sequences.

        Args:
            comp_tokens: List of token ID sequences still active.
            n: Current position in the sequences.

        Returns:
            List of valid token IDs at position n.
        """
        chosen_tokens: set[int] = set()

        for token in comp_tokens:
            if n < len(token):
                chosen_tokens.add(token[n])

        return list(chosen_tokens)

    def __force_tokens(
        self,
        token_list: List[int],
        input_ids: List[int],
    ) -> List[int]:
        """Append a known token sequence without calling the model.

        Args:
            token_list: Tokens to append.
            input_ids: Current token sequence.

        Returns:
            Updated token sequence.
        """
        input_ids.extend(token_list)
        return input_ids

    def __free_generate_nums(
        self,
        input_ids: List[int],
        max_tokens: int = 30,
    ) -> List[int]:
        """Generate numeric tokens until a stop token is reached.

        Only allows digits, dot, minus, and comma. Stops on
        comma or closing brace.

        Args:
            input_ids: Current token sequence.
            max_tokens: Maximum tokens to generate.

        Returns:
            Updated token sequence.
        """

        for _ in range(max_tokens):
            logits = self.model.get_logits_from_input_ids(input_ids)

            filtered = np.full_like(logits, -np.inf)
            for num_enc in self.__num_encoders:
                filtered[num_enc] = logits[num_enc]

            next_token = int(np.argmax(filtered))

            if next_token in self.__stop_num_ids:
                break

            input_ids.append(next_token)

        return input_ids

    def __free_generate_str(
        self,
        input_ids: List[int],
        max_tokens: int = 30,
    ) -> List[int]:
        """Generate string tokens until a closing quote is reached.

        Handles multi-character tokens that contain the stop character
        by splitting at the stop boundary before appending.

        Args:
            input_ids: Current token sequence.
            max_tokens: Maximum tokens to generate.

        Returns:
            Updated token sequence.
        """
# model => (X") ==> 109 => X"
# " => 5
         is_stopped = False

        for _ in range(max_tokens):
            logits = self.model.get_logits_from_input_ids(input_ids)
            next_token = int(np.argmax(logits))

            decoded = self.__decode([next_token])

            for stop in self.__stop_string:
                if stop in decoded:
                    bef_acc = decoded.split(stop)[0] + stop
                    next_token = self.__encode_one(bef_acc)
                    is_stopped = True
                    break

            bef_acc = self.__decode([next_token]).split("}")[0]
            next_token = self.__encode_one(bef_acc)

            input_ids.append(next_token)

            if is_stopped:
                break

        return input_ids

    def __constrained_function_name(
        self,
        input_ids: List[int],
    ) -> Tuple[List[int], List[List[int]]]:
        """Walk a trie of valid function names to select the best match.

        At each position, only tokens that continue a valid function
        name are kept. The model picks among them via logits.

        Args:
            input_ids: Current token sequence.

        Returns:
            Tuple of (updated input_ids, list of matching function encodings).
        """
        active = self.__func_encoders.copy()
        pos = 0
        while True:
            logits = self.model.get_logits_from_input_ids(input_ids)
            chosen = self.__extract_token_n(active, pos)

            if not chosen:
                break

            filtered = np.full_like(logits, -np.inf)
            for t in chosen:
                filtered[t] = logits[t]

            next_token = int(np.argmax(filtered))
            input_ids.append(next_token)

            active = [
                s for s in active
                if pos < len(s) and s[pos] == next_token
            ]

            pos += 1

            if any(pos == len(s) for s in active):
                break

        return input_ids, active

    def __constrained_parameters(
        self,
        func_encoder: List[int],
        input_ids: List[int],
    ) -> List[int]:
        """Generate parameters for the selected function.

        Forces parameter keys and generates values using type-appropriate
        constrained generation (string, number, or boolean).

        Args:
            func_encoder: Token IDs of the chosen function name.
            input_ids: Current token sequence.

        Returns:
            Updated token sequence including the full parameters object.
        """

        func_name = self.__decode(func_encoder)

        func = [
            f for f in self.functions
            if f["name"] == func_name
        ][0]

        parameters = list(func["parameters"].keys())

        input_ids = self.__force_tokens( # { 
            self.__open_brace,
            input_ids,
        )

        for i, param in enumerate(parameters):
            param_type = func["parameters"][param]["type"]

            if param_type == "string":
                key = self.__encode(f'"{param}": "')
                input_ids = self.__force_tokens(key, input_ids)
                input_ids = self.__free_generate_str(input_ids)

            elif param_type == "number":
                key = self.__encode(f'"{param}": ')
                input_ids = self.__force_tokens(key, input_ids)
                input_ids = self.__free_generate_nums(input_ids)

            elif param_type == "boolean":
                key = self.__encode(f'"{param}": ')
                input_ids = self.__force_tokens(key, input_ids)

                true_tokens = self.__bool_tokens["true"]
                false_tokens = self.__bool_tokens["false"]

                logits = self.model.get_logits_from_input_ids(
                    input_ids
                )

                all_bool = true_tokens + false_tokens
                best = int(max(all_bool, key=lambda t: logits[t]))

                chosen = (
                    true_tokens
                    if best in true_tokens
                    else false_tokens
                )

                input_ids = self.__force_tokens(chosen, input_ids)

            if i < len(parameters) - 1:
                input_ids = self.__force_tokens(
                    self.__comma,
                    input_ids,
                )
            else:
                input_ids = self.__force_tokens(
                    self.__close_brace,
                    input_ids,
                )

        return input_ids

    def constraint(self, user_prompt: str) -> Dict[str, Any]:
        """Run constrained decoding for a single prompt.

        Produces a guaranteed valid JSON object with prompt, name,
        and parameters fields. The function name is selected via
        constrained trie walk; parameter values via type-aware generation.

        Args:
            user_prompt: The natural language request.

        Returns:
            Dict with keys: prompt, name, parameters.
        """

        user_prompt = user_prompt.replace('"', "'")
        full_prompt = self.__build_prompt(user_prompt)

        input_ids = self.__encode(full_prompt)
        answer: List[int] = []

        for tok_list in (
            self.__struct["open"],
            self.__struct["prompt"],
        ):
            input_ids = self.__force_tokens(tok_list, input_ids)
            answer += tok_list

        prompt_tokens = self.__encode(user_prompt)
        input_ids = self.__force_tokens(prompt_tokens, input_ids)
        answer += prompt_tokens

        input_ids = self.__force_tokens(
            self.__struct["name"],
            input_ids,
        )
        answer += self.__struct["name"]

        before = len(input_ids)
        input_ids, func_chosen = self.__constrained_function_name(
            input_ids
        )
        answer += input_ids[before:]

        input_ids = self.__force_tokens(
            self.__struct["params"],
            input_ids,
        )
        answer += self.__struct["params"]

        before = len(input_ids)
        input_ids = self.__constrained_parameters(
            func_chosen[0],
            input_ids,
        )
        answer += input_ids[before:]

        input_ids = self.__force_tokens(
            self.__struct["close"],
            input_ids,
        )
        answer += self.__struct["close"]

        s: str = self.__decode(answer)
        s = re.sub(r"\\", r"\\\\", s)

        print(s)
        res: Dict[str, Any] = json.loads(s)
        return res

    def run(self) -> List[Dict[str, Any]]:
        """Process all prompts and return results.

        Returns:
            List of result dicts, one per prompt.
        """

        results: List[Dict[str, Any]] = []

        for i, prompt_obj in enumerate(self.prompts, 1):
            try:
                prompt = prompt_obj["prompt"]
                print(f"[{i}/{len(self.prompts)}] {prompt}")

                result = self.constraint(prompt)
                print(f"  -> {result['name']}({result['parameters']})")

                results.append(result)

            except Exception as e:
                print(f"  -> Error: {e}")

        return results
