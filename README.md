*This project has been created by raatar*

# Description

Function Calling with Constrained Decoding is a Python-based system that implements structured output from language models. The system takes natural language prompts and selects the correct function while generating type-safe parameters as a strictly formatted JSON object. Unlike standard LLM usage, generation is fully controlled at the token level, ensuring correctness and preventing invalid outputs.

# Instructions

1. **Requirements**
   - Python 3.10+
   - `uv`, `flake8`, `mypy`

2. **Installation**
   - Run: `make install`
   - Or manually: `pip install uv flake8 mypy && uv sync`

3. **Running**
   - Use the main script with your data paths:
     ```bash
     python -m src \
       --functions_definition data/input/functions_definition.json \
       --input data/input/function_calling_tests.json \
       --output data/output/function_calls.json
     ```

4. **Linting**
   - Run: `make lint` (Executes flake8 and mypy)

5. **Example Usage**

      **Input Prompt:**

      `"What is the square root of 144?"`

      **Execution:**

      `uv run python -m src --input my_tests.json`


   **Result (data/output/function_calls.json):**

      ```bash
      {
         "prompt": "What is the square root of 144?",
         "name": "fn_get_square_root",
         "parameters": {
            "a": 144.0
         }
      }
      ```




# How It Works

The generation pipeline follows a structured path to convert human language into data:

1.  **Tokenization**: The input text is broken into subword units called tokens.
2.  **Input IDs**: These tokens are converted into numerical IDs that the LLM processes.
3.  **LLM Processing & Logits**: The model generates a probability distribution (logits) for every possible next token in its vocabulary.
4.  **Constrained Decoding Intervention**: Before a token is selected, the system filters the logits. Tokens that would violate the JSON syntax or the specific function schema are identified, and their logits are set to negative infinity.
5.  **Token Selection**: The model samples only from the remaining valid tokens, guaranteeing 100% valid JSON output.

# Algorithm Explanation

Our constrained decoding approach implements a **Logit Processor** that tracks the current state of the JSON generation. It uses the `llm_sdk` vocabulary mapping to determine which tokens are valid at any given step. 
- For **Function Selection**, we restrict the initial "name" field tokens to the set of function names found in `functions_definition.json`.
- For **Parameter Extraction**, we enforce type-specific rules (e.g., only allowing digits and a decimal point if the schema requires a `number`).

# Design Decisions

- **Pydantic for Validation**: Every class and data structure in the system utilizes Pydantic to enforce strict type checking and schema compliance.
- **Modular Pipeline**: We separated the logit filtering logic from the model inference to allow for easier testing of the decoding constraints.
- **Graceful Error Handling**: The system uses `try-except` blocks and context managers to ensure it never crashes on malformed input or missing files.

# Performance Analysis

- **Accuracy**: By guiding the model token-by-token, we achieve over 90% accuracy in function selection and parameter extraction.
- **Reliability**: The system produces 100% parseable JSON. Because the constraints are applied at the logit level, the model physically cannot generate a trailing comma or a mismatched bracket.
- **Speed**: The 0.6B parameter model is lightweight, allowing the entire test suite to be processed in under 5 minutes on standard hardware.

# Challenges Faced

- **Small Model Unreliability**: Without constraints, the Qwen3-0.6B model failed to produce valid JSON in many cases. Implementing the logit filter was essential to make the model usable for production-level tasks.
- **Token Mapping**: Mapping IDs back to their string representations to check against regex patterns required careful handling of the vocabulary JSON.

# Testing Strategy

Validation was performed across several tiers:
1.  **Schema Validation**: Ensuring generated JSON matches the expected keys and types defined in the input.
2.  **Edge Case Testing**: We tested the system with empty strings, special characters, and ambiguous prompts to ensure robust parameter extraction.
3.  **Static Analysis**: Continuous use of `mypy` and `flake8` to ensure code quality and type safety.

# Repository Structure

```text
.
├── src/                    # Implementation source code
├── data/
│   └── input/              # Test prompts and function definitions
├── llm_sdk/                # Provided Model Wrapper SDK
├── pyproject.toml          # Dependency management
├── uv.lock                 # Lockfile for environment consistency
├── README.md               # Documentation
└── Makefile                # Automation for install, run, and lint
