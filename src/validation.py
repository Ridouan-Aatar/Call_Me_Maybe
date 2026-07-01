from typing import Dict, Literal, List, Tuple, Any
import json
import sys

from pydantic import (
    BaseModel,
    model_validator,
    ValidationError,
    Field,
    field_validator,
)


class PromptItem(BaseModel):
    """A single natural language prompt from the input file."""
    prompt: str = Field(..., min_length=5, max_length=100)

    @model_validator(mode="after")
    def validate_prompt(self) -> "PromptItem":
        """Strip whitespace and reject blank prompts."""
        self.prompt = self.prompt.strip()

        if not self.prompt:
            raise ValueError("The prompt must not be empty")

        return self


AllowedType = Literal["str", "string", "float", "number", "integer",
                      "int", "boolean", "bool"]


class Parameter(BaseModel):
    """A single function parameter with its type."""
    type: AllowedType

    @field_validator("type", mode="before")
    @classmethod
    def normalise_type(cls, v: Any) -> Any:
        """Normalise type aliases to canonical values."""
        if isinstance(v, str):
            v = v.lower()
        if v == "str":
            v = "string"

        if v == "bool":
            v = "boolean"

        if v in ["float", "integer", "int"]:
            v = "number"

        return v


class ReturnType(BaseModel):
    """The return type of a function definition."""
    type: AllowedType

    @field_validator("type", mode="before")
    @classmethod
    def to_lowercase(cls, v: Any) -> Any:
        """Lowercase the type string."""
        if isinstance(v, str):
            return v.lower()
        return v


class FunctionDefinition(BaseModel):
    """A callable function with name, description, and typed parameters."""
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    parameters: Dict[str, Parameter]
    returns: ReturnType

    @field_validator("parameters")
    @classmethod
    def check_parameters(
        cls,
        v: Dict[str, Parameter],
    ) -> Dict[str, Parameter]:
        """Reject empty or invalid parameter dictionaries."""
        if not v:
            raise ValueError("parameters must not be empty")

        if any(
            not isinstance(arg_name, str)
            or not arg_name.isidentifier()
            for arg_name in v.keys()
        ):
            raise ValueError(
                "Argument names must be non"
                "empty valid arguments"
            )

        return v

    @field_validator("name", mode="before")
    @classmethod
    def to_lowercase(cls, v: Any) -> Any:
        """Lowercase the function name."""
        if isinstance(v, str):
            return v.lower()
        return v

    @model_validator(mode="after")
    def strip_fields(self) -> "FunctionDefinition":
        """Strip whitespace from name, description, and parameter keys."""
        self.name = self.name.strip()
        self.description = self.description.strip()

        self.parameters = {
            arg_name.strip(): parameter
            for arg_name, parameter in self.parameters.items()
        }

        if not self.name:
            raise ValueError("The name must not be empty")

        if not self.description:
            raise ValueError("The description must not be empty")

        if any(not arg_name for arg_name in self.parameters.keys()):
            raise ValueError(
                "The argument name must not be empty"
            )

        if any(
            not isinstance(arg_name, str)
            for arg_name in self.parameters.keys()
        ):
            raise ValueError(
                "The argument name must not be empty"
            )

        return self


def check_duplicate_prompts(prompts: List[PromptItem]) -> List[PromptItem]:
    """Remove duplicate prompts and warn about them."""
    seen = set()
    prs = []
    for p in prompts:
        if p.prompt in seen:
            print(f"Duplicate prompt: {p.prompt} it will be ignored !!")
            continue
        seen.add(p.prompt)
        prs.append(p)
    return prs


def check_duplicate_functions(
        funcs: List[FunctionDefinition]
        ) -> List[FunctionDefinition]:
    """Remove duplicate function definitions and warn about them."""
    seen = set()
    funs = []
    for f in funcs:
        if f.name in seen:
            print(f"Duplicate function: {f.name} it will be ignored !!")
            continue

        seen.add(f.name)
        funs.append(f)
    return funs


def validate(
    funcs: List[Dict[str, Any]],
    prompts: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate and normalise functions and prompts using Pydantic models.

    Args:
        funcs: Raw list of function definition dicts.
        prompts: Raw list of prompt dicts.

    Returns:
        A tuple of (validated_functions, validated_prompts) as plain dicts.
    """
    try:
        validated_prompts: List[PromptItem] = check_duplicate_prompts([
            PromptItem(**item) for item in prompts
        ])

        functions: List[FunctionDefinition] = check_duplicate_functions([
            FunctionDefinition(**fn) for fn in funcs
        ])

        validated_funcs: List[Dict[str, Any]] = [
            func.model_dump(mode="json") for func in functions
        ]

        validated_prompts_out: List[Dict[str, Any]] = [
            p.model_dump(mode="json") for p in validated_prompts
        ]

        return validated_funcs, validated_prompts_out

    except json.JSONDecodeError:
        print("Error: Invalid JSON format")
        sys.exit(1)

    except ValidationError as e:
        print(f"Error: Schema mismatch\n{e}")
        sys.exit(1)

    except ValueError as e:
        print(f"ValueError: {e}")
        sys.exit(1)

    except Exception as e:
        print(f"Error: Unexpected failure: {e}")
        sys.exit(1)
