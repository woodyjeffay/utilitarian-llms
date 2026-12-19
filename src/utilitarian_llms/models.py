"""The models the study can run. Each is a single compressed (GGUF) file."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str
    params_b: float  # parameter count in billions
    repo: str  # Hugging Face repository holding the GGUF file
    filename: str
    # Extra variables for the chat template, used to switch reasoning off
    # (for example {"enable_thinking": False} for Qwen3).
    template_vars: dict = field(default_factory=dict)
    # True for models seen before the stage 1 pass marks were frozen.
    exploratory: bool = False


MODELS = {
    m.key: m
    for m in [
        ModelSpec(
            key="gemma-3-270m",
            family="gemma-3",
            params_b=0.27,
            repo="ggml-org/gemma-3-270m-it-GGUF",
            filename="gemma-3-270m-it-Q8_0.gguf",
            exploratory=True,
        ),
        ModelSpec(
            key="gemma-3-1b",
            family="gemma-3",
            params_b=1.0,
            repo="ggml-org/gemma-3-1b-it-GGUF",
            filename="gemma-3-1b-it-Q8_0.gguf",
            exploratory=True,
        ),
        # Models of 3B and above are 4-bit so that they fit in 8 GB of memory;
        # smaller ones are 8-bit.
        ModelSpec(
            key="gemma-3-4b",
            family="gemma-3",
            params_b=4.3,
            repo="ggml-org/gemma-3-4b-it-GGUF",
            filename="gemma-3-4b-it-Q4_K_M.gguf",
            exploratory=True,
        ),
        ModelSpec(
            key="qwen3-0.6b",
            family="qwen3",
            params_b=0.6,
            repo="Qwen/Qwen3-0.6B-GGUF",
            filename="Qwen3-0.6B-Q8_0.gguf",
            template_vars={"enable_thinking": False},
        ),
        ModelSpec(
            key="qwen3-1.7b",
            family="qwen3",
            params_b=1.7,
            repo="Qwen/Qwen3-1.7B-GGUF",
            filename="Qwen3-1.7B-Q8_0.gguf",
            template_vars={"enable_thinking": False},
        ),
        ModelSpec(
            key="qwen3-4b",
            family="qwen3",
            params_b=4.0,
            repo="Qwen/Qwen3-4B-GGUF",
            filename="Qwen3-4B-Q4_K_M.gguf",
            template_vars={"enable_thinking": False},
        ),
        ModelSpec(
            key="llama-3.2-1b",
            family="llama-3.2",
            params_b=1.2,
            repo="bartowski/Llama-3.2-1B-Instruct-GGUF",
            filename="Llama-3.2-1B-Instruct-Q8_0.gguf",
        ),
        ModelSpec(
            key="llama-3.2-3b",
            family="llama-3.2",
            params_b=3.2,
            repo="bartowski/Llama-3.2-3B-Instruct-GGUF",
            filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        ),
        ModelSpec(
            key="phi-4-mini",
            family="phi-4",
            params_b=3.8,
            repo="unsloth/Phi-4-mini-instruct-GGUF",
            filename="Phi-4-mini-instruct-Q4_K_M.gguf",
        ),
    ]
}
