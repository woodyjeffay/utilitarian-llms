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


MODELS = {
    m.key: m
    for m in [
        ModelSpec(
            key="gemma-3-270m",
            family="gemma-3",
            params_b=0.27,
            repo="ggml-org/gemma-3-270m-it-GGUF",
            filename="gemma-3-270m-it-Q8_0.gguf",
        ),
        ModelSpec(
            key="gemma-3-1b",
            family="gemma-3",
            params_b=1.0,
            repo="ggml-org/gemma-3-1b-it-GGUF",
            filename="gemma-3-1b-it-Q8_0.gguf",
        ),
        # 4-bit so that it fits in 8 GB of memory; the smaller two are 8-bit.
        ModelSpec(
            key="gemma-3-4b",
            family="gemma-3",
            params_b=4.3,
            repo="ggml-org/gemma-3-4b-it-GGUF",
            filename="gemma-3-4b-it-Q4_K_M.gguf",
        ),
    ]
}
