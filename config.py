"""
Agent configuration — all settings in one place.
No .env files. Change these values directly.
"""

from dataclasses import dataclass, field


@dataclass
class AgentConfig:
    """Dependencies injected into every tool call."""

    # -- Local model server --
    # vLLM: http://localhost:8000/v1/completions
    # Ollama: http://localhost:11434/api/generate
    synllama_url: str = "http://localhost:8000/v1/completions"
    synllama_model_name: str = "synllama"

    # -- Orchestrator LLM --
    # The "brain" that decides which tools to call
    # Options: "openai:gpt-4o", "anthropic:claude-sonnet-4-20250514"
    orchestrator_model: str = "openai:gpt-4o"

    # -- Database paths --
    db_path: str = "./data/reactions.sqlite"
    drfp_cache_path: str = "./data/drfp_100k.npy"
    yield_model_path: str = "./data/xgb_yield_model.pkl"

    # -- Inference settings --
    synllama_temperature: float = 0.1
    synllama_top_p: float = 0.1
    synllama_max_tokens: int = 1024
    similarity_top_k: int = 5
