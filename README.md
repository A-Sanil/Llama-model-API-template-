# Llama Model API Template

A minimal template for building AI agents that call local Llama models as tools via Pydantic AI.

## Architecture

```
User query
    ↓
Agent (orchestrator LLM — Claude/GPT-4o)
    ↓ decides which tool to call
    ├── tools/synllama.py    → calls local SynLlama via vLLM API
    ├── tools/yield_pred.py  → DRFP + XGBoost yield prediction
    ├── tools/similarity.py  → find similar reactions in DB
    └── tools/pricing.py     → PubChem building block lookup
    ↓
Compiled response back to user
```

The key idea: **the local Llama model is a tool, not the brain.** The orchestrator LLM decides what to do. SynLlama (or any local model) is served as an API and called like any other tool.

## Setup

```bash
# Install dependencies
pip install pydantic-ai httpx numpy rdkit drfp joblib

# Serve your local model (pick one)
# Option A: vLLM (best for GPU servers / NERSC)
vllm serve ./synllama-checkpoint --port 8000 --dtype bfloat16

# Option B: Ollama (easiest for local dev)
ollama run synllama

# Run the agent
python main.py
```

## Repo structure

```
├── main.py              # entry point — run the agent
├── agent/
│   ├── __init__.py
│   ├── core.py          # agent definition + system prompt
│   └── config.py        # model URLs, paths, constants
├── tools/
│   ├── __init__.py
│   ├── synllama.py      # call local SynLlama for retrosynthesis
│   ├── yield_pred.py    # predict reaction yield with CI
│   ├── similarity.py    # find similar reactions in database
│   └── pricing.py       # look up building block prices
├── models/
│   ├── __init__.py
│   └── schemas.py       # Pydantic response models
└── README.md
```
