"""
SynAgent — entry point.

Usage:
    # Start SynLlama server first (separate terminal)
    vllm serve ./synllama-checkpoint --port 8000

    # Then run the agent
    python main.py
"""

import asyncio
from agent.config import AgentConfig
from agent.core import create_agent


async def main():
    config = AgentConfig(
        synllama_url="http://localhost:8000/v1/completions",
        db_path="./data/reactions.sqlite",
        drfp_cache_path="./data/drfp_100k.npy",
        yield_model_path="./data/xgb_yield_model.pkl",
    )

    agent = create_agent(config)

    # Example: plan synthesis for a molecule
    result = await agent.run(
        "Plan a synthesis route for ibuprofen: CC(C)Cc1ccc(CC(C)C(=O)O)cc1",
        deps=config,
    )

    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
