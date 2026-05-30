"""
Tool: Call SynLlama for retrosynthesis.

This is how you call a local Llama model from an agent.
SynLlama runs as a separate server process (vLLM or Ollama).
This tool just makes an HTTP POST to that server.
"""

import json
import httpx
from pydantic_ai import RunContext
from agent.config import AgentConfig


async def run_synllama(ctx: RunContext[AgentConfig], target_smiles: str) -> dict:
    """
    Given a target molecule SMILES, call SynLlama to get a
    retrosynthesis route with reaction templates and building blocks.
    """
    # Build prompt in SynLlama's expected format
    prompt = (
        "### Instruction:\n"
        "Generate a synthesis route for this molecule.\n\n"
        f"### Input:\n{target_smiles}\n\n"
        "### Response:\n"
    )

    # Call the local model server — just an HTTP request
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            ctx.deps.synllama_url,
            json={
                "model": ctx.deps.synllama_model_name,
                "prompt": prompt,
                "max_tokens": ctx.deps.synllama_max_tokens,
                "temperature": ctx.deps.synllama_temperature,
                "top_p": ctx.deps.synllama_top_p,
                "stop": ["### Instruction:"],
            },
        )

    if response.status_code != 200:
        return {"error": f"SynLlama server returned {response.status_code}"}

    result = response.json()
    raw_text = result["choices"][0]["text"]

    # Parse the JSON route from SynLlama's output
    try:
        route = json.loads(raw_text)
    except json.JSONDecodeError:
        return {
            "error": "SynLlama output was not valid JSON",
            "raw_output": raw_text[:500],
        }

    return {
        "target": target_smiles,
        "route": route,
        "num_steps": len(route.get("reactions", [])),
        "building_blocks": route.get("building_blocks", []),
    }


# -- For Ollama instead of vLLM --
# Ollama uses a different API format. Swap the endpoint:
#
# async with httpx.AsyncClient(timeout=60.0) as client:
#     response = await client.post(
#         "http://localhost:11434/api/generate",
#         json={
#             "model": "synllama",
#             "prompt": prompt,
#             "stream": False,
#             "options": {"temperature": 0.1, "top_p": 0.1},
#         },
#     )
# result = response.json()
# raw_text = result["response"]
