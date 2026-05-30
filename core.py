"""
Agent core — defines the SynAgent orchestrator.

The orchestrator LLM (Claude/GPT-4o) decides which tools to call.
SynLlama is just one of those tools, served locally.
"""

from pydantic_ai import Agent, Tool
from agent.config import AgentConfig
from tools.synllama import run_synllama
from tools.yield_pred import predict_yield
from tools.similarity import find_similar_reactions
from tools.pricing import lookup_building_block


SYSTEM_PROMPT = """\
You are SynAgent, an AI assistant for drug synthesis planning.

Given a target molecule (as SMILES or a common name), you:

1. Call run_synllama to get a retrosynthesis route
2. For each reaction step in the route, call predict_yield
3. Call find_similar_reactions to find literature precedent
4. Call lookup_building_block for each building block
5. Compile everything into a clear step-by-step synthesis guide

Rules:
- Always report yields with 90% confidence intervals
- Flag any step with predicted yield below 30% as HIGH RISK
- Convert SMILES to human-readable names when possible
- Report total estimated cost and overall yield
- If SynLlama fails, explain why and suggest alternatives
"""


def create_agent(config: AgentConfig | None = None) -> Agent:
    """Create and return the SynAgent with all tools registered."""
    if config is None:
        config = AgentConfig()

    agent = Agent(
        model=config.orchestrator_model,
        deps_type=AgentConfig,
        system_prompt=SYSTEM_PROMPT,
        tools=[
            Tool(
                run_synllama,
                description="Get a retrosynthesis route from SynLlama. "
                "Input: target molecule SMILES. "
                "Output: synthesis route with templates and building blocks.",
            ),
            Tool(
                predict_yield,
                description="Predict yield for a single reaction step. "
                "Input: reaction SMILES (reactants>>products). "
                "Output: predicted yield with 90% confidence interval.",
            ),
            Tool(
                find_similar_reactions,
                description="Find similar reactions in the database. "
                "Input: reaction SMILES. "
                "Output: top-K similar reactions with known yields.",
            ),
            Tool(
                lookup_building_block,
                description="Look up building block info from PubChem. "
                "Input: SMILES of a building block. "
                "Output: IUPAC name, formula, and availability.",
            ),
        ],
    )

    return agent
