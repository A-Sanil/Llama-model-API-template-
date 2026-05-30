"""Pydantic models for structured tool responses."""

from pydantic import BaseModel


class ReactionStep(BaseModel):
    step: int
    template: str
    reactants: list[str]
    product: str


class SynthesisRoute(BaseModel):
    target: str
    reactions: list[ReactionStep]
    building_blocks: list[str]
    num_steps: int


class YieldPrediction(BaseModel):
    reaction: str
    predicted_yield: float
    ci_90_lower: float
    ci_90_upper: float
    confidence: str  # "high", "moderate", "low"


class SimilarReaction(BaseModel):
    reaction_smiles: str
    yield_value: float | None
    similarity: float


class BuildingBlockInfo(BaseModel):
    smiles: str
    iupac_name: str
    formula: str
    price_info: str
