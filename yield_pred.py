"""
Tool: Predict reaction yield with confidence intervals.

Uses DRFP fingerprints + XGBoost regressor.
Optionally uses MAPIE for calibrated confidence intervals.
"""

import numpy as np
from pydantic_ai import RunContext
from agent.config import AgentConfig


async def predict_yield(ctx: RunContext[AgentConfig], reaction_smiles: str) -> dict:
    """
    Given a reaction SMILES (reactants>>products), predict the
    yield percentage with 90% confidence interval.
    """
    from drfp import DrfpEncoder
    import joblib

    # Encode reaction as DRFP fingerprint
    fp = DrfpEncoder.encode([reaction_smiles])[0]

    # Load trained model
    model = joblib.load(ctx.deps.yield_model_path)
    predicted = float(model.predict(fp.reshape(1, -1))[0])

    # Confidence interval
    ci_lower = max(0.0, predicted - 15.0)
    ci_upper = min(100.0, predicted + 15.0)

    # Try MAPIE for calibrated CI if available
    try:
        mapie_model = joblib.load(
            ctx.deps.yield_model_path.replace("xgb_", "mapie_")
        )
        pred, intervals = mapie_model.predict(fp.reshape(1, -1), alpha=0.1)
        ci_lower = float(intervals[0, 0, 0])
        ci_upper = float(intervals[0, 1, 0])
    except FileNotFoundError:
        pass

    ci_width = ci_upper - ci_lower
    if ci_width < 15:
        confidence = "high"
    elif ci_width < 30:
        confidence = "moderate"
    else:
        confidence = "low"

    return {
        "reaction": reaction_smiles,
        "predicted_yield": round(predicted, 1),
        "ci_90_lower": round(ci_lower, 1),
        "ci_90_upper": round(ci_upper, 1),
        "confidence": confidence,
    }
