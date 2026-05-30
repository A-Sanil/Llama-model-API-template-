"""
Tool: Find similar reactions in the database.

Uses DRFP fingerprints + Tanimoto similarity for fast lookup.
"""

import numpy as np
import sqlite3
from pydantic_ai import RunContext
from agent.config import AgentConfig


async def find_similar_reactions(
    ctx: RunContext[AgentConfig],
    reaction_smiles: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Given a reaction SMILES, find the top-K most similar reactions
    in the database using DRFP + Tanimoto similarity.
    Returns similar reactions with their known yields.
    """
    from drfp import DrfpEncoder

    # Encode query reaction
    query_fp = DrfpEncoder.encode([reaction_smiles])[0]

    # Load cached fingerprints for entire database
    db_fps = np.load(ctx.deps.drfp_cache_path)

    # Tanimoto similarity (binary fingerprints)
    intersection = np.sum(query_fp & db_fps, axis=1)
    union = np.sum(query_fp | db_fps, axis=1)
    similarities = intersection / (union + 1e-8)

    # Get top-K
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    # Fetch from SQLite
    conn = sqlite3.connect(ctx.deps.db_path)
    cursor = conn.cursor()

    results = []
    for idx in top_indices:
        cursor.execute(
            "SELECT reaction_smiles, yield FROM reactions LIMIT 1 OFFSET ?",
            (int(idx),),
        )
        row = cursor.fetchone()
        if row:
            results.append({
                "reaction_smiles": row[0],
                "yield": row[1],
                "similarity": round(float(similarities[idx]), 3),
            })

    conn.close()
    return results
