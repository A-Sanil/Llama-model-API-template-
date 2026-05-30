"""
Tool: Look up building block info from PubChem.

Resolves SMILES to IUPAC names and molecular formulas.
"""

import httpx
from pydantic_ai import RunContext
from agent.config import AgentConfig

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles"


async def lookup_building_block(ctx: RunContext[AgentConfig], smiles: str) -> dict:
    """
    Given a building block SMILES, look up its IUPAC name,
    molecular formula, and availability info from PubChem.
    """
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{PUBCHEM_BASE}/{smiles}/property/IUPACName,MolecularFormula,MolecularWeight/JSON"
        )

    if resp.status_code != 200:
        return {
            "smiles": smiles,
            "iupac_name": "not found",
            "formula": "unknown",
            "molecular_weight": "unknown",
            "price_info": "not available",
        }

    data = resp.json()
    props = data.get("PropertyTable", {}).get("Properties", [{}])[0]

    return {
        "smiles": smiles,
        "iupac_name": props.get("IUPACName", "unknown"),
        "formula": props.get("MolecularFormula", "unknown"),
        "molecular_weight": props.get("MolecularWeight", "unknown"),
        "price_info": "check Sigma-Aldrich or Enamine catalog",
    }
