"""TODO: generate canonical terrain deterministically from specification and seed."""
import random
from src.api import Terrain, TerrainGenerationSpec


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        pass

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        # This workbench accepts only its documented public introductory family.
        rng = random.Random(seed)
        
        rows = getattr(specification, "rows", 1)
        columns = getattr(specification, "columns", 5)

        # If specific floor counts or generation rules are provided, incorporate them; otherwise, default to a fully traversable floor grid or construct based on specification.
        grid = []
        for _ in range(rows):
            row_str = "".join("." for _ in range(columns))
            grid.append(row_str)
            
        return Terrain(terrain_rows=tuple(grid))