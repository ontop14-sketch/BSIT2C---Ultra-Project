"""TODO: build a canonical level using the injected terrain generator."""
from src.api import LevelDefinition, LevelSpecification, TerrainGeneratorContract
from src.api._values import CharacterDefinition, Position


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self.terrain_generator = terrain_generator
    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        # Preserve specification identities and seed; choose valid opposite endpoints.
        terrain = self.terrain_generator.generate_terrain(specification.terrain_spec, seed)

        # Choose valid distinct endpoints (e.g., start at top-left, exit at top-right or bottom-right)
        start = Position(row=0, column=0)
        exit_pos = Position(row=0, column=terrain.columns - 1)

        # Instantiate character definition using the specification's agent identity
        character = CharacterDefinition(agent_id=specification.agent_id)
        
        # Extract initial artifacts and enemies if provided in the specification
        artifacts = tuple(getattr(specification, "artifacts", ()))
        enemies = tuple(getattr(specification, "enemies", ()))
        
        return LevelDefinition(
            level_id=specification.level_id,
            seed=seed,
            terrain=terrain,
            start=start,
            exit=exit_pos,
            character=character,
            artifacts=artifacts,
            enemies=enemies
        )