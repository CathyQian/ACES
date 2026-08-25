from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


@dataclass(frozen=True)
class CustomerPersona:
    id: str
    display_name: str
    prompt: str


def load_personas(
    persona_path: str | Path = "config/personas/customer_personas.yaml",
    persona_limit: Optional[int] = None,
) -> list[CustomerPersona]:
    with open(persona_path, "r") as f:
        raw_personas = yaml.safe_load(f) or []

    personas = [
        CustomerPersona(
            id=item["id"],
            display_name=item["display_name"],
            prompt=item["prompt"],
        )
        for item in raw_personas
    ]

    if persona_limit is not None:
        return personas[:persona_limit]
    return personas
