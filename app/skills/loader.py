"""Tone skills: one Markdown file each (YAML frontmatter + style instructions).

Add a tone by dropping a new .md file in this folder; it is validated at startup.
"""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

_DIR = Path(__file__).parent


class SkillMeta(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    description: str
    when_to_use: str
    max_words: int = Field(ge=80, le=300)


class Skill(BaseModel):
    meta: SkillMeta
    instructions: str


def parse_skill(raw: str) -> Skill:
    if not raw.startswith("---"):
        raise ValueError("skill file must start with YAML frontmatter")
    _, front, body = raw.split("---", 2)
    return Skill(meta=SkillMeta(**yaml.safe_load(front)), instructions=body.strip())


@lru_cache
def load_skills() -> dict[str, Skill]:
    skills = {}
    for path in sorted(_DIR.glob("*.md")):
        skill = parse_skill(path.read_text(encoding="utf-8"))
        skills[skill.meta.name] = skill
    if not skills:
        raise RuntimeError(f"no tone skills found in {_DIR}")
    return skills
