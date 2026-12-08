"""write_brief: blend the ranked items into ~200 words in the chosen tone skill, with [id] citations."""

import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.domain.models import Brief, BriefState
from app.graph import prompts
from app.graph.nodes import timed
from app.graph.nodes.prioritize import valid_ids
from app.llm.structured import call_text
from app.skills.loader import load_skills

CITATION = re.compile(r"\[([a-z]\d+)\]")


def clean_citations(text: str, known: set[str]) -> Brief:
    """Drop tags for ids that do not exist (no invented sources) and list the real ones."""
    text = CITATION.sub(lambda m: m.group(0) if m.group(1) in known else "", text)
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    cited = list(dict.fromkeys(CITATION.findall(text)))
    return Brief(text=text.strip(), cited_ids=cited)


def brief_messages(state: BriefState) -> list:
    skill = load_skills()[state.tone.skill]
    system = prompts.WRITE_BRIEF.format(skill=skill.meta.name, instructions=skill.instructions,
                                        max_words=skill.meta.max_words)
    human = (f"{prompts.render_context(state)}\n\nRanked priorities:\n{prompts.render_ranked(state)}"
             f"\n\nData:\n{prompts.render_items(state)}")
    if state.rewrite_reason:
        human += f"\n\nYour previous draft was rejected: {state.rewrite_reason}. Rewrite it to fix this."
    return [SystemMessage(system), HumanMessage(human)]


@timed
async def write_brief(state: BriefState) -> dict:
    text = await call_text(brief_messages(state), state.request.provider)
    return {"brief": clean_citations(text, valid_ids(state)), "attempts": state.attempts + 1}
