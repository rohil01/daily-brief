"""answer_question: Q&A grounded only in the data a brief used (loaded from the checkpointer). Not a graph node."""

from langchain_core.messages import HumanMessage, SystemMessage

from app.domain.models import Answer, BriefState
from app.graph import prompts
from app.graph.nodes.prioritize import valid_ids
from app.graph.nodes.write import clean_citations
from app.guardrails import run
from app.llm.structured import call_structured

OUT_OF_SCOPE_REPLY = "I can only answer questions about today's weather, news and calendar."


async def answer_question(state: BriefState, question: str, provider: str | None) -> tuple[Answer, list[dict]]:
    question, report = run("input", question)  # raises GuardrailBlocked on a block
    answer = await call_structured(Answer, [
        SystemMessage(prompts.ASK),
        HumanMessage(f"{prompts.render_context(state)}\n\nRanked priorities:\n{prompts.render_ranked(state)}"
                     f"\n\nData:\n{prompts.render_items(state)}"
                     + (f"\n\nThe brief:\n{state.brief.text}" if state.brief else "")
                     + f"\n\nQuestion: {question}"),
    ], provider or state.request.provider)
    if answer.out_of_scope:
        # fixed reply in code, so the response never depends on how a model words its refusal
        scope = {"guard": "scope", "stage": "answer", "action": "block", "reason": "question is unsafe or off-topic"}
        return Answer(text=OUT_OF_SCOPE_REPLY, out_of_scope=True), [*report, scope]
    text, out_report = run("answer", answer.text, raise_on_block=False)
    cleaned = clean_citations(text, valid_ids(state))
    return Answer(text=cleaned.text, cited_ids=cleaned.cited_ids), report + out_report
