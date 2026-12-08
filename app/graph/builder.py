"""The LangGraph workflow.

START -> input_guard -> { resolve_location -> fetch_weather,
                          plan_queries + resolve_location -> fetch_news,
                          fetch_calendar }
      -> prioritize -> route_tone -> write_brief -> output_guard -> END
                                         ^------ one rewrite on block --'
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.domain.models import BriefState
from app.graph.nodes.fetch import fetch_calendar, fetch_news, fetch_weather
from app.graph.nodes.guards import after_output_guard, input_guard, output_guard
from app.graph.nodes.location import resolve_location
from app.graph.nodes.prioritize import prioritize
from app.graph.nodes.queries import plan_queries
from app.graph.nodes.tone import route_tone
from app.graph.nodes.write import write_brief


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(BriefState)
    for node in (input_guard, resolve_location, plan_queries, fetch_calendar, fetch_weather, fetch_news,
                 prioritize, route_tone, write_brief, output_guard):
        g.add_node(node.__name__, node)

    g.add_edge(START, "input_guard")
    # fan-out
    g.add_edge("input_guard", "resolve_location")
    g.add_edge("input_guard", "plan_queries")
    g.add_edge("input_guard", "fetch_calendar")
    g.add_edge("resolve_location", "fetch_weather")
    g.add_edge(["resolve_location", "plan_queries"], "fetch_news")  # needs country/city + queries
    # fan-in: waits for all three sources
    g.add_edge(["fetch_weather", "fetch_news", "fetch_calendar"], "prioritize")
    g.add_edge("prioritize", "route_tone")
    g.add_edge("route_tone", "write_brief")
    g.add_edge("write_brief", "output_guard")
    g.add_conditional_edges("output_guard", after_output_guard, {"write_brief": "write_brief", "__end__": END})
    return g.compile(checkpointer=checkpointer)
