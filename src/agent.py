from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph
from src.retriever import build_collection, retrieve_top_doc

DISTANCE_THRESHOLD = 0.95  # lower = closer semantic match


class AgentState(TypedDict):
    query: str
    context: str
    source: str
    distance: float
    status: Literal["grounded", "fallback"]
    answer: str


_collection = build_collection()


def retrieve_node(state: AgentState) -> dict:
    hit = retrieve_top_doc(_collection, state["query"])
    return {
        "context": hit["document"],
        "source": hit["source"],
        "distance": hit["distance"],
    }


def route_after_retrieve(state: AgentState) -> Literal["answer", "fallback"]:
    if state["distance"] <= DISTANCE_THRESHOLD:
        return "answer"
    return "fallback"


def answer_node(state: AgentState) -> dict:
    return {
        "status": "grounded",
        "answer": f"Based on {state['source']}: {state['context']}",
    }


def fallback_node(state: AgentState) -> dict:
    return {
        "status": "fallback",
        "answer": "Insufficient evidence in knowledge base. Escalating to human reviewer.",
    }


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"answer": "answer", "fallback": "fallback"},
    )
    graph.add_edge("answer", END)
    graph.add_edge("fallback", END)
    return graph.compile()