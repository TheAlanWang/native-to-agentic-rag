import sys

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from nodes import (
    answer_recovery,
    check_answers_question,
    check_hallucinations,
    check_relevance,
    generate_answer,
    grade_documents,
    hallucination_recovery,
    retrieve_documents,
    route_answer_recovery,
    route_answer_quality,
    route_hallucination_recovery,
    route_hallucinations,
    route_relevance,
    web_search,
)
from state import AgenticRagState

load_dotenv()


def build_graph():
    # The graph runs by passing one shared state object through named nodes.
    graph = StateGraph(AgenticRagState)

    # Register node functions under the names the graph will route between.
    graph.add_node("retrieve_documents", retrieve_documents)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("check_relevance", check_relevance)
    graph.add_node("web_search", web_search)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("check_hallucinations", check_hallucinations)
    graph.add_node("hallucination_recovery", hallucination_recovery)
    graph.add_node("check_answers_question", check_answers_question)
    graph.add_node("answer_recovery", answer_recovery)

    # Linear edges always move execution to the next node in sequence.
    graph.add_edge(START, "retrieve_documents")
    graph.add_edge("retrieve_documents", "grade_documents")
    graph.add_edge("grade_documents", "check_relevance")
    graph.add_edge("web_search", "generate_answer")
    graph.add_edge("generate_answer", "check_hallucinations")

    # Branch after relevance check:
    # local context is enough -> generate
    # local context is weak -> web search
    graph.add_conditional_edges(
        "check_relevance",
        route_relevance,  # route function
        {
            "generate": "generate_answer",
            "websearch": "web_search",
        },
    )

    # Branch after hallucination check:
    # grounded -> answer-quality check
    # hallucinated -> recovery policy node
    graph.add_conditional_edges(
        "check_hallucinations",
        route_hallucinations,
        {
            "grounded": "check_answers_question",
            "hallucinated": "hallucination_recovery",
        },
    )

    # Hallucination recovery policy:
    # retry generation once, or end if recovery is exhausted
    graph.add_conditional_edges(
        "hallucination_recovery",
        route_hallucination_recovery,
        {
            "retry": "generate_answer",
            "end": END,
        },
    )

    # Final answer-quality branch:
    # if answer is good -> end
    # otherwise -> answer recovery policy
    graph.add_conditional_edges(
        "check_answers_question",
        route_answer_quality,
        {
            "useful": END,
            "not_useful": "answer_recovery",
        },
    )

    # Answer recovery policy:
    # web search when allowed, otherwise stop with the current failure answer
    graph.add_conditional_edges(
        "answer_recovery",
        route_answer_recovery,
        {
            "websearch": "web_search",
            "end": END,
        },
    )

    return graph.compile()


def initial_state(question: str) -> AgenticRagState:
    # This is the state shape the graph starts with before any node runs.
    return {
        "question": question,
        "documents": [],
        "graded_documents": [],
        "web_search_needed": False,
        "answer": "",
        "hallucination_retry_count": 0,
        "hallucination_detected": False,
        "answer_ok": False,
        "sources": [],
        "web_search_count": 0,
    }


def main() -> None:
    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        # else "How does BERT differ from GPT-3 style models?"  # test question
        else "What is the author's name of Attention of attention_is_all you need?"  # test question
    )

    app = build_graph()
    # invoke(...) executes the graph until it reaches END and returns final state.
    final_state = app.invoke(initial_state(question))

    print(f"\nQuestion: {question}\n")
    print("Answer:")
    print(final_state["answer"])
    print("\nSources:")
    for source in final_state["sources"]:
        print(f"- {source}")


if __name__ == "__main__":
    main()
