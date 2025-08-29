# langgraph_q.py
import asyncio
import os
from typing import TypedDict
from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.llm_client.openai_client import OpenAIClient, LLMConfig
from graphiti_core.embedder.openai import OpenAIEmbedder
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from langgraph.graph import StateGraph

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
falkor_host = os.getenv("FALKORDB_HOST", "localhost")
falkor_port = int(os.getenv("FALKORDB_PORT", "6379"))


driver = FalkorDriver(host=falkor_host, port=falkor_port)

graphiti = Graphiti(
    graph_driver=driver,
    llm_client=OpenAIClient(
        config=LLMConfig(api_key=OPENAI_API_KEY, model="gpt-4o-mini")  
    ),
    embedder=OpenAIEmbedder(model_name="text-embedding-3-small"),
    cross_encoder=OpenAIRerankerClient(
        config=LLMConfig(api_key=OPENAI_API_KEY, model="gpt-4o-mini")
    ),
)


class OrgState(TypedDict):
    question: str
    facts: list
    answer: str


async def start_node(state: OrgState) -> OrgState:
    """Pass the user input question forward"""
    return state


async def retrieve_node(state: OrgState) -> OrgState:
    """Retrieve facts from Graphiti"""
    results = await graphiti.search(state["question"])
    state["facts"] = [r.fact for r in results]
    return state


async def reasoning_node(state: OrgState) -> OrgState:
    """Reason over retrieved facts with a strict system prompt"""
    if not state.get("facts"):
        state["answer"] = "No facts found for this question."
    else:
        system_prompt = (
            "You are an expert assistant. "
            "Answer the question ONLY using the provided facts. "
            "Be concise and to the point. "
            "Do not add any extra explanation."
        )
        user_question = state["question"]
        facts_context = "\n".join(state["facts"])

        response = await graphiti.llm_client.generate_response(
            prompt=f"{system_prompt}\n\nFacts:\n{facts_context}\n\nQuestion: {user_question}"
        )
        state["answer"] = response.strip()
    return state


async def end_node(state: OrgState) -> OrgState:
    """Finalize the workflow"""
    return state


graph = StateGraph(OrgState)

graph.add_node("start", start_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("reason", reasoning_node)
graph.add_node("end", end_node)

graph.set_entry_point("start")
graph.set_finish_point("end")

graph.add_edge("start", "retrieve")
graph.add_edge("retrieve", "reason")
graph.add_edge("reason", "end")

# Compile graph app
app = graph.compile()


async def main():
    # "Who does George report to, and who reports to him?"
    question = input("Enter your question about the org chart: ")
    initial_state = {"question": question, "facts": [], "answer": ""}
    result = await app.ainvoke(initial_state)

    print("\n=== Workflow Result ===")
    print(result["answer"])


if __name__ == "__main__":
    asyncio.run(main())
