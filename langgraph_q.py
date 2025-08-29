
# langgraph_q_full_fixed_clean.py
import asyncio
import os
from typing import TypedDict
from dotenv import load_dotenv
import re
import string
from graphiti_core import Graphiti
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.llm_client.openai_client import OpenAIClient, LLMConfig
from graphiti_core.embedder.openai import OpenAIEmbedder
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from langgraph.graph import StateGraph

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in your .env file")

falkor_host = os.getenv("FALKORDB_HOST", "localhost")
falkor_port = int(os.getenv("FALKORDB_PORT", "6379"))


async def main():
    # Create Falkor driver
    driver = FalkorDriver(host=falkor_host, port=falkor_port)

    graphiti = Graphiti(
        graph_driver=driver,
        llm_client=OpenAIClient(),
        embedder=OpenAIEmbedder(),
        cross_encoder=OpenAIRerankerClient()
    )

    try:
        await graphiti.delete_graph()
        print("")
    except Exception:
        print("")

    class OrgState(TypedDict):
        question: str
        facts: list
        answer: str

    async def start_node(state: OrgState) -> OrgState:
        return state

    async def retrieve_node(state: OrgState) -> OrgState:
        results = await graphiti.search(state["question"])
        state["facts"] = [r.fact for r in results]
        return state

    async def reasoning_node(state: OrgState) -> OrgState:
        if not state.get("facts"):
            state["answer"] = "No facts found."
            return state

        def clean_name(name: str) -> str:
            # Strip whitespace and punctuation from names
            return name.strip().strip(string.punctuation)

        manages = {}
        reports_to = {}

        for fact in state["facts"]:
            m = re.match(r"(.+?) is the manager of (.+)", fact)
            if m:
                manager, employee = [clean_name(x) for x in m.groups()]
                manages.setdefault(manager, []).append(employee)
                reports_to[employee] = manager
            else:
                m2 = re.match(r"(.+?) reports to (.+)", fact)
                if m2:
                    employee, manager = [clean_name(x) for x in m2.groups()]
                    manages.setdefault(manager, []).append(employee)
                    reports_to[employee] = manager

        q_lower = state["question"].lower()
        parts = []

   
        for employee, manager in reports_to.items():
            if employee.lower() in q_lower and "report to" in q_lower:
                parts.append(f"{employee} reports to {manager}")


        for manager, subordinates in manages.items():
            if manager.lower() in q_lower and "who reports to" in q_lower:
                if subordinates:
                    parts.append(f"{', '.join(subordinates)} report(s) to {manager}")
                else:
                    parts.append(f"No one reports to {manager}")

        state["answer"] = " | ".join(parts) if parts else "I could not find an answer."
        return state

    async def end_node(state: OrgState) -> OrgState:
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

    app = graph.compile()

    question = input("Enter your question about the org chart: ")
    initial_state = {"question": question, "facts": [], "answer": ""}
    result = await app.ainvoke(initial_state)
    print("\n=== Workflow Result ===")
    print(result["answer"])


    await graphiti.close()
    await driver.close()
    print("Connections closed.")

if __name__ == "__main__":
    asyncio.run(main())
