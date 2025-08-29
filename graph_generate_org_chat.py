from datetime import datetime, timezone
import asyncio
import os
import time
from dotenv import load_dotenv

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.embedder.openai import OpenAIEmbedder
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig


embedder = OpenAIEmbedder(
    config=OpenAIEmbedderConfig() 
)

# Load environment variables
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in your environment")

GROUP_ID = "org_chart_demo"

async def main():
    # Connect to FalkorDB
    driver = FalkorDriver(
        host=os.getenv("FALKORDB_HOST", "localhost"),
        port=int(os.getenv("FALKORDB_PORT", 6379)),
        username=os.getenv("FALKORDB_USERNAME") or None,
        password=os.getenv("FALKORDB_PASSWORD") or None
    )

    # Create LLM client
    llm_client = OpenAIClient()

    
    embedder = OpenAIEmbedder()  # 1024-dim embeddings

    # Pass both into Graphiti
    graphiti = Graphiti(
        graph_driver=driver,
        llm_client=llm_client,
        embedder=embedder
    )

    try:
        # ---- DELETE OLD GRAPH & FLUSH DB ----
        try:
            await graphiti.delete_graph()
            print(">>> Previous graph removed.")
        except Exception as e:
            print(f"(delete_graph() raised: {e}) — continuing")

        # Optional: flush entire Redis DB (make sure it's safe)
        # import redis.asyncio as aioredis
        # r = aioredis.from_url("redis://localhost:6379")
        # await r.flushdb()
        # print(">>> Redis DB flushed")

        # ---- BUILD INDICES ----
        await graphiti.build_indices_and_constraints()
        print(">>> Indices ready.")

        # ---- ADD EPISODES ----
        now = datetime.now(timezone.utc)
        episodes = [
            ("alice_manages_thomas", "Alice is the manager of Thomas."),
            ("thomas_manages_bob", "Thomas is the manager of Bob."),
            ("bob_manages_mark", "Bob is the manager of Mark."),
            ("george_under_alice", "George reports to Alice."),
            ("george_manages_mark", "George is the manager of Mark."),
        ]
        for name, text in episodes:
            await graphiti.add_episode(
                name=name,
                episode_body=text,
                source=EpisodeType.text,
                source_description="org chart import",
                reference_time=now,
                group_id=GROUP_ID
            )

        # ---- ADD SUMMARY ----
        summary = (
            "Organization summary: Alice is the manager of Thomas. "
            "Thomas is the manager of Bob. Bob manages Mark. "
            "George reports to Alice and is also the manager of Mark. "
            "Management lines: Alice -> Thomas -> Bob -> Mark, George -> Mark; "
            "George also reports to Alice."
        )
        await graphiti.add_episode(
            name="org_summary",
            episode_body=summary,
            source=EpisodeType.text,
            source_description="org chart summary",
            reference_time=now,
            group_id=GROUP_ID
        )

        # ---- EXTRACT EDGES ----
        llm_response = await graphiti.extract_edges(group_id=GROUP_ID)
        if llm_response and isinstance(llm_response[0], list):
            llm_response = [item for sublist in llm_response for item in sublist]

        edges = ExtractedEdges(edges=llm_response)
        print(f">>> Extracted {len(edges.edges)} edges:")
        for edge in edges.edges:
            print(edge)

        time.sleep(2)
        print(">>> Ingestion finished. You can now query Graphiti with OpenAI.")

    finally:
        await graphiti.close()
        await driver.close()
        print(">>> Connection closed.")


if __name__ == "__main__":
    asyncio.run(main())
