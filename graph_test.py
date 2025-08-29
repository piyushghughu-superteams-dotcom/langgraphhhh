import asyncio
from dotenv import load_dotenv
import os

from graphiti_core import Graphiti
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.llm_client.openai_client import OpenAIClient, LLMConfig
from graphiti_core.embedder.openai import OpenAIEmbedder
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# FalkorDB connection
falkor_host = os.getenv("FALKORDB_HOST", "localhost")
falkor_port = int(os.getenv("FALKORDB_PORT", "6379"))

async def main():
    # Connect to FalkorDB
    driver = FalkorDriver(host=falkor_host, port=falkor_port)

    # Initialize Graphiti with OpenAI clients
    graphiti = Graphiti(
        graph_driver=driver,
        llm_client=OpenAIClient(
            config=LLMConfig(api_key=OPENAI_API_KEY, model="gpt-4o-mini")  
        ),
        embedder=OpenAIEmbedder(
            model_name="text-embedding-3-small"   # Embeddings for semantic search
        ),
        cross_encoder=OpenAIRerankerClient(
            config=LLMConfig(api_key=OPENAI_API_KEY, model="gpt-4o-mini")  
        )
    )

    try:
        question = "How is George related to Alice?"
        print(f"=== Query: {question} ===\n")

        # Perform semantic search + rerank + LLM
        results = await graphiti.search(question)

        print("\nSearch Results:")
        for result in results:
            print(f'UUID: {result.uuid}')
            print(f'Fact: {result.fact}')
            if hasattr(result, 'valid_at') and result.valid_at:
                print(f'Valid from: {result.valid_at}')
            if hasattr(result, 'invalid_at') and result.invalid_at:
                print(f'Valid until: {result.invalid_at}')
            print('---')

    finally:
        await graphiti.close()
        await driver.close()

if __name__ == "__main__":
    asyncio.run(main())
