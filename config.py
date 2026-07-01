from neo4j import GraphDatabase
import ollama

# -------- Neo4j Config (HARDCODED) --------
NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "Neo4j@1234"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD)
)

# -------- Local LLM via Ollama --------
def llm_call(prompt: str) -> str:
    response = ollama.chat(
        model="phi",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response["message"]["content"]
