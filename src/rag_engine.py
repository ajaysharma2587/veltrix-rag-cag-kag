import os, json, cohere, chromadb
from dotenv import load_dotenv

load_dotenv()
co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

def run_rag_query(query: str, min_similarity: float = 0.45):
    client = chromadb.Client()
    col = client.get_or_create_collection("veltrix_live", metadata={"hnsw:space": "cosine"})
    docs = [
        open("data/veltrix_kyb_rulebook.md").read(),
        open("data/live_risk_alerts.json").read(),
        "Vendor V-91 onboarding profile: Registered to Aether Logistics Ltd."
    ]
    vecs = co.embed(texts=docs, model="embed-v4.0", input_type="search_document", embedding_types=["float"]).embeddings.float_
    col.add(documents=docs, embeddings=vecs, ids=["doc_1", "doc_2", "doc_3"])

    q_vec = co.embed(texts=[query], model="embed-v4.0", input_type="search_query", embedding_types=["float"]).embeddings.float_[0]
    res = col.query(query_embeddings=[q_vec], n_results=3)
    reranked = co.rerank(model="rerank-v3.5", query=query, documents=res["documents"][0], top_n=2)

    if not reranked.results or reranked.results[0].relevance_score < min_similarity:
        return "I don't have information about that in the Veltrix Clearing knowledge base."

    top_docs = [{"id": f"doc_{r.index}", "data": {"snippet": res["documents"][0][r.index]}} for r in reranked.results]
    chat = co.chat(model="command-a-03-2025", messages=[{"role": "user", "content": query}], documents=top_docs, temperature=0.0)
    return chat.message.content[0].text
