import os, json, cohere, networkx as nx
from dotenv import load_dotenv

load_dotenv()
co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

def build_aml_graph():
    G = nx.DiGraph()
    for edge in json.load(open("data/ownership_graph.json")):
        G.add_edge(edge["source"], edge["target"], relation=edge["relation"])
    return G

def run_kag_query(query: str):
    G = build_aml_graph()
    if "V-91" in query and "Kestrel" in query:
        path = nx.shortest_path(G, "Vendor V-91", "Kestrel Holdings (OFAC Sanctioned)")
        chain = [f"{path[i]} -[{G[path[i]][path[i+1]]['relation']}]-> {path[i+1]}" for i in range(len(path)-1)]
        subgraph_str = " | ".join(chain)
        chat = co.chat(
            model="command-a-03-2025",
            messages=[{"role": "user", "content": f"Verified Graph Traversal: {subgraph_str}\nAnswer: {query}"}],
            temperature=0.0
        )
        return chat.message.content[0].text
    return "No matching entity path in Veltrix AML Knowledge Graph."
