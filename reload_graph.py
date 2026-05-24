from archive.kg_gnn_rag_infra.graph_builder import load_corpus_into_graph, load_graph_to_memgraph
print("Step 1: Parsing ADC_cleaned corpus...")
res = load_corpus_into_graph("ADC_cleaned")
print(f"  Parsed: {len(res['nodes'])} nodes, {len(res['edges'])} edges")
print("Step 2: Loading into Memgraph...")
load_graph_to_memgraph(res)
print("Done!")
from v4.db import run_query
r = run_query("MATCH (n) RETURN count(n) AS c", {})
print(f"Memgraph node count: {r[0]['c']}")
