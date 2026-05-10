"""
v3/graph_setup.py
=================
Seeds Memgraph with the airbag safety system KG.

Run once:
    python -m v3.graph_setup

Wipes the existing v3 airbag graph (nodes with v3_airbag=true) and
recreates all nodes + edges from ontology.py.
"""
from __future__ import annotations

from .db import run_write, run_query
from .ontology import ENTITIES, EDGES


def _label_str(labels: list[str]) -> str:
    return "".join(f":{l}" for l in labels)


def setup_graph(verbose: bool = True) -> None:
    """Drop and recreate the airbag KG in Memgraph."""

    # ── Wipe previous v3 airbag nodes ─────────────────────────────────────────
    run_write("MATCH (n {v3_airbag: true}) DETACH DELETE n")
    if verbose:
        print("Cleared existing v3_airbag nodes.")

    # ── Create nodes ──────────────────────────────────────────────────────────
    for guid, meta in ENTITIES.items():
        props = {**meta["properties"], "v3_airbag": True}
        label_str = _label_str(meta["labels"])
        prop_str = ", ".join(f"{k}: ${k}" for k in props)
        cypher = f"CREATE (n{label_str} {{{prop_str}}})"
        run_write(cypher, props)
        if verbose:
            print(f"  Created {meta['labels'][0]}: {meta['name']} ({guid})")

    # ── Create edges ──────────────────────────────────────────────────────────
    for src_guid, relation, tgt_guid, edge_props in EDGES:
        prop_str = ""
        if edge_props:
            prop_str = " {" + ", ".join(f"{k}: ${k}" for k in edge_props) + "}"
        cypher = (
            f"MATCH (src {{guid: $src_guid, v3_airbag: true}}), "
            f"      (tgt {{guid: $tgt_guid, v3_airbag: true}}) "
            f"CREATE (src)-[:{relation}{prop_str}]->(tgt)"
        )
        params = {"src_guid": src_guid, "tgt_guid": tgt_guid, **edge_props}
        run_write(cypher, params)
        src_name = ENTITIES[src_guid]["name"]
        tgt_name = ENTITIES[tgt_guid]["name"]
        if verbose:
            print(f"  Edge: {src_name} -[{relation}]-> {tgt_name}")

    # ── Verify ─────────────────────────────────────────────────────────────────
    node_count = run_query("MATCH (n {v3_airbag: true}) RETURN count(n) AS c")[0]["c"]
    edge_count = run_query(
        "MATCH (s {v3_airbag: true})-[r]->(t {v3_airbag: true}) RETURN count(r) AS c"
    )[0]["c"]
    print(f"\nGraph ready: {node_count} nodes, {edge_count} edges.")


if __name__ == "__main__":
    setup_graph()
