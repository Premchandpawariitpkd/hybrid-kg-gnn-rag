"""
v3/adc_ontology.py
==================
Dynamic ADC ontology — lazily loads the real 1,569-node ADC KG from Memgraph
and exposes the same interface as the airbag ontology.py:

    ENTITIES   — {guid: {name, labels, properties, description}}
    RELATIONS  — {relation_name: {description, structural}}
    CYPHER_TEMPLATES — {template_name: cypher_string}

Nodes:  All have label 'Entity', identified by the 'guid' property.
Key node properties used:
    guid         — unique identifier
    _name        — entity name (e.g. 'Adc_Init', 'ADC_E_PARAM_GROUP')
    display      — display name (usually same as _name)
    _description — prose description (may contain HTML)
    _fqn         — fully qualified name (hierarchy path)
    ASIL         — safety integrity level
    Type         — entity sub-type where present
"""
from __future__ import annotations

import re


# ── Static relation registry ───────────────────────────────────────────────────
# These are all edge types present in the ADC KG.
# structural=True  → graph traversal (hop / GNN seed)
# structural=False → property-lookup (direct_lookup / Cypher)

RELATIONS: dict[str, dict] = {
    # ── Hierarchical / structural edges ──────────────────────────────────────
    "has_details": {
        "description": "node has detailed sub-entity specification child",
        "structural": True,
    },
    "has_desDec": {
        "description": "design decision architectural decision",
        "structural": True,
    },
    "has_decisions": {
        "description": "decisions choices architectural decisions options",
        "structural": True,
    },
    "has_cfgParam": {
        "description": "configuration parameter config interface parameter setting",
        "structural": True,
    },
    "has_memsec": {
        "description": "memory section code data memory allocation section",
        "structural": True,
    },
    "has_sm": {
        "description": "state machine software interface state transition",
        "structural": True,
    },
    "has_er": {
        "description": "error code error handling error report DET",
        "structural": True,
    },
    "has_cEleM": {
        "description": "configuration element member config struct member",
        "structural": True,
    },
    "has_dsInfo": {
        "description": "design information software design info",
        "structural": True,
    },
    "has_dependencies": {
        "description": "dependencies dependent modules external dependencies",
        "structural": True,
    },
    "has_headers": {
        "description": "header files file structure include files",
        "structural": True,
    },
    "has_srcs": {
        "description": "source files implementation files",
        "structural": True,
    },
    "has_context": {
        "description": "context scope applicability condition",
        "structural": True,
    },
    "has_plugins": {
        "description": "plugin extensions tool integration",
        "structural": True,
    },
    "has_images": {
        "description": "images diagrams figures illustrations",
        "structural": True,
    },
    "references_via_ElementGuid": {
        "description": "cross-reference element GUID reference link",
        "structural": True,
    },
    "references_via_function": {
        "description": "function call reference invocation caller callee",
        "structural": True,
    },
    # ── Property-lookup pseudo-relations ─────────────────────────────────────
    "has_rationale": {
        "description": "rationale explanation justification reasoning text",
        "structural": False,
    },
    "has_asil": {
        "description": "ASIL safety integrity level requirement property D C B A",
        "structural": False,
    },
    "has_description": {
        "description": "description text explanation property value",
        "structural": False,
    },
    "has_fqn": {
        "description": "fully qualified name path hierarchy module path property",
        "structural": False,
    },
    "has_type": {
        "description": "type classification category kind property",
        "structural": False,
    },
}

# ── Cypher templates ───────────────────────────────────────────────────────────
# No v3_airbag filter — queries the real ADC KG directly.
CYPHER_TEMPLATES: dict[str, str] = {
    "property_by_guid": "MATCH (e {{guid: $guid}}) RETURN e",
    "hop_by_guid": (
        "MATCH (src {{guid: $guid}})-[r:{relation}]->(tgt) "
        "RETURN tgt._name AS name, tgt.guid AS guid, tgt, type(r) AS relation"
    ),
    "reverse_hop_by_guid": (
        "MATCH (src)-[r:{relation}]->(tgt {{guid: $guid}}) "
        "RETURN src._name AS name, src.guid AS guid, src, type(r) AS relation"
    ),
    "bfs_subgraph": (
        "MATCH path=(seed {{guid: $guid}})-[*1..3]-(neighbour) "
        "RETURN DISTINCT neighbour.guid AS guid, neighbour._name AS name, neighbour"
    ),
    "all_nodes": (
        "MATCH (n) WHERE n.guid IS NOT NULL "
        "RETURN n.guid AS guid, n._name AS name, labels(n) AS labels"
    ),
    "all_edges": (
        "MATCH (src)-[r]->(tgt) "
        "RETURN src.guid AS src, tgt.guid AS tgt, type(r) AS relation"
    ),
    # ADC-specific: all outgoing edges from a node
    "all_hops_from_guid": (
        "MATCH (src {guid: $guid})-[r]->(tgt) "
        "RETURN tgt._name AS name, tgt.guid AS guid, tgt, type(r) AS relation, "
        "tgt._description AS desc"
    ),
    # Aggregation (AN): which functions call/reference a given entity?
    # Returns distinct caller _name values (filters out unnamed nodes)
    "reverse_callers_by_guid": (
        "MATCH (caller)-[r]->(callee {guid: $guid}) "
        "WHERE type(r) STARTS WITH 'references_via_' AND caller._name IS NOT NULL "
        "RETURN DISTINCT caller._name AS name, caller.guid AS guid "
        "ORDER BY caller._name"
    ),
    # Count version of above
    "reverse_callers_count_by_guid": (
        "MATCH (caller)-[r]->(callee {guid: $guid}) "
        "WHERE type(r) STARTS WITH 'references_via_' AND caller._name IS NOT NULL "
        "RETURN count(DISTINCT caller._name) AS cnt"
    ),
    # Aggregation (AN): which design decisions depend on a given decision?
    # Reverse has_decisions lookup
    "reverse_dependents_by_guid": (
        "MATCH (src)-[r:has_decisions]->(tgt {guid: $guid}) "
        "RETURN DISTINCT coalesce(src._name, src.name) AS name, src.guid AS guid "
        "ORDER BY name"
    ),
}


# ── Lazy ENTITIES dict ─────────────────────────────────────────────────────────
# Populated from Memgraph on first access. Implements the full dict interface
# so phase1.py and phase2.py can use it transparently.

def _strip_html(text: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:300]


def _build_description(node: dict) -> str:
    parts = []
    name = node.get("_name") or node.get("display") or ""
    if name:
        parts.append(name)
    fqn = node.get("_fqn", "")
    if fqn:
        # Last segment of the FQN is most descriptive
        parts.append(str(fqn).split("/")[-1])
    desc = node.get("_description", "")
    if desc and str(desc).strip():
        parts.append(_strip_html(str(desc)))
    return " ".join(parts)


class _LazyEntityDict(dict):
    """
    Dict that loads all ADC entities from Memgraph on first access.
    Exposes the same {guid: {name, labels, properties, description}} structure
    as the airbag ontology.
    """
    _loaded: bool = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            from .db import run_query
            rows = run_query(
                "MATCH (n) WHERE n.guid IS NOT NULL RETURN n ORDER BY n._name"
            )
            for row in rows:
                node = dict(row["n"])
                guid = node.get("guid", "")
                if not guid:
                    continue
                name = node.get("_name") or node.get("display") or guid
                self[guid] = {
                    "name": name,
                    "labels": ["Entity"],
                    "properties": node,
                    "description": _build_description(node),
                }
        except Exception as e:
            import warnings
            warnings.warn(f"[adc_ontology] Could not load entities from Memgraph: {e}")

    # Override all dict access methods to trigger lazy load
    def __getitem__(self, key):
        self._ensure_loaded()
        return super().__getitem__(key)

    def __iter__(self):
        self._ensure_loaded()
        return super().__iter__()

    def __len__(self):
        self._ensure_loaded()
        return super().__len__()

    def __contains__(self, key):
        self._ensure_loaded()
        return super().__contains__(key)

    def keys(self):
        self._ensure_loaded()
        return super().keys()

    def values(self):
        self._ensure_loaded()
        return super().values()

    def items(self):
        self._ensure_loaded()
        return super().items()

    def get(self, key, default=None):
        self._ensure_loaded()
        return super().get(key, default)


ENTITIES: _LazyEntityDict = _LazyEntityDict()
