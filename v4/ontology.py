"""
v4/ontology.py
==============
Active ontology: re-exports from adc_ontology (real ADC KG, 1569 nodes).
"""
from __future__ import annotations

from .adc_ontology import ENTITIES, RELATIONS, CYPHER_TEMPLATES  # noqa: F401

# EDGES is airbag-only (static seed). ADC edges live entirely in Memgraph.
EDGES: list = []
