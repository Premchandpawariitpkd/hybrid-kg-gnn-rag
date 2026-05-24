from v4.db import run_query

# Test reverse references_via_ lookup for function callers (with _name IS NOT NULL filter)
print("=== TEST: Callers via dynamic type(r) STARTS WITH (filtered) ===")
rows = run_query(
    'MATCH (caller)-[r]->(callee {guid: $guid}) WHERE type(r) STARTS WITH "references_via_" AND caller._name IS NOT NULL RETURN DISTINCT caller._name as name ORDER BY caller._name',
    {"guid": "E18DFAE9-7AE2-4EA6-AEE3-82D5A44CCFF0"}
)
print(f"  Callers of Adc_lReportError (filtered, DISTINCT _name): {len(rows)}")
for r in rows: print("  ", r.get("name"))

# COUNT version (filtered)
rows_cnt = run_query(
    'MATCH (caller)-[r]->(callee {guid: $guid}) WHERE type(r) STARTS WITH "references_via_" AND caller._name IS NOT NULL RETURN count(DISTINCT caller._name) as cnt',
    {"guid": "E18DFAE9-7AE2-4EA6-AEE3-82D5A44CCFF0"}
)
print("  Filtered count:", rows_cnt)

# Test for design decision dependency: an01 - find entity for "ADC: Usage of DMA linked-list operation"
print()
print("=== TEST: Design decision reverse has_decisions ===")
ent = run_query(
    'MATCH (e) WHERE e._name CONTAINS "Usage of DMA linked-list" RETURN e._name as name, e.guid as guid LIMIT 3',
    {}
)
print("  DMA linked-list entity:", ent)

if ent:
    guid = ent[0]["guid"]
    rev = run_query('MATCH (src)-[r:has_decisions]->(e {guid: $guid}) WHERE src._name IS NOT NULL OR src.name IS NOT NULL RETURN DISTINCT coalesce(src._name, src.name) as name ORDER BY name', {"guid": guid})
    print("  has_decisions INCOMING:", [r.get("name") for r in rev])

# Test for Adc_lGetTimerHwType (an09/an10)
print()
print("=== TEST: Callers of Adc_lGetTimerHwType ===")
ent2 = run_query('MATCH (e) WHERE e._name = "Adc_lGetTimerHwType" RETURN e._name as name, e.guid as guid LIMIT 3', {})
print("  Entity:", ent2)
if ent2:
    guid2 = ent2[0]["guid"]
    callers = run_query(
        'MATCH (caller)-[r]->(callee {guid: $guid}) WHERE type(r) STARTS WITH "references_via_" AND caller._name IS NOT NULL RETURN DISTINCT caller._name as name ORDER BY caller._name',
        {"guid": guid2}
    )
    print("  Callers:", [r.get("name") for r in callers])

# Test an05 - "Which ADC functions rely on ADC: Configuration at AdcGroup level?"
# Expected: design decisions
print()
print("=== TEST: an05 - ADC: Configuration at AdcGroup level ===")
ent3 = run_query('MATCH (e) WHERE e.name CONTAINS "Configuration at AdcGroup level" OR e._name CONTAINS "Configuration at AdcGroup level" RETURN e.name as name, e._name as _name, e.guid as guid LIMIT 5', {})
print("  Entity:", ent3)
if ent3:
    for ex in ent3:
        g = ex["guid"]
        rev = run_query('MATCH (src)-[:has_decisions]->(e {guid: $guid}) RETURN DISTINCT coalesce(src._name, src.name) as name ORDER BY name LIMIT 10', {"guid": g})
        print(f"  Reverse has_decisions for {g[:8]}:", [r.get("name") for r in rev])
