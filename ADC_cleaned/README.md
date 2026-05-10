# ADC_cleaned — Engineering Documentation (NOT INCLUDED)

This directory must be populated with structured engineering artifact JSON files
from your AUTOSAR/ISO-26262 safety system module before running the pipeline.

## Why it is not in this repository

The files in this directory are proprietary engineering documentation belonging to
Infineon Technologies Pvt. Ltd. and cannot be redistributed. Only authorised users
of that system may use this pipeline with the original data.

---

## Expected directory contents

Place one JSON file per artifact category, named as follows:

```
ADC_cleaned/
├── _architecturalDecisions.json
├── _architecturalInformation.json
├── _componentPools.json
├── _configInterfaces.json
├── _configMacros.json
├── _configStructs.json
├── _dataTypes.json
├── _designDecisions.json
├── _designInformation.json
├── _dynamicViews.json
├── _errorCodes.json
├── _externalDependencies.json
├── _fileStructures.json
├── _globalVariables.json
├── _hardwareInterfaces.json
├── _interfaces.json
├── _localInterfaces.json
├── _macros.json
├── _memorySections.json
├── _packageInfo.json
├── _safetyAous.json
├── _securityAous.json
├── _softwareInterfaces.json
├── _staticData.json
├── _userManual.json
└── Adc_Info.json
```

---

## Required JSON schema per entity record

Each file is a JSON array (or dict of arrays). Every entity record must contain
at minimum the following fields:

```json
{
  "guid": "A1B2C3D4",
  "name": "ImpactSensor",
  "shortName": "ImpactSensor",
  "description": "Detects physical impact and triggers airbag deployment sequence.",
  "asilLevel": "ASIL-D",
  "type": "Component"
}
```

### Field reference

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `guid` | string (8-char hex) | **Yes** | Globally unique identifier within the module |
| `name` | string | **Yes** | Human-readable entity name |
| `shortName` | string | No | Abbreviated name |
| `description` | string | **Yes** | Full text description |
| `asilLevel` | string | No | ASIL rating: QM / A / B / C / D |
| `type` | string | **Yes** | Artifact category (see below) |
| `relations` | list[dict] | No | Cross-references to other GUIDs |

### Supported `type` values

```
Component, Function, Condition, Interface, SafetyReq, SecurityReq,
DesignDecision, ArchitecturalDecision, DataType, ErrorCode,
HardwareInterface, GlobalVariable, ConfigMacro, ConfigStruct,
MemorySection, StaticData, PackageInfo, FileStructure, UserManual,
DynamicView, ExternalDependency, LocalInterface, SoftwareInterface,
ConfigInterface, ArchitecturalInformation, DesignInformation
```

### Relation record format (inside `relations`)

```json
{
  "relationType": "CALLS",
  "targetGuid": "B2C3D4E5",
  "targetName": "AIRBAG_Deploy"
}
```

---

## Adapting to your own safety system module

1. Export your module's engineering artifacts to JSON following the schema above.
2. Place the files in this directory.
3. Run the graph loader:
   ```bash
   python -c "from v4.graph_setup import setup_graph; setup_graph(verbose=True)"
   ```
4. Regenerate training QA pairs (optional — required if entity set changes):
   ```bash
   # See data/README_data.md for the QA generation pipeline
   ```
5. Retrain the GNN on the new data (see gnn/ training instructions in the main README).

---

## Sample entity (for testing without real data)

A minimal synthetic sample is provided in `ADC_cleaned/sample_entity.json`.
Use it to verify the pipeline loads correctly before integrating real data.
