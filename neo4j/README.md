## Setup

**To initialize the graph**, run `initialize.cypher` in Neo4j against the `test` database (create it first if it does not exist; the Python code connects to `test`). The script wipes any existing data first (`MATCH (n) DETACH DELETE n`), then builds the full graph.

The Android app does not use Neo4j: it loads the graph from `mobile/graph-runtime/src/main/assets/kg_data.json` and evaluates the conditions on-device.

**APOC plugin required** for runtime inference:
- Install via **Neo4j Desktop → Plugins → Install APOC**, or download from the APOC release page and place the JAR in the Neo4j plugins directory.
- Restart Neo4j after installing.


## Graph Schema

```
Exercise -[:HAS_PHASE]-> Phase -[:CHECK]-> FormError -[:REQUIRES_CORRECTION]-> Correction
```

Phase detection and form-error conditions are stored as Cypher expression strings on relationship properties and evaluated at runtime via APOC.


## Node Types and Properties

**Exercise**
- `code` — fixed value `'Exercise'`
- `name` — display name (e.g. `'Squat'`)
- `label` — identifier used in video filenames (e.g. `'squat'`, `'ttouchers'`, `'gmornings'`)

**Phase**
- `code` — phase identifier (e.g. `'DESCENDING'`, `'DEEP_SQUAT'`)
- `desc` — human-readable description

**FormError**
- `code` — error identifier (e.g. `'ERROR_FORWARD_LEAN'`)
- `desc` — description of the form issue
- `severity` — integer 1–3

**Correction**
- `code` — correction identifier (e.g. `'DRIVE_KNEES_OUT'`)
- `desc` — coaching cue shown to the user
- `priority` — integer 1–3


## Relationships and Properties

**`HAS_PHASE`** (Exercise → Phase)
- `expr` — Cypher condition on pose features (e.g. `"$hip_velocity < -0.2"`); evaluated at runtime to identify the current phase
- `description` — human-readable explanation

**`CHECK`** (Phase → FormError)
- `expr` — Cypher condition on pose features (e.g. `"$trunk_f_lean > 35"`); evaluated at runtime to detect the error
- `description` — human-readable explanation

**`REQUIRES_CORRECTION`** (FormError → Correction)
- no properties; maps each detected error to its corrective cue


## Exercises and Features Used

| Exercise (label) | Phases | Features evaluated |
| :--- | :--- | :--- |
| **Squat** (`squat`) | `DESCENDING`, `ASCENDING`, `STANDING`, `DEEP_SQUAT` | `hip_velocity`, `hip_angle`, `trunk_f_lean`, `knee_distance`, `ankle_distance` |
| **Toe Touchers** (`ttouchers`) | `STANDING`, `STRETCH_HOLD` | `trunk_f_lean`, `knee_angle`, `wrist_feet_distance`, `ankle_distance` |
| **Good Mornings** (`gmornings`) | `STANDING`, `BOTTOM` | `trunk_f_lean`, `elbow_head_offset`, `knee_angle`, `ankle_distance` |
| **Air Jump Rope** (`ajrope`) | `ACTIVE` | `wrist_body_distance`, `trunk_f_lean` |
| **High Knees** (`hknees`) | `DOWN`, `KNEE_UP` | `hip_angle`, `hip_knee_vertical`, `wrist_hip_vertical` |
| **Boxer Squat** (`bsquat`) | `PUNCH_TIMEOUT`, `DESCENDING`, `ASCENDING`, `STANDING`, `DEEP_SQUAT` | `punch_timeout`, `hip_velocity`, `hip_angle`, `trunk_f_lean` |
| **Gators** (`sgators`) | `ACTIVE` | `wrist_head_distance`, `trunk_f_lean` |

