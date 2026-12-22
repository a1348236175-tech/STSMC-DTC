# Road input for the simulations

Road geometry © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
The road database, including the adapted subgraph when supplied, is available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
This notice concerns the road database, not the software or third-party taxi or POI records.
The latter records are not part of the simulation inputs.

## File identity

Place one matching file in this directory. Run `python -B generate.py --check-road`
from the parent directory. SHA-256 is computed over file bytes, including line endings.
If both files exist, both are checked and the subgraph is used. Do not edit or reformat the JSON.

| File | SHA-256 |
|---|---|
| road_network.json | bf62dadcc0e8bed580ebecd18ee2e7fcde69cdea55e7dc48c02da57b0c2dae1b |
| wuhan_drive_network.graphml | 7ea405d6be043218285978787d3e06fdbf4750bb359a8d34fc5df3599fccbe96 |

## Provenance and processing

The source was the simplified OpenStreetMap drive network for the Wuhan area,
in EPSG:4326 (80,947 nodes and 193,102 directed edges). The GraphML metadata
records OSMnx 2.1.0 and a file creation time of 2026-05-09 20:08:45.
This is neither the taxi observation date nor an exact OSM snapshot timestamp.
The acquisition procedure was equivalent to the following, shown for provenance only:

```python
import osmnx as ox
G = ox.graph_from_bbox(bbox=(113.68, 29.96, 115.08, 31.36), network_type="drive")
ox.save_graphml(G, filepath="wuhan_drive_network.graphml")
```

The upstream map changes. A new download is **not** a replacement for the archived input.
If neither matching file is available, request the study subgraph from the authors.
There is no automatic download or substitution.

The function `road_graph` in `revision_baselines/roadmix_v1/prepare.py` retains nodes
in the box (west 114.23, south 30.56, east 114.33, north 30.66), selects the largest
strongly connected component, excludes self-loops and nonpositive lengths, keeps
the shortest parallel edge per direction, orients the road polylines and checks
their endpoints. The resulting 3,903-node, 8,581-edge graph is stored in NetworkX
node-link JSON format. The archived subgraph retains the temporary route_cost
field from the small generator check. It is not a measured traffic attribute.
With this file the extraction step is skipped, but the environment diagnostics,
routing, cohort generation and validation steps still run.
