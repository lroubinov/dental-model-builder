# Third-party components

Draft prepared 2026-12-10 from package metadata and the projects' public repositories. It is an
inventory, not legal advice: check each licence text before distributing this application.

## Installed by the application (listed in pyproject.toml)

| Component | Licence | Notes |
|---|---|---|
| NumPy, SciPy, NetworkX | BSD-3-Clause | Notice required when redistributing. |
| trimesh | MIT | |
| Shapely | BSD-3-Clause | Bundles GEOS (LGPL-2.1). |
| mapbox-earcut | ISC | |
| manifold3d | Apache-2.0 | |
| PySide6 (Qt for Python) | LGPL-3.0, GPL-2.0 or GPL-3.0 | Use under the LGPL: link dynamically, do not modify Qt, ship the licence text. |
| PyVista, pyvistaqt | MIT | |
| VTK | BSD-3-Clause | |
| **MeshLib 3.2.0.75** | **"Non-commercial & education" licence (AMV Consulting)** | **Commercial use or redistribution needs a paid licence.** Used in `printable_edit.py`, `local_hole_fill.py`, `dynamic_sculpt.py` (mesh conversion, hole filling, relax, subdivide, decimate, self-intersection fixes). The installer does not bundle it: each user's pip downloads it. |

## Tooth recognition (installed on first use)

| Component | Licence | Notes |
|---|---|---|
| PyTorch, torchvision | BSD-style | |
| PyTorch3D | BSD-style (Meta custom licence) | |
| ShapeAXI (DCBIA-OrthoLab) | Apache-2.0 | Provides the DentalModelSeg model code. |
| DentalModelSeg weights | **No licence stated** | Downloaded from the Fly-by-CNN release page of DCBIA-OrthoLab, whose repository has no licence file. Ask the authors for written permission before commercial use. |

## Not part of the application

- pymeshfix (GPL-3.0 in its repository, AGPL-3.0 in the installed 0.18.1 metadata) is installed in the
  development environment only and is used by scripts under `experiments/` through files they load.
  The application does not import it and does not declare it as a dependency.
- The Python bootstrap installer fetched by the Windows installer comes from python.org (PSF licence).

## Recognition engines evaluated for backlog item 15 (not integrated)

ToothGroupNetwork, CrossTooth and 3DTeethSAM have no LICENSE file in their GitHub repositories. Their
code and weights cannot be reused without the authors' permission. 3DTeethSAM builds on SAM2 (Apache-2.0).

## If this application is ever distributed or sold

1. Obtain a commercial MeshLib licence or replace the 24 MeshLib calls listed above.
2. Ask the DCBIA-OrthoLab authors to confirm the licence of the DentalModelSeg weights.
3. Ship the licence texts of the components above (LGPL requires PySide6's).
4. Add a LICENSE file for this application's own code.
