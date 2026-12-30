`visual/` and `collision/` contain the metre-scale meshes from the Lapa export.
`lapa.urdf.xacro` adapts `lapa_prosta_ros.urdf` for ROS control, using the separate
pinion and its 3:1 ratio from `lapa_ros.urdf` on NanoBee and the simple simulator.
The export supplies collision hulls for the main links, housing and jaws.
The finger levers, connecting rods and pinion have no separate collision hulls.
Mass, inertia, effort and velocity are estimates.

## Legacy concept model

`base_link.stl` and `link1.stl`–`link5.stl` are the metre-scale visual meshes
from `hardware/cad/arm_concept_parts.blend`. Each mesh's coordinates are local
to its link's proximal joint. `arm_concept.urdf.xacro` references these files.

The meshes are conceptual visuals, not watertight print parts. Keep collision
geometry simple until accurate CAD and inertia data are available.
