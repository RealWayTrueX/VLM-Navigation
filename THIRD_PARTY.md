# Third-party sources and licensing status

This repository does not bundle complete upstream StreamVLN or Habitat source
trees, model weights, scenes, or task datasets. Obtain dependencies separately
from official sources under their applicable terms. A dependency's code
license does not automatically cover models or data.

`integrations/streamvln/` contains integration scripts and adaptation patches.
Patches include upstream code context and therefore contain third-party
material. Check the applicable sharing rights alongside the source; distributing
only a diff does not itself establish permission.

## Sources checked

| Component | Checked version | Official source and finding |
| --- | --- | --- |
| StreamVLN | `e48f6ff7e9201d93aae003e8f64b04c00cec13bc` | [Official source snapshot](https://github.com/InternRobotics/StreamVLN/tree/e48f6ff7e9201d93aae003e8f64b04c00cec13bc). No filename containing LICENSE, COPYING, or NOTICE was found in the complete file tree at this commit. This does not establish permission to redistribute the complete source. |
| Habitat-Lab / habitat-baselines | v0.2.4, `1639e1ae732ba1e84199a1a04b79c7243c3f8586` | The root [LICENSE](https://github.com/facebookresearch/habitat-lab/blob/1639e1ae732ba1e84199a1a04b79c7243c3f8586/LICENSE) at this snapshot was read and declares MIT. |
| Habitat-Sim | v0.2.4, `f179b584bcd713c5a2a998132211e2cae881d6d1` | The tag for this [official version](https://github.com/facebookresearch/habitat-sim/tree/f179b584bcd713c5a2a998132211e2cae881d6d1) was verified. Its [LICENSE](https://github.com/facebookresearch/habitat-sim/blob/f179b584bcd713c5a2a998132211e2cae881d6d1/LICENSE) and the checked distribution metadata both declare MIT. |
| StreamVLN Benchmark weights | v1_3; exact revisions are pinned in experiment records | Obtained from the model page linked by the [official StreamVLN documentation](https://github.com/InternRobotics/StreamVLN); not distributed here. Model cards and accompanying files require separate review. |
| SigLIP vision tower | Exact revisions are pinned in experiment records | [Official Google model page](https://huggingface.co/google/siglip-so400m-patch14-384). Obtain weights and accompanying files separately; do not infer sharing rights from a library license. |
| R2R-CE task annotations | R2R_VLNCE_v1-3 | [Official VLN-CE data instructions](https://jacobkrantz.github.io/vlnce/data). This repository does not bundle real annotations or training trajectories. |
| Matterport3D scenes | Obtained as needed for the task | Follow the access procedure on the [official Matterport3D page](https://niessner.github.io/Matterport/). This repository does not include scenes, navigation files, or download entry points that bypass access restrictions. |
| LangMap / PlaNaVid code | `3f2cd6e37a7f06818f515b480b0e81293a8269af` | [Official source](https://github.com/bo-miao/LangMap/tree/3f2cd6e37a7f06818f515b480b0e81293a8269af). Root license declares MIT for code. Instruction templates and task exclusions are adapted with [the upstream notice](integrations/langmap/UPSTREAM_LICENSE.txt). |
| LangMap annotations | `b6683a38d5ed441114cd62bc6426948b3d07a53f` | [Official dataset](https://huggingface.co/datasets/bo-miao/LangMap). CC BY-NC 4.0; annotations are downloaded separately, not distributed here. |
| HM3D / HM3D-Sem scenes | Not downloaded or tested in the LangMap offline phase | Obtain through [HM3D](https://aihabitat.org/datasets/hm3d/) and [HM3D-Sem](https://aihabitat.org/datasets/hm3d-semantics/) under their own access terms; existing MP3D assets do not substitute. |

These findings apply to the specified snapshots, not necessarily to later
versions or every third-party component they contain. Preserve the notices
required by each file and its source when using dependency material.

## Publication and project licensing

### Research demo imagery

The [eight navigation demos](doc/demos/2026-09-16/README.md) visualize StreamVLN
running in Habitat on Matterport3D scenes during the fixed 20-episode acceptance
run. The directory includes original-video checksums, per-episode results,
source attribution, and the [Matterport3D academic agreement](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf).

This is a limited research demonstration. The imagery remains subject to the
original agreement; public display does not grant redistribution rights for
model weights, raw scenes, or upstream code. See the video directory for its
source and usage notes.

### Repository code

The team has not yet selected a public license for its own work. No MIT,
Apache, or other LICENSE is added by default, and public visibility should not
be described as an open-source license grant. Source lists and installation
instructions do not replace permission checks.

Before distributing copied or modified third-party source, models, data, or
runtime artifacts, verify the specific sharing rights and retain required
source, copyright, and license notices. Adding a license for this project
cannot fill the licensing gap in the specified StreamVLN snapshot.
