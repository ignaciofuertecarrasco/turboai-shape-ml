<!-- header:start -->
<p align="center">
  <img src="assets/banner.png" alt="turboai-shape-ml" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ignaciofuertecarrasco/turboai-shape-ml/actions/workflows/ci.yml"><img src="https://github.com/ignaciofuertecarrasco/turboai-shape-ml/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CPU">
  <img src="https://img.shields.io/badge/NVIDIA-PhysicsNeMo-76B900?logo=nvidia&logoColor=white" alt="NVIDIA PhysicsNeMo">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a" alt="license MIT"></a>
</p>

<p align="center">
  <sub>Part of <a href="https://ignaciofuertecarrasco.github.io/cax-portfolio/"><b>One turbine vane, the whole CAX chain</b></a>: twelve small open-source projects around one public turbine benchmark</sub><br>
  <sub><a href="https://github.com/ignaciofuertecarrasco/TurboAI">CFD</a> · <a href="https://github.com/ignaciofuertecarrasco/openfoam-viscous-work">viscous work</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-surrogates">surrogates</a> · <b>shape ML</b> · <a href="https://github.com/ignaciofuertecarrasco/turboai-damage">damage</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent">agent</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-thermomech">CAD → FEA → CAM</a> · <a href="https://github.com/ignaciofuertecarrasco/cax-components">components</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-incidence">incidence</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-neural-operator">neural operator</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-multifidelity">multi-fidelity</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent-eval">agent evaluation</a></sub>
</p>
<!-- header:end -->

**Machine learning over the *shape* of a turbine blade: Gaussian-process surrogates on a six-parameter blade
family, a PhysicsNeMo MeshGraphNet that reads any mesh, and the design loop closed with OpenFOAM:
a minimum-loss blade (-10.5 % loss, confirmed by CFD) and blades designed from a target pressure distribution.**

<!-- glance:start -->
## At a glance

| **176** | **6×** | **none** | **−10 % / +20 %** |
|:-:|:-:|:-:|:-:|
| OpenFOAM blades, each with its own mesh | more accurate: Gaussian process vs MeshGraphNet in the family | loss of accuracy of the graph network outside the family | loss of the optimised blade at its design point / near choking, both by CFD |
<!-- glance:end -->


![shape optimisation](results/media/06_optimisation.png)

## Data

176 OpenFOAM RANS simulations of the VKI LS-89 vane (from [TurboAI](https://github.com/ignaciofuertecarrasco/TurboAI)), each on
its own blade and mesh:

* 128 training and 32 test blades from a six-parameter family (camber and thickness modes, stagger change),
  at random exit Mach number (0.70-1.05) and incidence (±10 deg);
* 16 **out-of-family** blades: family members with a local bump or dent that no parameter can describe.

![design space](results/media/04_design_space.png)

## Two surrogates, compared

| | Gaussian processes on the parameters (+ POD for the loading) | MeshGraphNet on the CFD mesh (NVIDIA PhysicsNeMo) |
|---|---|---|
| input | 6 shape parameters + operating point | the mesh itself (nodes, edges, wall distance) |
| output | loss, exit angle, mass flow, wall Mach distribution | full flow field (Mach, p, U) |
| wall Mach error, test blades | **0.0047** | 0.028 |
| wall Mach error, out-of-family blades | 0.0088 (doubles) | **0.025** (does not degrade) |
| cost | seconds to train | 3.6 h to train on a CPU, 326 k parameters |

With 128 training blades the graph network is six times less accurate than the Gaussian processes inside the
family; its advantage is that it does not need the parameters and does not degrade outside the family.
The hybrid model of [turboai-damage](https://github.com/ignaciofuertecarrasco/turboai-damage) combines the two.

![MeshGraphNet vs CFD on out-of-family blades](results/gnn/gnn_fields_ood.png)

## Design, verified by CFD

**Minimum loss at fixed exit angle and mass flow** (M2is = 0.90): the optimiser proposes a blade with the
suction-side loading moved aft; a new OpenFOAM run confirms ζ 4.80 % → 4.29 % (surrogate: 4.27 %), exit angle
within 0.05 deg and mass flow within 0.6 %.

![design](results/design/design.png)

**Is the optimum robust?** (`turboai_shape.robustness`, 20 CFD runs) An optimum found at one operating point has to
be checked on a finer mesh and away from that point before it means anything. Both blades were run on the coarse
and on the fine mesh at the design point, at exit Mach 0.80 and 1.00, and at ±10° of incidence:

![robustness of the optimised blade](results/design/robustness.png)

* The gain is a property of the blade, not of the mesh: -10.2 % on the fine mesh against -10.5 % on the coarse one.
* It holds at exit Mach 0.80 and at ±10° of incidence (-10 % to -11 %).
* **It does not hold near choking**: at exit Mach 1.00 the optimised blade loses 20 % more than the LS-89 and passes
  1.9 % more mass flow. Moving the suction-side loading aft removes loss at Mach 0.90, but at Mach 1.00 it raises
  the suction-side peak from Mach 1.15 to 1.22 and moves it from 88 % to 95 % of the axial chord: a stronger shock
  just upstream of the trailing edge.

The optimisation did what it was asked; the question was too narrow. A real design would optimise over a range of
operating points (for example a weighted loss at Mach 0.80, 0.90 and 1.00) with the mass flow constrained at
every one of them.

**Inverse design:** given a target isentropic Mach distribution, find the blade. A network gives a first guess in
about 10 ms, a constrained search over the Gaussian processes refines it, and every answer is checked with CFD:
an unseen CFD case is recovered to 0.2 % RMS in p/P01, and the measured VKI loading to 1.4 % on the suction side.
The search reports when several different blades give the same loading.

![inverse design](results/inverse/inverse.png)

## Quick start

```bash
pip install -e .        # plus the turboai core package; PhysicsNeMo and PyTorch Geometric for the graph network
python -m turboai_shape.train data/geo_v1.npz                          # Gaussian processes, POD-GP, MLP
python -m turboai_shape.shape_optimisation --M2is 0.9 --alpha 0        # optimise and check with CFD
python -m turboai_shape.inverse_loading --target aft:0.05              # inverse design
python -m turboai_shape.inverse_loading --target exp:MUR43             # match the measured loading
python -m turboai_shape.meshgraphnet predict --params a2=0.01,b1=-0.1 --bump upper,0.5,0.06,0.006 --M2is 0.9
```

The CFD checks call the OpenFOAM wrapper of the core package; `scripts/run.sh` loads OpenFOAM and the
Python environment.
Add `--no-cfd` to the optimisation and inverse-design commands to skip the CFD check; the results then go
to `*_no_cfd.json` and the published ones are left as they are. The `exp:` target needs the VKI measurements,
which `bash scripts/reproduce.sh geometry` in TurboAI downloads.

## Repository layout

| path | |
|---|---|
| `turboai_shape/train.py` | Gaussian processes, POD-GP and MLP ensemble on the shape family, figures |
| `turboai_shape/meshgraphnet.py` | graph construction from the CFD mesh, MeshGraphNet training and prediction |
| `turboai_shape/shape_optimisation.py` | constrained minimum-loss design with CFD check |
| `turboai_shape/inverse_loading.py` | inverse design from a target loading (network + refinement + CFD) |
| `data/geo_v1.npz` | the 176-case data set |
| `results/` | models, metrics, figures, animations |

<!-- footer:start -->
## The series

| # | Project | Question |
|:-:|---|---|
| 1 | [TurboAI](https://github.com/ignaciofuertecarrasco/TurboAI) | OpenFOAM CFD of a transonic vane, checked against the wind tunnel, with a Python API |
| 2 | [openfoam-viscous-work](https://github.com/ignaciofuertecarrasco/openfoam-viscous-work) | Viscous heating in the rhoSimpleFoam energy equation, added as an fvOption |
| 3 | [turboai-surrogates](https://github.com/ignaciofuertecarrasco/turboai-surrogates) | How few CFD runs does a millisecond surrogate need? |
| 4 | **turboai-shape-ml** (this one) | Gaussian processes or a graph network over blade shape? Design checked by CFD |
| 5 | [turboai-damage](https://github.com/ignaciofuertecarrasco/turboai-damage) | Where does a 0.4 mm defect hurt, and can a model tell without CFD? |
| 6 | [turboai-agent](https://github.com/ignaciofuertecarrasco/turboai-agent) | The toolbox as typed tools for an LLM agent (MCP) |
| 7 | [vane-thermomech](https://github.com/ignaciofuertecarrasco/vane-thermomech) | CAD → mesh → thermal, static and modal FEA of the cooled vane, CAM, ML data set |
| 8 | [cax-components](https://github.com/ignaciofuertecarrasco/cax-components) | CFD, FEA and a differentiable surrogate as Tesseract components |
| 9 | [vane-incidence](https://github.com/ignaciofuertecarrasco/vane-incidence) | What ±20° of off-design incidence does to loss, heat transfer and metal temperature |
| 10 | [turboai-neural-operator](https://github.com/ignaciofuertecarrasco/turboai-neural-operator) | Can a neural operator learn the whole flow field from the blade geometry alone? |
| 11 | [turboai-multifidelity](https://github.com/ignaciofuertecarrasco/turboai-multifidelity) | Many coarse-mesh runs and a few fine-mesh runs: how few fine runs are enough? |
| 12 | [turboai-agent-eval](https://github.com/ignaciofuertecarrasco/turboai-agent-eval) | How well do small local LLMs use simulation tools, and what does a harness add? |

Overview page: https://ignaciofuertecarrasco.github.io/cax-portfolio/

## License

MIT, see [LICENSE](LICENSE). The LS-89 geometry and measurements are from T. Arts et al., VKI TN-174 (1990).
<!-- footer:end -->
