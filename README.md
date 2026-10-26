<p align="center"><img src="Resources/AppIcon-256.png" width="128" alt="Neural Cloth Studio icon"></p>

# Neural Cloth Studio

Train **neural cloth** for real-time characters on a Mac. You give it a skinned body, a garment and some body motion,
and it trains a small network that adds pose-dependent wrinkles and dynamics to the garment. The result is cheap
enough for many characters on screen at once in a game. It's stateless or lightly stateful, so multiplayer needs no
cloth sync.

- **No simulation dataset.** Training is unsupervised. The network minimises the garment's physical energy directly
  (membrane strain, bending, gravity, body collision and inertia), following *Neural Cloth Simulation* (Bertiche,
  Madadi & Escalera, SIGGRAPH Asia 2022) and *SNUG* (Santesteban et al., CVPR 2022).
- **Engine-friendly output.** A trained model is a set of K blend shapes in the garment's rest space plus a tiny
  network that weights them from the pose. Any engine with morph targets and skinning can apply it: morph, then
  skin.
- **Apple-native, zero dependencies.** It trains on the GPU with MetalPerformanceShadersGraph, uses Accelerate on the
  CPU and SwiftUI with Liquid Glass for the app. It needs macOS 27 on Apple silicon.

## What's included
| Product | What it is |
|---|---|
| **Neural Cloth Studio.app** | A Liquid Glass app. Open a project, tune the material and network, train with live energy charts, and compare the plain-skinned and neural garment in a 3D viewport. |
| `neural-cloth` | The CLI: `demo`, `inspect`, `train`, `evaluate`. |
| `NeuralClothKit` | The library: project format, physics energies, MPSGraph trainer and model format. |

The app icon is an Icon Composer document, `Resources/NeuralClothStudio.icon`. `Scripts/make-app.sh` compiles it with `actool`, so it gets the Liquid Glass light, dark, clear and tinted appearances.

## Quick start
```sh
Scripts/make-app.sh                              # builds the app and the CLI into ./build
build/neural-cloth demo Sleeve.nclothproject     # a two-bone arm wearing a sleeve
build/neural-cloth train Sleeve.nclothproject -o Sleeve.nclothmodel
build/neural-cloth evaluate Sleeve.nclothproject Sleeve.nclothmodel
open "build/Neural Cloth Studio.app"
```

## Method
Pose features are the 6D rotations of the driver joints, plus the root's body-frame velocity and acceleration. Two
branches turn them into blend weights:
- a **static** MLP gives the quasi-static pose response, w_s;
- a **dynamic** GRU over the recent pose history gives w_d.

The garment displacement is D = (w_s + w_d) · B, where B is a learned basis of K rest-space blend shapes. The posed
garment is skinning applied to rest + D.

Training runs in two phases, each minimising the mean energy per frame:
1. The MLP and basis, on the quasi-static energy.
2. The GRU and its output head, adding inertia over consecutive frames.

The energy terms are:

| Term | Model |
|---|---|
| Membrane | Plane-stress Saint Venant–Kirchhoff on each triangle |
| Bending | Discrete-shell dihedral energy, 3‖e‖²/(A₁+A₂) weighting |
| Gravity | Lumped vertex mass × g |
| Collision | Cubic penalty below a margin along the nearest posed body normal |
| Inertia | m/(2Δt²)·‖x_t − 2x_{t−1} + x_{t−2}‖² (dynamic phase) |
| Pinning | Optional quadratic tether for waistbands and collars |

## Results on the demo sleeve
The built-in demo is a two-bone arm wearing a 1,176-vertex sleeve through an elbow flexion. A short schedule of
3,000 static and 1,000 dynamic steps trained in 64 s on an M5 MacBook Pro. Mean energy per frame over the 120-frame
sequence:

| Term | Plain skinning | Neural cloth |
|---|---|---|
| Membrane | 7.00 J | 0.37 J |
| Bending | 0.003 J | 0.25 J |
| Gravity | 0.015 J | 0.015 J |
| Collision | 19,081 J | 6.8 J |
| **Total** | **19,088 J** | **7.4 J** |

Plain skinning drives the sleeve deep into the arm at the elbow. The trained network lifts it out and spends a little
bending energy on the folds that result. Reproduce it with `neural-cloth evaluate`. The default schedule is 20,000 + 20,000 steps.

## File formats
**Project `Name.nclothproject/`.** A folder with `project.json` plus tightly packed little-endian arrays:
- `skeleton.rest.f32`, `skeleton.inverse_bind.f32`: joints × 16 floats, column-major;
- `body.*` and `garment.*`: `.vertices.f32` (V×3), `.triangles.u32` (T×3), `.joints.u16` (V×4) and `.weights.f32`
  (V×4);
- `garment.pinned.u32`: optional;
- `pose.<i>.rotations.f32`: frames × joints × quaternion xyzw (joint-local);
- `pose.<i>.root.f32`: frames × 3.

Units are metres, kilograms and seconds, with +Y up. Parents precede children in the skeleton.

**Model `Name.nclothmodel`.** In order:
1. `"NCLM"`, then a UInt32 version (1) and the UInt32 header length.
2. A JSON header: vertex count, K, driver joints, feature normalisation, layer sizes, fps and whether it has
   dynamics.
3. float32 tensors, starting with the static layers (row-major weights, then bias).
4. If it has dynamics: the GRU `Wz Wr Wn` (weights and bias), then `Uz Ur Un` (weights only), then the dynamic head.
5. The basis, K × 3V.

## Licence
MIT. See [LICENSE](LICENSE).
