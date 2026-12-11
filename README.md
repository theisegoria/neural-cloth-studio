<p align="center"><img src="Resources/AppIcon-256.png" width="128" alt="Neural Cloth Studio icon"></p>

# Neural Cloth Studio

Train **neural cloth** for real-time characters on a Mac. You bring a skinned body, a garment and some animation as
glTF. Neural Cloth Studio trains a small network that adds pose-dependent wrinkles, folds and sway to the garment.
The result is cheap enough for many characters on screen at once. It's stateless or lightly stateful, so multiplayer
needs no cloth sync.

<p align="center"><img src="docs/images/studio.png" width="900" alt="Neural Cloth Studio with the sample shirt and the body-contact overlay"></p>

- **No simulation dataset.** Training is unsupervised. The network minimises the garment's physical energy directly
  (membrane strain, bending, gravity, body collision and inertia), following *Neural Cloth Simulation* (Bertiche,
  Madadi & Escalera, SIGGRAPH Asia 2022) and *SNUG* (Santesteban et al., CVPR 2022).
- **Bring your own garment.** Import any glTF 2.0 scene (`.glb` or `.gltf`) from Blender, Maya, Houdini or another
  DCC. The garment can be skinned to the body's rig, or left unskinned, and its weights are transferred from the body.
  See [Bring your own garment](docs/BRING_YOUR_OWN_GARMENT.md).
- **Engine-friendly output.** A trained model is a set of K blend shapes in the garment's rest space plus a tiny
  network that weights them from the pose. Any engine with morph targets and skinning can apply it: morph, then
  skin. You can also bake it over your animations into a glTF with morph targets that Blender, Unreal, Unity, Godot
  and three.js import directly.
- **Apple-native, zero dependencies.** It trains on the GPU with Metal Performance Shaders Graph, uses Accelerate on
  the CPU, and the app uses SwiftUI with Liquid Glass and RealityKit. It needs macOS 27 on Apple silicon.

## What's included
| Product | What it is |
|---|---|
| **Neural Cloth Studio.app** | A Liquid Glass app. Import a scene, tune the fabric and the network, train with live energy charts, then compare plain skinning and neural cloth in a 3D viewport with stretch and body-contact overlays. |
| `neural-cloth` | The CLI: `scene`, `import`, `demo`, `inspect`, `qualify`, `check`, `train`, `evaluate`, `migrate`, `export-gltf`, `export-usd`, `export-runtime`, `mcp`. |
| `NeuralClothKit` | The Swift library: glTF import and export, the project format, physics energies, the MPSGraph trainer and the model format. |
| `Samples/` | `Shirt.glb`, a mannequin in a loose T-shirt with two motions, and the headless Blender script that builds it. |

The app opens with two samples: a demo sleeve that's already trained, and the sample shirt.

## Download
Get the DMG from [Releases](https://github.com/theisegoria/neural-cloth-studio/releases/latest), open it and drag
Neural Cloth Studio to Applications. The `neural-cloth` tool is inside the app
(`Neural Cloth Studio.app/Contents/MacOS/neural-cloth`); link it onto your `PATH` as the DMG's *Command Line Tool.txt*
shows. Requires macOS 27 on Apple silicon. Release 2.0.0 is signed with a Developer ID but not notarized: on first launch macOS blocks it, so open it once, then choose
System Settings > Privacy & Security > Open Anyway.

## Build from source
Open `Neural Cloth Studio.xcodeproj` in Xcode 27 and run the **Neural Cloth Studio** scheme. Debug builds sign to run
locally; Release signing is automatic for the project's team, so to build your own Release set your team in Signing &
Capabilities. The scheme also builds the CLI (embedded in the app), and its tests run the library tests and a UI
screenshot tour. Without Xcode's IDE:

```sh
Scripts/make-app.sh                                   # SwiftPM build of the app and the CLI into ./build
swift test                                            # library and app tests
Scripts/release.sh   # archive, Developer ID export, notarization with the Apple ID signed in to Xcode, DMG
Scripts/release.sh --signed-only   # the same without notarization
```

The project is generated from `project.yml` with [XcodeGen](https://github.com/yonaskolb/XcodeGen). Run
`xcodegen generate` after you add files.

**Tests** use a Metal device for GPU training and parity. Set `NCS_BENCH_PROJECT` to benchmark real training input,
`NCS_RENDER_SCREENS` and `NCS_RENDER_MODE=image|layer` for app renders, or `NCS_APPEARANCE` and `NCS_SCREENSHOT_DIR`
for the Xcode UI tour.

## Quick start (CLI)
```sh
neural-cloth scene Samples/Shirt.glb                        # list meshes and animations
neural-cloth import Samples/Shirt.glb -o Shirt.nclothproject
neural-cloth check Shirt.nclothproject --batches 2           # CPU garment and training-input checks
neural-cloth train Shirt.nclothproject -o Shirt.nclothmodel  # Ctrl-C stops and keeps the model so far
neural-cloth evaluate Shirt.nclothproject Shirt.nclothmodel  # energy per frame vs plain skinning
neural-cloth export-gltf Shirt.nclothproject Shirt.nclothmodel -o Shirt-neural.glb
```

Before a long run, `neural-cloth train Shirt.nclothproject -o Shirt.step0.nclothmodel --dry-run 4` checks the project
without the GPU. It builds the training dataset and prepares four real batches through the trainer's own input path. It
measures the energy of the skinned garment and of the untrained step-0 network on those frames, and reports the time per
batch, the bytes fed to the GPU per step and the parameter count. Then it writes the step-0 network in the trained model
format, with the project's provenance, so an engine's import can be tested before training. The model is untrained, and
its name says so. Long runs take `--checkpoint FILE --checkpoint-interval N`, and `--resume FILE` continues one after
Ctrl-C or a crash.

## Using a trained model in an engine
At each fixed simulation tick, using the model's training frame rate:
1. Build the feature vector with `NeuralClothFeatures.push` (Swift) or `ncr_features` (C99). Pass unit xyzw
   quaternions in driver-joint order, the root rotation and translation, world-space gravity, and shape
   length/radius pairs in header order when present. The builder emits the first two columns of each driver
   rotation, root-frame velocity and acceleration, root-frame gravity for model v2 and later, and the shape pairs.
   The first root translation fills both missing previous samples at the start of a clip.
2. Normalise it with the model's feature mean and scale.
3. Run the static MLP (ReLU hidden layers) and, if the model has dynamics, one GRU step plus its output head. Add the
   two to get the K blend weights.
4. Apply the K blend weights to the morph targets, then skin. Hold or interpolate the weights between fixed ticks.
   Reset both the feature history and GRU state when starting a new clip. When a UV seam splits a render vertex,
   gather its displacement from the corresponding simulation vertex for each render vertex at the seam.

The network is a few hundred thousand multiply-adds, small enough to run on the CPU per character, or batched on the
GPU. For cutscenes or tools that only play baked animation, `export-gltf` writes the weights as a morph-weight track,
so no runtime is needed.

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
4,000 static and 2,000 dynamic steps (the demo's own schedule) trained in 83 s on an M5 MacBook Pro. Mean energy per frame over the 120-frame
sequence:

| Term | Plain skinning | Neural cloth |
|---|---|---|
| Membrane | 7.00 J | 0.42 J |
| Bending | 0.003 J | 0.25 J |
| Gravity | 0.015 J | 0.015 J |
| Collision | 19,081 J | 7.1 J |
| **Total** | **19,088 J** | **7.8 J** |

Plain skinning drives the sleeve deep into the arm at the elbow. The trained network lifts it out and spends a little
bending energy on the folds that result. Reproduce it with `neural-cloth evaluate`. The default schedule is 20,000 + 20,000 steps.

## File formats
**Project `Name.nclothproject/`.** A folder with `project.json` plus tightly packed little-endian arrays:
- `skeleton.rest.f32`, `skeleton.inverse_bind.f32`: joints × 16 floats, column-major;
- `body.*` and `garment.*`: `.vertices.f32` (V×3), `.triangles.u32` (T×3), `.joints.u16` (V×4) and `.weights.f32`
  (V×4);
- `garment.pinned.u32`: optional;
- `pose.<i>.rotations.f32`: frames × joints × quaternion xyzw (joint-local);
- `pose.<i>.root.f32`: frames × 3;
- `pose.<i>.translations.f32`: optional frames × joints × 3 local joint translations, for rigs that move joints below the root;
- `shape.<i>.body.f32` and `shape.<i>.garment.f32`: optional per-vertex deltas for each extra body shape, with the
  garment refitted to that body;
- `shape.<i>.rest.f32`, `shape.<i>.inverse_bind.f32`: that shape's skeleton, joints × 16 floats;
- `garment.cornerUVs.f32`: optional UV pairs in triangle-corner order, indicated by `garmentCornerUVs` in the manifest.
- `model.nclothmodel`: the trained model, when the app saved one with the project.

A sequence may carry its own `gravity` in `project.json`, so a corpus can repeat a motion under different gravity.
`training.shapeJoints` names the joints measured for the body-shape input. Schema 1 projects still load.

Units are metres, kilograms and seconds, with +Y up. Parents precede children in the skeleton.

**Model `Name.nclothmodel`.** In order:
1. `"NCLM"`, then a UInt32 version (3 by default, 4 with heading-free root features) and the UInt32 header length.
2. A JSON header: vertex count, K, driver joints, feature normalisation, layer sizes, fps and whether it has
   dynamics, plus provenance digests and the shape joints.
3. float32 tensors, starting with the static layers (row-major weights, then bias).
4. If it has dynamics: the GRU `Wz Wr Wn` (weights and bias), then `Uz Ur Un` (weights only), then the dynamic head.
5. The basis, K × 3V.

The input is 6 per driver joint, then root velocity, acceleration and gravity (9), then 2 per shape joint: the length of
the joint's longest child bone and the mean distance from that bone of the vertices it dominates. These are measured from
the body itself, so any body on the skeleton can be fed in without a shared coefficient space.

Set `training.rootFeatures` to `headingFree` or train with `--root-features heading-free` to remove yaw from
the root joint's rotation feature. Version 4 requires `rootFeatures: "headingFree"` in the model header. The
runtime feature builders apply the same transform. Root-frame velocity, acceleration and gravity still use
the original root orientation.

Version 1 and 2 files still load. `neural-cloth migrate` lifts v2 to v3 with zero weights on the new inputs, so its
output is unchanged for every shape. A v1 file has no gravity input or provenance and has to be retrained.

## Licence
Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases before 1 December 2026 were MIT.
