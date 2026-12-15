# Changelog

## 2.1.0 candidate (unreleased)
- **Training interruption.** Ctrl-C saves the current model and requested checkpoint. A second interrupt exits immediately.
- **Model compatibility.** Import, evaluation and export check garment identity and the model's input joints together.
- **Training recovery.** Collapsed garment triangles are rejected, imported degenerate faces are removed and bending uses
  the shortest angular difference across a hinge. Training detects non-finite loss at the failing step and can resume
  from the last checkpoint at half the learning rate.

- **Engine inputs.** The C99 and Swift runtime exports build the same fixed-rate features used by training and baking.
- **Evaluation.** Compare inertia and pinning alongside the other energy terms. Review per-motion and held-out results.
- **Predicted contacts.** Optionally refresh training contacts against the displaced garment and resume with the same snapshot.
- **Optimiser options.** Train with cosine learning-rate decay, gradient clipping, or recurrent burn-in.
- **Garment UVs.** Preserve corner UVs in projects and export them at glTF seams and over USD mesh faces.
- **App and tool exports.** Export USD and reference runtimes from the app. Run garment checks from the CLI or MCP.
- **Heading-free input.** Opt in to a v4 model that can reuse the root rotation features as the character turns.
- **Japanese diagnostics.** Garment checks and import notes have Japanese text with the measured values.
- **SwiftPM app packaging.** Use the app version and file type declarations from the Xcode project and compile both languages.
- **File validation.** Reject oversized model and checkpoint tensors and use the first motion's rate for mixed-rate static runs.

## 2.0.0 — 2026-12-08
- **Release:** built through the Xcode project with automatic signing; Developer ID signed, not notarized (first launch:
  System Settings > Privacy & Security > Open Anyway). The `neural-cloth` tool now ships inside the app
  (`Contents/MacOS/neural-cloth`), signed with it. `Scripts/release.sh --signed-only` builds this kind of DMG.
- **Licence:** the project is now under the Apache License 2.0 (it was MIT); releases before 1 December 2026 stay MIT.
  The app's credits and copyright line say so.
- **Winding guard on import:** the body's faces are turned outward (consistently across shared edges, then each piece
  by its volume), so contact normals point out of the body. An inside-out body used to pull the garment inside it. The
  garment's winding is made consistent but never turned inside out. Import notes say what changed, and also flag a
  garment without UVs and a scene that isn't in metres.
- **Check Garment:** validation, body and garment winding (with a one-click, undoable fix), non-manifold garment edges,
  scale, where the garment sits, and a CPU dry run, each finding with what to do about it. Train runs it first and
  trains at once when it is clean (Settings > Training turns this off). Library: `GarmentCheck`, `MeshWinding`.
- **Training queue:** Pause holds the queue and keeps the running job's checkpoint; Resume continues it in place. Cancel
  All, overall progress with the time left for every job, elapsed time per job, and the loss curve kept across Pause.
- **Loss chart:** decimated to the lowest and highest value per bucket, so long runs stay quick to draw and spikes stay
  visible.
- **UI sounds:** cues for import, training started, finished and failed, a finished queue, a passed or failed
  qualification, a finished export and errors, played from `Resources/Sounds/<cue>.caf`. They follow the system's
  interface sound setting until set in Settings > Sounds (on/off and volume), are debounced, play once per queue rather
  than per job, and stay silent while a clip records.
- **Errors** say what happened and offer the fix as a button; a recent project that has moved is dropped with a clear
  message; recent projects appear on the welcome screen.
- **Look:** a deep indigo accent that lifts in dark appearance, design tokens for spacing and radii, a dark stage for
  everything floating over the viewport, tabbed Settings, and a default window that fits a 1440 x 900 screen.
- **Pin overlay** keeps the plain fabric's colour on free vertices (it rendered paler).
- **Qualify** reports frame by frame from the library, builds each body's contact search once and measures frames in
  parallel: `ClothInputQualification.evaluate(_:frameStride:chunk:shouldContinue:frame:)`.
- **Faster on the CPU:** training batches are packed straight into GPU buffers on the prefetch thread; the generated C
  and Swift runtimes compute the displacement row by row (same sums, one pass through the basis); fewer allocations in
  the contact search and checkpoint I/O.
- **Clip export** uses the current `AVAssetWriter` input receiver API (no deprecation warnings).
- **Model files encode deterministically** (sorted header keys); the format is unchanged.
- `ViewportGeometry` and `ViewportBody` (picking, the orbit camera, boundary loops, the mirror map, posing) moved into
  NeuralClothKit with tests; the app's models have their own test target.
- **Body shape input:** project schema 2 holds extra body shapes with the garment refitted to each, and model v3 takes
  bone length and radius per shape joint as inputs. Training measures each body against its own graded rest.
- **Gravity corpus:** a sequence can carry its own gravity, in both the features and the energy.
- **Weight range:** exported models move scale from weights into basis vectors so no corpus weight nears the engine's
  clamp. Displacement is unchanged.
- **`neural-cloth migrate`:** lifts a v2 model to v3 with unchanged output.
- **`neural-cloth qualify`:** checks clearance of the skinned garment over every motion and shape, with `--stride`.

## 1.0.0 — 2026-10-27
First public release.

- **Neural Cloth Studio.app**: a Liquid Glass app with a welcome screen, a glTF import sheet, a project sidebar
  with samples and recents, a glass toolbar and transport, a native inspector (fabric presets, network, schedule,
  driver joints), training progress with ETA and live energy charts, and a results card comparing energy against
  plain skinning. The RealityKit viewport has studio lighting, grounding shadows and stretch / body-contact overlays.
- **glTF import**: skinned or unskinned garments, seam welding, weight transfer, `_PIN` attributes, static-root
  removal, per-joint translations and LINEAR / STEP / CUBICSPLINE sampling.
- **Baked glTF export**: the rig, body and garment, with the trained model as K morph targets and a morph-weight
  track per animation.
- **CLI**: `scene`, `import`, `export-gltf`, plus `demo`, `inspect`, `train` and `evaluate`.
- **Unsupervised physics training** on the GPU with MPSGraph: a static MLP, a GRU for dynamics and a learned basis.
- Projects save as `.nclothproject` folders with the trained model inside. An Xcode project builds without a signing
  team, and `Scripts/release.sh` makes signed DMGs.
