# Changelog

## Unreleased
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
