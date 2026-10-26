# Bring your own garment

Neural Cloth Studio imports a glTF 2.0 scene that contains:

- **a body**: a mesh skinned to an armature (the character, or just the parts the garment touches);
- **a garment**: a second mesh, either skinned to the same armature or unskinned and placed on the body in the rest pose;
- **one or more animations** of the armature: the motions the garment should learn to follow.

Units are metres with +Y up, which is what glTF exporters write by default.

## From Blender
1. Model or fit the garment on the body in the armature's rest pose. Leave about 3–15 mm of space between the
   garment and the skin; the collision margin in the inspector keeps the cloth that far out.
2. Either parent the garment to the armature (with weights from *Data Transfer* or *With Automatic Weights*) or
   leave it unparented. Unparented garments get their weights from the nearest point on the body.
3. Optional: pin vertices that must follow the body exactly, such as a waistband or a collar. Add a float attribute
   named `_PIN` (*Object Data Properties › Attributes*) set to 1 on those vertices and 0 elsewhere.
4. Put each motion in its own action. Push them down into the NLA, or keep them as actions with a fake user.
5. *File › Export › glTF 2.0*: choose **glTF Binary (.glb)**, and under *Data* enable **Skinning** and, if you used
   `_PIN`, **Attributes**. Under *Animation*, export **Actions**. Turn off **Compression** (Draco).

Then drop the `.glb` on the app (or choose *File › Import glTF Scene…*), check that the body and garment are right in
the import sheet, and train.

## What the importer does
- **Welds seams.** glTF splits vertices along UV and normal seams. The importer merges coincident vertices, so the
  cloth is one connected surface and can't tear along a seam.
- **Transfers weights.** It does this for unskinned garments, by interpolating the skin weights of the closest
  point on the rest-posed body.
- **Removes a static root bone.** A root bone that carries no weight and doesn't move (common in game rigs) is
  removed, so the network sees the motion of the joint that actually moves, usually the hips.
- **Samples animations.** Every chosen animation is sampled at the chosen frame rate (LINEAR, STEP and CUBICSPLINE
  interpolation). Joint translations are kept when joints below the root move.
- **Picks driver joints.** It starts from the joints that carry garment weight, plus their parents; you can change
  them in the inspector.

## Tips
- **Size.** A garment of 2,000–10,000 vertices trains in minutes. Very dense garments train slower and gain little,
  so decimate for training and transfer the result if you need to.
- **Motions.** More varied motion teaches better wrinkles. A few seconds each of the poses the character really uses
  (walk, turn, reach, crouch) beat one long take.
- **Fabric.** Start from a preset. Higher bending stiffness gives fewer, larger folds; lower areal density gives
  lighter, livelier cloth.
- **Checking.** After training, switch the overlay to *Body Contact*. Red areas still pass through the body. More
  dynamics steps, a larger collision margin or a looser garment fit usually fix them.
