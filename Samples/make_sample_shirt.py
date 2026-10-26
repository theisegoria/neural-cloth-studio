# Builds Samples/Shirt.glb: a simple mannequin torso with arms, an armature (with a static
# root bone above the hips, like most game rigs), a loose short-sleeved shirt that is NOT
# skinned (Neural Cloth Studio transfers its weights) and two actions. Run headless:
#   /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
#       --python Samples/make_sample_shirt.py -- Samples/Shirt.glb
import math
import sys

import bmesh
import bpy
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "Shirt.glb"
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30

# Armature, T-pose, Z up (the glTF exporter converts to +Y up).
arm_data = bpy.data.armatures.new("Rig")
rig = bpy.data.objects.new("Rig", arm_data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
def bone(name, head, tail, parent=None, deform=True):
    b = arm_data.edit_bones.new(name)
    b.head, b.tail, b.use_deform = Vector(head), Vector(tail), deform
    if parent:
        b.parent = arm_data.edit_bones[parent]
    return b
bone("root", (0, 0, 0), (0, 0.25, 0), deform=False)
bone("hips", (0, 0, 0.98), (0, 0, 1.12), "root")
bone("spine", (0, 0, 1.12), (0, 0, 1.30), "hips")
bone("chest", (0, 0, 1.30), (0, 0, 1.50), "spine")
bone("neck", (0, 0, 1.50), (0, 0, 1.66), "chest")
for side, s in (("L", 1), ("R", -1)):
    bone(f"shoulder.{side}", (s * 0.04, 0, 1.46), (s * 0.17, 0, 1.46), "chest")
    bone(f"upperarm.{side}", (s * 0.17, 0, 1.46), (s * 0.45, 0, 1.46), f"shoulder.{side}")
    bone(f"forearm.{side}", (s * 0.45, 0, 1.46), (s * 0.72, 0, 1.46), f"upperarm.{side}")
bpy.ops.object.mode_set(mode="OBJECT")

# Body: torso, neck and arms fused by a voxel remesh into one closed surface.
def cylinder(radius, depth, location, rotation=(0, 0, 0), scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius, depth=depth, location=location, rotation=rotation)
    o = bpy.context.active_object
    o.scale = scale
    return o
parts = [cylinder(0.16, 0.66, (0, 0, 1.22), scale=(1, 0.68, 1)),
         cylinder(0.055, 0.22, (0, 0, 1.6)),
         cylinder(0.052, 0.66, (0.42, 0, 1.46), rotation=(0, math.pi / 2, 0)),
         cylinder(0.052, 0.66, (-0.42, 0, 1.46), rotation=(0, math.pi / 2, 0))]
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.072, location=(0.18, 0, 1.46))
parts.append(bpy.context.active_object)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.072, location=(-0.18, 0, 1.46))
parts.append(bpy.context.active_object)
bpy.ops.object.select_all(action="DESELECT")
for p in parts:
    p.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
body = bpy.context.active_object
body.name = body.data.name = "Body"
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
remesh = body.modifiers.new("Remesh", "REMESH")
remesh.mode, remesh.voxel_size = "VOXEL", 0.018
bpy.ops.object.modifier_apply(modifier="Remesh")
smooth = body.modifiers.new("Smooth", "SMOOTH")
smooth.factor, smooth.iterations = 0.6, 6
bpy.ops.object.modifier_apply(modifier="Smooth")
bpy.ops.object.shade_smooth()

# Shirt: the body's surface between the hem and the collar, short sleeves, pushed out 1.4 cm.
shirt = body.copy()
shirt.data = body.data.copy()
shirt.name = shirt.data.name = "Shirt"
scene.collection.objects.link(shirt)
bm = bmesh.new()
bm.from_mesh(shirt.data)
bm.normal_update()
doomed = [v for v in bm.verts if v.co.z < 1.0 or v.co.z > 1.555 or abs(v.co.x) > 0.36]
bmesh.ops.delete(bm, geom=doomed, context="VERTS")
for v in bm.verts:
    v.co += v.normal * 0.014
bm.to_mesh(shirt.data)
bm.free()
bpy.context.view_layer.objects.active = shirt
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(60))          # UV seams split vertices in glTF
bpy.ops.object.mode_set(mode="OBJECT")

# Skin the body to the rig with bone-heat weights; the shirt stays unskinned.
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type="ARMATURE_AUTO")

def material(name, rgba, rough):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    return m
body.data.materials.append(material("Skin", (0.62, 0.64, 0.68, 1), 0.7))
shirt.data.materials.append(material("Cotton", (0.16, 0.42, 0.86, 1), 0.9))

# Two actions: arms lowering with elbow bends, and a quick turn with a bounce.
def action(name, frames, keys):
    rig.animation_data_create()
    act = bpy.data.actions.new(name)
    rig.animation_data.action = act
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
    for f in range(frames + 1):
        scene.frame_set(f)
        t = f / scene.render.fps
        for pb in rig.pose.bones:
            pb.rotation_euler = (0, 0, 0)
            pb.location = (0, 0, 0)
        keys(t)
        for pb in rig.pose.bones:
            pb.keyframe_insert("rotation_euler", frame=f)
            pb.keyframe_insert("location", frame=f)
    rig.animation_data.action = None
    act.use_fake_user = True
    return act

def gesture(t):
    lower = 0.55 + 0.45 * math.sin(t * 2.1)
    for side, s in (("L", 1), ("R", -1)):
        p = rig.pose.bones
        # Bone-local axes: Z rolls about the bone, X bends it up and down.
        p[f"upperarm.{side}"].rotation_euler = (s * -1.1 * lower, 0, 0.25 * math.sin(t * 1.3))
        p[f"forearm.{side}"].rotation_euler = (0, 0, s * 0.9 * (0.5 - 0.5 * math.cos(t * 2.6)))
    rig.pose.bones["chest"].rotation_euler = (0, 0.12 * math.sin(t * 1.7), 0)

def turn(t):
    rig.pose.bones["hips"].location = (0, 0.03 * abs(math.sin(t * 4.0)), 0)
    rig.pose.bones["hips"].rotation_euler = (0, 0.5 * math.sin(t * 1.5), 0)
    rig.pose.bones["spine"].rotation_euler = (0.1 * math.sin(t * 3.0), 0, 0)
    for side, s in (("L", 1), ("R", -1)):
        rig.pose.bones[f"upperarm.{side}"].rotation_euler = (s * -1.2, 0, 0.3 * math.sin(t * 3.0 + s))

gesture_action = action("Gesture", 90, gesture)
action("Turn", 60, turn)
rig.animation_data.action = gesture_action

bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animations=True, export_skins=True)
print("wrote", out)
