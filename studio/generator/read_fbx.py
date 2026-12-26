"""Reads recorded movements from FBX files with Blender (bpy): python3 read_fbx.py out_folder file.fbx ...
Keeps for every file the bones at rest and the turn and place of each bone in every frame."""
import os
import sys

import bpy
import numpy as np


def one(path, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.fbx_import(filepath=path, use_anim=True, ignore_leaf_bones=False, anim_offset=0)
    scene = bpy.context.scene; rig = next(o for o in bpy.data.objects if o.type == "ARMATURE"); act = rig.animation_data.action if rig.animation_data else bpy.data.actions[0]
    a, b = (int(round(x)) for x in act.frame_range); bones = list(rig.pose.bones); rest = np.array([rig.data.bones[p.name].matrix_local for p in bones]); G = np.zeros((b - a + 1, len(bones), 4, 4), "f4")
    for t in range(a, b + 1):
        scene.frame_set(t); w = np.array(rig.matrix_world)
        G[t - a] = [w @ np.array(p.matrix) for p in bones]
    np.savez_compressed(out, names=[p.name for p in bones], parent=[bones.index(p.parent) if p.parent else -1 for p in bones], rest=np.array(rig.matrix_world) @ rest, G=G, rate=scene.render.fps / scene.render.fps_base); return G.shape


if __name__ == "__main__":
    for f in sys.argv[2:]:
        n = os.path.basename(f).split(".")[0].replace(" ", "_"); print(n, one(f, os.path.join(sys.argv[1], n + ".npz")), flush=True)
