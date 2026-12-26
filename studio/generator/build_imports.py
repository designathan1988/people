"""Writes how the game engine must import each picture and body: compressed for the graphics card, with smaller copies.
Usage: python3 build_imports.py"""
import glob
import json
import os

import paths

TEXTURE = """[remap]

importer="texture"
type="CompressedTexture2D"

[deps]

[params]

compress/mode=%d
compress/high_quality=%s
compress/normal_map=2
compress/channel_pack=0
mipmaps/generate=true
mipmaps/limit=-1
process/fix_alpha_border=false
process/premult_alpha=false
process/size_limit=%d
detect_3d/compress_to=0
"""
SCENE = """[remap]

importer="scene"
importer_version=1
type="PackedScene"

[deps]

[params]

meshes/ensure_tangents=true
meshes/generate_lods=false
meshes/create_shadow_meshes=false
meshes/force_disable_compression=true
skins/use_named_skins=true
animation/import=false
gltf/embedded_image_handling=0
"""


def main():
    n = 0; shoes = {k for k, v in json.load(open(os.path.join(paths.PEOPLE, "outfits", "outfits.json"))).items() if v["slot"] == "shoes"}
    for path in glob.glob(os.path.join(paths.PEOPLE, "**", "*"), recursive=True):
        name = os.path.basename(path); limit = 0
        if name.endswith(".glb"):
            text = SCENE
        elif name.endswith((".png", ".jpg")):
            # skin seen from further off, soft colours, or what is mixed in by parts: half the size does. Only the pores of the face need it all
            if name.startswith(("body_young", "body_old", "face_old")) or name == "face_young_pigment.jpg":
                limit = 2048
            elif name == "eye_map.png":
                limit = 1024
            elif name.rsplit("_", 1)[0] in shoes:
                limit = 512
            text = TEXTURE % (2, "true" if "/skins/" in path or "/faces/" in path or name == "crowd_1024.png" else "false", limit)
        else:
            continue
        with open(path + ".import", "w") as f:
            f.write(text)
        n += 1
    print(n, "import files")


if __name__ == "__main__":
    main()
