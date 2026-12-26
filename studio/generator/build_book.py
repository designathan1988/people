"""Writes people.json: bodies, garments, haircuts, faces and where everything comes from."""
import glob
import json
import os

import pack
import paths

J = lambda *p: json.load(open(os.path.join(paths.PEOPLE, *p)))
LICENCES = [
    dict(what="Body shape, its targets (age, weight, muscle, origin), hands, feet and body skin layout: MakeHuman hm08 base mesh and the targets shipped with MPFB; reshaped to the game's skeleton", source="https://github.com/makehumancommunity/mpfb2 and https://github.com/makehumancommunity/makehuman", licence="CC0 1.0", holder="MakeHuman Community (Data Collection AB, Joel Palmius, Jonas Hauquier and others)"),
    dict(what="Face surface, mouth, teeth, eye shape and the 52 expression shapes: ICT-FaceKit light model; bent to the sixteen faces below", source="https://github.com/ICT-VGL/ICT-FaceKit", licence="MIT", holder="USC Institute for Creative Technologies"),
    dict(what="The sixteen faces, their form and the tint of their skin: people who do not exist, drawn by a trained network (StyleGAN2) and measured from three pictures each. NOT FOR SALE: the network learned from photographs under non-commercial licences; replace before the game is sold", source="https://github.com/csbhr/FFHQ-UV and https://github.com/NVlabs/stylegan2-ada-pytorch", licence="FFHQ-UV: non-commercial research; StyleGAN2: NVIDIA Source Code License, non-commercial; FFHQ pictures: CC BY-NC-SA 4.0", holder="Haoran Bai and others; NVIDIA"),
    dict(what="Measuring those faces: the head model HIFI3D++ and the network Deep3DFaceRecon; neither is in the delivery, only what was measured with them. NOT FOR SALE", source="https://github.com/czh-98/REALY and https://github.com/sicxu/Deep3DFaceRecon_pytorch", licence="Non-commercial research (HIFI3D++); MIT (Deep3DFaceRecon)", holder="Tencent AI Lab and others; Yu Deng, Sicheng Xu and others"),
    dict(what="Measures only: the proportions of the bodies were checked against ANSUR II (adults) and Snyder et al. 1977 (children); garments were cut to measures read from makers' specification sheets. No file of theirs is inside", source="https://www.openlab.psu.edu/ansur2/ , https://math.nist.gov/~SRessler/anthrokids/ and the sheets named in studio/generator/specs.py", licence="public data of the United States government; measures are facts", holder="U.S. Army Natick; University of Michigan"),
    dict(what="Whole performances: the movements talk, listen, argue, angry, laugh and nervous with their faces, and the acted faces of all other movements (library/acting.people). NOT FOR SALE: replace before the game is sold", source="https://github.com/PantoMatrix/PantoMatrix and https://huggingface.co/datasets/haiyangliu0/BEAT", licence="BEAT dataset, research and non-commercial use", holder="Haiyang Liu and others (BEAT, ECCV 2022)"),
    dict(what="Full recordings behind the other movements, 30 frames a second with fingers: Microsoft Rocketbox", source="https://github.com/microsoft/Microsoft-Rocketbox", licence="MIT", holder="Microsoft Corporation"),
    dict(what="Skeleton, reference joints and the names of the 61 movements; vehicles and walks as supplied, mended", source="reference/ folder supplied with the order", licence="Property of the game, supplied by its owner", holder="The game's owner"),
    dict(what="Haircuts afro, curls and curly_top: strands measured on real wigs, laid on these heads. NOT FOR SALE: replace before the game is sold", source="https://github.com/facebookresearch/CT2Hair", licence="CC BY-NC 4.0, no commercial use", holder="Yuefan Shen, Shunsuke Saito and others, Meta"),
    dict(what="All other loose and short haircuts, their side partings and fringes: strands drawn after real haircuts, laid on these heads. NOT FOR SALE and not to be passed on: research and personal experiments only; replace before the game leaves this house", source="http://www-scf.usc.edu/~liwenhu/SHM/database.html (USC-HairSalon)", licence="Non-commercial research and evaluation, no redistribution", holder="Liwen Hu, Chongyang Ma, Linjie Luo, Hao Li; University of Southern California"),
    dict(what="Haircut braids: braided strands laid on these heads. Named author and the same licence for what is made from them", source="https://download.blender.org/demo/geometry-nodes/hair_nodes-female_hair_styles.blend", licence="CC BY-SA", holder="Daniel Bystedt, Blender Studio"),
    dict(what="Pores, fine lines and shine of the face skin, and the iris of the eyes: a free photographed head, bent onto the neutral face; its shape is not used. NOT FOR SALE: replace before the game is sold", source="https://www.3dscanstore.com/blog/Free-3D-Head-Model", licence="Free for personal use only", holder="3D Scan Store"),
    dict(what="Photographs behind the body skins: aksel_skin and skin_male_african_middleage by Mindfront (pack skins02), and the skins shipped with MakeHuman; toned to each person", source="https://static.makehumancommunity.org/assets/assetpacks/skins02.html", licence="CC0", holder="Mindfront and the MakeHuman community"),
    dict(what="Weaves of the clothes: scanned cloth and leather from Poly Haven, and Fabric070 from ambientCG for the mesh", source="https://polyhaven.com and https://ambientcg.com", licence="CC0", holder="Poly Haven and ambientCG"),
    dict(what="How hair moves: elastic rods after the hair of Jolt Physics, rewritten for page and game (studio/src/rods.js, people_hair_sim.glsl). The whole licence text is in docs/JOLT_LICENCE.txt and has to stay with the game", source="https://github.com/jrouwe/JoltPhysics", licence="MIT", holder="Copyright 2026 Jorrit Rouwe"),
    dict(what="Body skin layout and garment pictures, the haircuts ponytail, bun and buzz, beards, garments, shoes, shaders, addon and studio", source="Made for this delivery by the generators in studio/generator", licence="Made for the game, handed over to its owner", holder="The game's owner"),
]


KEYS = ["colour", "tint2", "tint3", "pattern", "weave", "worn"]


def wardrobe():
    """outfits/outfits.json: every garment there is and its own colours, read from the garments themselves."""
    out = {}
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people"))):
        h = pack.read(f)[0]; look = h["look"]; name = os.path.basename(f)[:-7]
        out[name] = dict(slot=h["slot"], name=look["name"], **{k: look.get(k) for k in KEYS}, fits=[k for k in "fmgb" if "fit_" + k in h["arrays"]]); out[name]["pattern"] = look.get("pattern", "none")
    json.dump(out, open(os.path.join(paths.PEOPLE, "outfits", "outfits.json"), "w"), ensure_ascii=False, indent=1)


def main():
    wardrobe()
    order = ["%s_%s_%s" % (c["sex"], c["age"], c["wear"]) for c in J("library", "cast.json")["cast"]]
    bodies = [J("bodies", n, "body.json") for n in order if os.path.exists(os.path.join(paths.PEOPLE, "bodies", n, "body.json"))]
    for b in bodies:
        b.pop("made_from", None)  # of interest to the generator alone
    json.dump(dict(version=1, levels=dict(close=3.2, near=9, medium=40), bodies=bodies, garments=J("outfits", "outfits.json"), haircuts=J("hair", "hair.json"), beards=J("hair", "beard.json"),
                   faces=["face_%02d" % i for i in range(16)], crowd_views=dict(x=0, y=960, width=32, height=64, count=8, turn=45), licences=LICENCES), open(os.path.join(paths.PEOPLE, "people.json"), "w"), ensure_ascii=False, indent=1)
    print(len(bodies), "bodies")


if __name__ == "__main__":
    main()
