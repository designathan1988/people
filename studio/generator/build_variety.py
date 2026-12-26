"""Writes what people may look like: the cast of sixteen and the lists a seed draws from. The page and the game read the same files."""
import json
import os

import paths

SKIN = [.25, .45, .6, .8, 1.0, 1.3, 1.6, 1.9, 2.3, 2.7, 3.1]
CLOTH = ["#d9d5cc", "#22242a", "#3d4a5c", "#8c2f39", "#1f6b45", "#c27a3e", "#a8793e", "#4f6b5a", "#7a5a78", "#2b4a7e", "#2f5d62", "#d9a441", "#5c6470", "#93a7b8", "#e8e4da", "#6b3f3a"]
DARK = ["#2a2f3d", "#1b1c22", "#3b3630", "#474c55", "#39353a", "#23283a", "#5a5146"]
DENIM = ["#41597c", "#2c3a55", "#6d87a8", "#25282f"]
SHOE = ["#e9e7e1", "#1f2126", "#2b4a7e", "#8c2f39", "#5d6470", "#c9b79a"]
LEATHER = ["#2a1a12", "#6b3f24", "#17130f", "#7a5230"]

WEAR = {
    "f": {
        "casual": dict(top=["tee_fitted", "tee_long", "blouse", "tank", "denim_jacket", "sweater"], bottom=["jeans_slim", "skirt_flared", "trousers_wide", "jeans_slim"], full=["dress_summer", "dress_long"], shoes=["sneaker", "flats", "hightop", "boot"]),
        "sport": dict(top=["tank", "tee_fitted", "track_jacket"], bottom=["leggings", "leggings", "joggers"], full=[], shoes=["runner"]),
        "smart": dict(top=["blouse", "shirt_fitted", "sweater"], bottom=["skirt_midi", "trousers_wide", "skirt_pencil"], full=["dress_office"], shoes=["flats", "loafer", "boot"]),
        "business": dict(top=["blazer_fitted"], bottom=["trousers_wide", "skirt_pencil"], full=[], shoes=["flats", "loafer"])},
    "m": {
        "casual": dict(top=["tee", "tee_wide", "hoodie", "shirt_short", "tee_long", "denim_jacket", "polo"], bottom=["jeans", "shorts", "joggers", "jeans"], full=[], shoes=["sneaker", "hightop", "boot"]),
        "sport": dict(top=["jersey", "tee_wide", "track_jacket"], bottom=["shorts_sport", "joggers"], full=[], shoes=["runner"]),
        "smart": dict(top=["shirt", "polo", "sweater"], bottom=["trousers"], full=[], shoes=["loafer", "oxford"]),
        "business": dict(top=["blazer"], bottom=["trousers"], full=[], shoes=["oxford"])},
    "g": {
        "casual": dict(top=["tee", "hoodie", "tee_long", "sweater"], bottom=["jeans", "joggers", "shorts"], full=["dress_summer"], shoes=["sneaker", "hightop"]),
        "sport": dict(top=["jersey", "track_jacket"], bottom=["joggers"], full=[], shoes=["runner"])},
    "b": {
        "casual": dict(top=["tee", "hoodie", "polo", "tee_long"], bottom=["jeans", "shorts", "joggers"], full=[], shoes=["sneaker", "hightop"]),
        "sport": dict(top=["jersey", "track_jacket"], bottom=["shorts_sport", "joggers"], full=[], shoes=["runner"])}}
HAIR = {"f": ["long_straight", "long_wavy", "curly", "bob", "shoulder", "blowout", "swept", "bangs", "curls", "braids", "ponytail", "bun", "pixie", "afro"], "m": ["side_part", "slick_back", "fade", "curly_top", "buzz", "fade", "side_part", "quiff", "curtains", "mop"],
        "g": ["long_straight", "long_wavy", "curly", "shoulder", "ponytail", "bob", "bangs", "curls", "braids", "afro"], "b": ["side_part", "fade", "curly_top", "buzz", "mop", "curtains"]}
CURLY = ["curly", "curls", "afro", "braids", "curly_top", "bun", "ponytail", "fade", "buzz"]
HAIR_COLOUR = ["#0d0908", "#1a110c", "#2a1a10", "#3a2416", "#5a3a20", "#7d5a34", "#a5783f"]
EYES = [["#1c0e07", "#5a3a22"], ["#0c0604", "#2c1a10"], ["#241609", "#553c22"], ["#1e2416", "#525a40"], ["#222f3a", "#6a7d88"]]


def g(name, colour=None, **k):
    return dict(name=name, **({"colour": colour} if colour else {}), **k)


def person(i, sex, age, wear, skin, hair, outfit, **k):
    a = dict(id="person_%02d" % i, seed=100 + i * 7, body=i, skin=dict(melanin=skin, age=k.pop("skin_age", None) or {"adult": .15, "young": .03, "elder": .85, "child": 0}[age], freckles=k.pop("freckles", 0), oil=k.pop("oil", .30 if sex == "m" and age != "child" else .20), pores=.4 if age == "child" else .8, blood=k.pop("blood", .85)),
             face=dict(base="face_%02d" % i, traits=k.pop("traits", {})), hair=hair, outfit=dict(dict(top=None, bottom=None, full=None, shoes=None, accessory=None), **outfit))
    a.update(k)
    return dict(name=k.get("name", ""), sex=sex, age=age, wear=wear, appearance=a)


CAST = [
    person(0, "f", "adult", "casual", .85, dict(style="long_wavy", color="#2a1a10", tip_color="#6b4526"), dict(top=g("tee_fitted"), bottom=g("jeans_slim"), shoes=g("sneaker")), brows=dict(density=.6), eyes=dict(dark="#241609", light="#553c22"), makeup=dict(lips=.25, lip_color="#a8505a", mascara=.5)),
    person(1, "f", "adult", "sport", 2.3, dict(style="ponytail", color="#0d0908"), dict(top=g("tank", "#c2473f"), bottom=g("leggings"), shoes=g("runner", "#3a3f4a", tint3="#c2473f")), brows=dict(density=.55), makeup=dict(lips=.3, lip_color="#7a2f35", mascara=.6), eyes=dict(dark="#0c0604", light="#2c1a10")),
    person(2, "f", "adult", "smart", .42, dict(style="bob", color="#6e3b1f"), dict(top=g("blouse", "#2f5d62"), bottom=g("skirt_midi"), shoes=g("flats", "#5a2a2a")), freckles=.5, brows=dict(density=.6), makeup=dict(lips=.2, lip_color="#b0605c", mascara=.5), eyes=dict(dark="#1e2416", light="#525a40")),
    person(3, "f", "adult", "business", .75, dict(style="bun", color="#120c0a"), dict(top=g("blazer_fitted"), bottom=g("trousers_wide", "#2b2a30"), shoes=g("flats", "#1c1a1a")), makeup=dict(lips=.55, lip_color="#8a2f35", eyes=.35, mascara=.7), brows=dict(density=.5)),
    person(4, "f", "young", "casual", 1.7, dict(style="curls", color="#1f120b"), dict(full=g("dress_summer", "#3f7a72", tint2="#f2e6c8"), shoes=g("hightop", "#e9e5da")), brows=dict(density=.7)),
    person(5, "f", "elder", "casual", .55, dict(style="bob", color="#4a3a30", grey=.92), dict(top=g("sweater", "#6d7f95"), bottom=g("trousers_wide", "#4a443d"), shoes=g("loafer", "#4a3226")), brows=dict(density=.4), makeup=dict(lips=.35, lip_color="#9a4a4a", blush=.35)),
    person(6, "f", "child", "casual", 1.0, dict(style="long_straight", color="#1f130c", fringe=1, length=.66), dict(top=g("tee", "#e4c65a", tint2="#ffffff", pattern="stripes"), bottom=g("jeans"), shoes=g("hightop", "#b8434e")), brows=dict(density=.35)),
    person(7, "f", "child", "sport", 2.4, dict(style="braids", color="#0f0a08"), dict(top=g("jersey", "#5b3f8c", tint2="#f0ead8"), bottom=g("joggers"), shoes=g("runner", "#ece8df", tint3="#5b3f8c")), brows=dict(density=.6), eyes=dict(dark="#0c0604", light="#2c1a10")),
    person(8, "m", "adult", "casual", .65, dict(style="side_part", color="#23160e"), dict(top=g("tee"), bottom=g("jeans"), shoes=g("sneaker")), beard=dict(style="short", length=.8, shadow=.5), brows=dict(density=1)),
    person(9, "m", "adult", "sport", 1.9, dict(style="fade", color="#0c0806"), dict(top=g("tee_wide", "#2f3a46"), bottom=g("shorts_sport", "#20242c", tint2="#d9a441"), shoes=g("runner", "#1f2126", tint3="#d9a441")), beard=dict(style="goatee", length=.7, shadow=.4), brows=dict(density=.8), eyes=dict(dark="#0c0604", light="#2c1a10")),
    person(10, "m", "adult", "smart", 2.8, dict(style="curly_top", color="#0b0706"), dict(top=g("shirt", "#9db4c9"), bottom=g("trousers", "#3a3630"), shoes=g("loafer")), beard=dict(style="short", length=.7, shadow=.5), brows=dict(density=1), eyes=dict(dark="#0c0604", light="#2c1a10")),
    person(11, "m", "adult", "business", .7, dict(style="slick_back", color="#17100c", grey=.12), dict(top=g("blazer"), bottom=g("trousers", "#23283a"), shoes=g("oxford")), skin_age=.35, beard=dict(style="none", length=1, shadow=.8), brows=dict(density=1), eyes=dict(dark="#2b3237", light="#8c989c")),
    person(12, "m", "young", "casual", 1.3, dict(style="curly_top", color="#2a1a10"), dict(top=g("hoodie", "#8c4a34"), bottom=g("jeans", "#2c3a55"), shoes=g("hightop")), brows=dict(density=.65), eyes=dict(dark="#241609", light="#553c22")),
    person(13, "m", "elder", "casual", 1.1, dict(style="side_part", color="#3a2e28", grey=.88), dict(top=g("shirt_short"), bottom=g("trousers", "#6b6152"), shoes=g("loafer", "#3a261a")), beard=dict(style="moustache", length=1, shadow=.2), brows=dict(density=1)),
    person(14, "m", "child", "casual", .5, dict(style="side_part", color="#3b2616", length=.9, volume=.85), dict(top=g("tee", "#3f6f93", tint2="#f2efe6", pattern="stripes"), bottom=g("shorts"), shoes=g("sneaker", "#3a4a5e")), freckles=.4, brows=dict(density=.45), eyes=dict(dark="#222f3a", light="#6a7d88")),
    person(15, "m", "child", "sport", 2.7, dict(style="buzz", color="#0c0806"), dict(top=g("jersey"), bottom=g("shorts_sport"), shoes=g("runner", "#e9e7e1", tint3="#1f6b45")), brows=dict(density=.6), eyes=dict(dark="#0c0604", light="#2c1a10")),
]

def ground():
    """Where the soles of each of the sixteen are at rest, in metres over the ground: the skeletons differ in how low the ankle lies. Page and game lift each person by it."""
    import compose
    import pack
    low = []
    for i, p in enumerate(CAST):
        body = compose.Body(dict(body=i)); h, d = pack.read(os.path.join(paths.PEOPLE, "outfits", p["appearance"]["outfit"]["shoes"]["name"] + ".people")); low.append(round(float(compose.garment_points(d, h, compose.variety()["bodies"][i]["fit"], body)[:, 1].min()), 4))
    return low


if __name__ == "__main__":
    out = os.path.join(paths.PEOPLE, "library")
    json.dump(dict(cast=CAST), open(os.path.join(out, "cast.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(dict(skin=SKIN, cloth=CLOTH, dark=DARK, denim=DENIM, shoe=SHOE, leather=LEATHER, wear=WEAR, hair=HAIR, curly=CURLY, hair_colour=HAIR_COLOUR, eyes=EYES, dark_bottoms=["trousers", "trousers_wide", "skirt_pencil", "joggers", "leggings", "shorts_sport"], denims=["jeans", "jeans_slim", "denim_jacket"], leathers=["oxford", "loafer", "boot", "flats"], patterned=["tee", "shirt_short", "dress_summer", "skirt_flared", "tee_long"], children={"g": ["tee", "tee_long", "tee_wide", "jersey", "sweater", "hoodie", "track_jacket", "denim_jacket", "shirt_short", "polo", "coat", "jeans", "joggers", "trousers", "shorts", "shorts_sport", "dress_summer", "sneaker", "runner", "hightop", "loafer"], "b": ["tee", "tee_long", "tee_wide", "jersey", "sweater", "hoodie", "track_jacket", "denim_jacket", "shirt", "shirt_short", "polo", "coat", "jeans", "joggers", "trousers", "shorts", "shorts_sport", "sneaker", "runner", "hightop", "loafer"]},
                   shoes=["sneaker", "runner", "hightop"], traits=['nose_width', 'nose_length', 'nose_tip', 'mouth_width', 'upper_lip', 'lower_lip', 'face_width', 'jaw_width', 'chin_height', 'chin_forward', 'cheeks', 'eye_opening', 'eye_width', 'eye_distance', 'eye_tilt', 'brow_height', 'forehead', 'ear_size', 'face_length'],
                   crowd_bodies=[0, 0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 9, 10, 10, 11, 11, 12, 12, 13, 14, 15], keeps=["blazer", "blazer_fitted", "coat"],
                   bodies=[dict(body=i, sex=p["sex"], age=p["age"], wear=p["wear"], makeup=p["sex"] == "f" and p["age"] in ("adult", "elder"), fit={"f": "f", "m": "m"}[p["sex"]] if p["age"] != "child" else {"f": "g", "m": "b"}[p["sex"]]) for i, p in enumerate(CAST)]),
              open(os.path.join(out, "variety.json"), "w"), ensure_ascii=False, indent=1)
    book = json.load(open(os.path.join(out, "variety.json")))
    for b, low in zip(book["bodies"], ground()):
        b["ground"] = low
    json.dump(book, open(os.path.join(out, "variety.json"), "w"), ensure_ascii=False, indent=1)
