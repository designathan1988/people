# How to add a person, a garment, a haircut

## What is where

| Folder | What it is |
| --- | --- |
| `people/` | Everything the game needs. Copy its contents to the root of a Godot 4.7.2 project (`res://addons/people`, `res://people.json`, ...), or the whole folder as `res://people`. |
| `people/addons/people/` | The addon: GDScript and shaders, nothing to compile. |
| `people/licences/` | Licence texts that must travel with the game. |
| `people/demo/` | `demo.tscn` (sixteen people and a street) and `measure.tscn` (what they cost on your machine). |
| `studio/` | The browser page. Open it with `python studio/serve.py`. |
| `studio/generator/` | The Python scripts that made the files in `people/`. The game and the page never need them. |

## Use people in the game

```gdscript
var library: PeopleLibrary = PeopleLibrary.new()
add_child(library)

var view: PersonView = PersonView.new()
add_child(view)
view.setup(library, library.cast()[0])      # one of the sixteen
view.setup(library, library.person(1234))   # or the person of a number: always the same one

# every frame
view.set_level(library.level_for(distance_to_camera, view.level))   # the level now shown gives the change some margin
view.pose(root_transform, &"walkN1", seconds, &"idle", other_seconds, blend)
view.face(weights)                          # 13 values, in the order of PeopleComposer.FACE

view.release()
```

- Give `pose()` the ground: each person is lifted by its own soles (`ground` in `library/variety.json`, measured by `build_variety.py`), because the skeletons differ in how low the ankle lies.
- `PeopleLibrary.clip_speed(appearance, clip)` says how fast to move a person so the feet do not slide.
- `PeopleLibrary.wind` moves the hair. `PersonView.set_hair_share()` draws fewer strands on slow machines.
- People are composed on worker threads: one light model for levels 2 and 3, one full model for levels 0 and 1, each only when it is asked for. Until the full one is finished, who was already seen from afar stays at level 2. All people are composed, the sixteen too, so nobody is ever shown from an old file. A change between levels 1 and 2 takes a quarter of a second, point by point (`PeopleLibrary.blend_seconds`, 0 = at once). `PersonView.is_composed()` and the signal `shown` tell when it is done. Ask for level 1 a little before the person comes near.
- Lights that reach people from behind should cast shadows. A light without shadows passes through the head and draws a bright line on the lower lip.
- A `DirectionalLight3D` with a wide `light_angular_distance` (above about 1 degree) draws dotted, grainy shadows on arms and sleeves: that is how Godot samples such lights. Keep the sun near 0.5, or use 0.
- `shadow_blur` also widens the gap that Godot leaves round whatever casts a shadow. Above about 0.6 the hair loses its shade on the forehead. The demo uses blur 0.5, `shadow_bias` 0.02 and `shadow_normal_bias` 1; that looks like the page.
- Close meshes leave the graphics card when nobody shows them. The last eight people let go of are kept in memory for who comes back.
- Levels 2 and 3 are drawn by `PeopleCrowd`: people with the same look share one draw. Reuse looks in a big crowd.
- `close.glb` and `near.glb` hold the same people for other tools and for checking. The addon does not read them, because it dresses and shapes people while the game runs; nor does it read `medium.glb`, `far.glb` and `crowd_1024.png`: they are for use on their own.
- To export the game, turn on the plugin *People* in Project Settings. It adds the `.people` and `.json` files. Or write `*.people, *.json` in the export preset's filter for non-resource files.

## Add a person

No script is needed.

1. Open the studio, make the person, press **Copiar texto** (or **Salvar texto**).
2. In the game: `PersonAppearance.from_text(text)`, then `view.setup(library, appearance)`.

The text is plain JSON. What it does not mention keeps its default. `null` comes back from `from_text` when the text is not a person.

To make it one of the ready bodies, with its four `.glb` and its `crowd_1024.png`:

1. Add or change a line in `CAST` in `studio/generator/build_variety.py`. The position in the list is the body of `skeleton.json` it stands on.
2. Run `python build_variety.py`, `python build_people.py <number>`, `python build_book.py`, `python build_imports.py`.
3. Run `python check_delivery.py people`.

`build_variety.py` also holds the lists a random person is drawn from: skin tones, colours, which clothes go with which style, and what children may wear. Children only ever get children's clothes from those lists, in the studio too.

## Add a garment

A garment is cut from flat patterns, sewn, and hung on a standing body by a simulation. The code reads like a sewing room:

- `specs.py`: the finished measures, in centimetres, taken from makers' specification sheets of real garments. **Start here: nothing is cut without real measures.**
- `patterns.py`: the flat pieces (front, back, sleeve with its cap, collar, waistband, trouser legs, skirts).
- `drape.py`, `sewn.py`: the pieces are joined and fall on the body with the arms down; the folds go into the picture.
- `wardrobe.py`: one small function a garment. `shoes.py`: the shoes. `tidy.py`: the last check of the cloth.

```python
# specs.py: men M (chest 97-102), women S (bust 86-90)
tee=dict(chest=106, shoulder=46, length=69, armhole=23, bicep=38, opening=36, sleeve=22, bottom=104, neck=18.5),

# wardrobe.py
@garment("top")
def tee(name):
    return knit_top(name, "m", dict(name="Camiseta", colour="#d9d5cc", tint2="#d9d5cc", weave=KNIT, rough=.82, fuzz=.35))
```

1. Find the specification sheet of a real one (chest, shoulder from seam to seam, length from the high point of the shoulder, armhole, bicep, openings) and add a line to `REAL` in `specs.py`.
2. Copy the closest function in `wardrobe.py` and change its name and `look`. `look["name"]` is what the studio shows; `weave` is one of `people/outfits/weaves/`; `pattern` is one of `none`, `stripes`, `pinstripe`, `plaid`, `dots`, `flowers`, `leaves`.
3. Run `python wardrobe.py <name>` (about a minute). It hangs the garment on a woman, a man, a girl and a boy and writes `people/outfits/<name>.people`, `_fold.png` (folds and seams) and `_info.png` (shade, seams, colour zones, metal).
4. Run `python build_levels.py <name>` for the lighter versions, `python build_crowd.py` for the small pictures, `python build_book.py` and `python build_imports.py`.
5. Add the name to `WEAR` in `build_variety.py` if random people may wear it, and run that script.

Colours are never painted in the pictures: every garment takes `colour`, `tint2` and `tint3` from the person. Names that begin with `skirt` or `dress` hang from the waist.

6. Run `python studio/tools/check_through.py`: for every person and level it prints the square centimetres of skin that lie outside cloth they should lie under. Values up to about 10 come from open shoes and necklines; more means that skin comes through.

`tidy.py` closes every garment of one layer: where a crease runs through itself the cloth is drawn smooth, just there. `python tidy.py` does it for garments that are written already.

Legs that are too long for the person pile up on the shoe, and the cloth breaks in a sharp pleat beside the knee. Shorten the leg (`long=` in `wardrobe.py`) rather than smoothing the pleat.

After the pattern room, once for each new garment and in this order (`python3 hems.py <name>`, `waist.py`, `clear.py`; not for jackets with a lining of their own):

- `hems.py`: takes the turned-in strip from under every hem, cuff and neckline (it bent the light and showed as a row of teeth), turns faces as thin as needles (they showed as scratches), and lets every edge run without kinks. It prints `NOTCH` where faces are missing.
- `waist.py`: evens out creases the points are too coarse for, and which bones carry the cloth round the waist.
- `clear.py`: measures every top against the real skin of each person who wears that cut and moves it outwards where it is too close. `clear.py look` only counts: it has to say 0.
- `hems.py neck`: what is left of a turned-in band round a neckline goes, but only where other cloth lies over it.
- `collar.py` also for shirts, polos and the denim jacket: the fall of the collar in one line, on the cloth.
- `clipped.py`: where hair is clipped short, no hair is much longer than those round it.
- `unkinked.py`: no loose hair of a measured cut turns a sharp corner. Not for coils and buns.
- `bare_brow.py`: the brow of a person's photograph stays painted on the skin only where hairs of the brow grow. `photo_skin.py` calls it.
- `margins.py`: in a jacket's picture the zones of colour end at the pieces they belong to.
- `veil.py` also writes, for shoes, the order leather, lining, sock (`layer`) and how far the shoe stands off the foot (`stands`): with it the foot is as thick for the trousers as it is in its shoe.
- `closed.py` also takes out scraps (pieces of fewer than ten faces that hang on nothing), ears (faces that hang by one side and end in a sharp point) and faces folded back over an edge. Run it twice, then `pressed.py` once more.
- `mended.py`: lays cloth anew where a garment was crumpled into itself when it was sewn (`PLACES`), and parts the two layers of a hood.
- `margins.py` also carries a band of another colour (round a neck, a cuff) all along its edge; `covers.py` also shows the skin a few centimetres up inside the legs of shorts and trousers.
- `closed.py`: closes small holes where faces are missing in the cloth.
- `pressed.py`: irons garments of one layer, by the pattern they were cut from (cotangent weights), so threads, seams and prints stay straight; hems and necklines run evenly. Where one is folded sharper than 60 degrees on somebody who stands, it was crumpled when it was sewn: there the cloth, and the folds drawn in its pictures, are made even.
- `pressed.py` on a jacket or the coat irons only the front of the shirt within it (`front`, once a file: `ironed`): it was crumpled between neck and jacket when it was sewn. No point goes further than 10 mm, or a slit opens under the shirt's collar.
- `yoke.py` (jackets and coats with a shirt inside): carries the shirt's front on over the shoulder beneath the jacket, 4.5 cm to the back and 4 mm off the skin, so no skin shows beside its collar. Points are tied to the skin beneath them and fit every body. Then `outside.py`, `veil.py` and `doit`.
- `fastened.py` (called by `build_levels.py`): buttons, zip pulls and narrow strips are pieces of their own; each is told which face of the garment it is sewn to (`sewn`), and goes with it when the cloth moves. A piece smaller than 2.6 cm is stiff. Nothing to do by hand for a new garment.
- `shares.py`: which bones carry each point, without a step from thread to thread. A point keeps four bones; where a fifth was as strong as the fourth, neighbours kept different ones and a pose drew them apart by up to a centimetre (teeth in necklines). Not for jackets with a shirt inside. Measure it with `cloth_frames.cjs ... aim`: how much edges stretch where the body alone carries the cloth.
- `covers.py` hides no face of the skin whose corner comes nearer than 14 mm to an edge of the garment: else a hole looks out beside a strap.
- `plate.py`, then `collar.py` (jackets, in place of the three above): the back of stiff cloth without crumples, and the collar in one line, its foot at the neck and its edge on the cloth.
- `zones.py` (jackets): the edges of a jacket have the jacket's colour, not the shirt's.

Look at a new garment in the studio in `walkN1`, `run`, `sitIdle`, `crouchIdle`, `phone`, `bikePedal`, `carDrive` and `dance` before keeping it.

## Check a body against real people

`python studio/tools/measure_people.py` measures the sixteen bodies as a tape would and says where each stands among real people of that height and weight. A line that begins with `!` lies outside the 2nd to 98th percentile. It needs `ansur_m.csv` and `ansur_f.csv` (ANSUR II, Penn State Open Design Lab) in the folder named by `REAL`. The corrections it led to are in `studio/generator/real.py`: change a factor there and run `python build_core.py bodies`, then the garments and the movements. Joints never move: the game owns them.

## Add a face

Faces are people who do not exist. `studio/generator/people.json` lists them: `photo` is the number of a drawn person, `sculpt` and `rest` are small corrections. `apart` moves groups of faces away from their mean, `traits` has the names of the studio's sliders and is baked into the face (the sliders begin at 0 again), `brow` takes parts of the brow off (`lower`, `upper`, `tail`) and says its least thickness (`fill`).

1. `python synthetic.py <codes_folder> <weights.pt> <out_folder> <numbers>` draws a person from the front, the left and the right (needs the free sources below and PyTorch on the processor).
2. `python fit_people.py <folder> <numbers>` measures the head from the three pictures. `python real_faces.py` carries it to the points of the game's faces.
3. Add the number to `people.json`, then run `build_core.py`, `paint_skin.py face`, `scan_skin.py`, `photo_skin.py`, `build_faces.py`, `build_variety.py`.

## Add a haircut

Most haircuts are strands drawn after real haircuts, laid on these heads. They are listed in `SOURCES` in `studio/generator/build_scan_hair.py`:

```python
"bob": dict(name="Chanel", src="usc/340", kind="fall", m=20, firm=.10),
"bob_side": dict(of="bob", src="usc/183", kind="fall", m=20, firm=.10),
"bob_fringe": dict(of="bob", src="usc/392", trim=5.7, slope=.35, kind="fall", m=20, firm=.10),
```

- A cut may have two sisters: `_side`, the same cut parted at the side, and `_fringe`, the same cut with a fringe. `of` names the cut they belong to. The right parting is the left one seen in a mirror. `front` takes only the fringe from another cut.
- `src` is a file of strands: `<PEOPLE_CACHE>/free/np/<src>.npz` with `p` (points) and `s` (where each strand starts). `read_strands.py` makes them from the downloads.
- `kind` is `fall`, `round`, `short`, `tie` or `bun`. `short` also gets the short hair below the locks.
- `clip=(edge, by centimetre)` shaves nape and sides; `top` says from which height the hair stays long and `cap` how long at most.
- `trim` cuts what hangs over the eyes; `burn` keeps the hair before the ear short on cuts drawn back; `m` is the count of points a strand; `firm` says how much the cut resists its own weight.

`ponytail`, `bun` and `buzz` are combed by rule, in `CUTS` in `build_hair.py`. Beards are in `build_beard.py`.

The hairline is one curve for everybody: `line_height()` in `build_hair.py`, and the same in `hairline()` in `studio/src/skin_paint.glsl.js`. It was measured on pictures of eight of the faces. How thick hair stands behind it is `growth()`.

Run `python build_hair.py ponytail bun buzz` (combed cuts only), `python build_scan_hair.py <name>`, then `python build_crowd.py`, `python build_people.py` and `python build_book.py`, and add the name to `HAIR` in `build_variety.py`.

**Check it with `python studio/tools/check_hairline.py <name>`**: it dyes the hair green, takes four pictures and says where the hair begins and how much scalp is seen. Write `<name>:side` and `<name>:fringe` for the sisters.

Seen from beyond nine metres, hair is one skin (`hair_hull.py`). `python hair_hull.py` goes over all cuts that are written: it closes small holes and keeps wide faces clear of the head.

## The levels

`build_levels.py` makes them: index lists over the very same points. Limits: `near` 25 000 faces, `medium` 6 000, `far` 1 500.

- `near`: collars, lapels, cuffs and hems, where cloth lies on cloth, keep all their faces.
- Faces nobody can see (a shirt's front beneath a jacket) are left out from `near` on (`within.py`), or they would come through the few faces that are left. `tie.py` runs after the levels of the garments and gives the suit its tie back.
- `medium`: points of mouth, eyes and brows stay, or the painted face would look sad. Cloth goes on three faces deep under a collar.
- From `near` on, skin under cloth is drawn in (`UNDER` and `EDGE` in `compose.py`, the same in `people_composer.gd`), so that coarse cloth never shows it.
- Fewer hairs are wider ones (`COVER` in `people_hair.gd`).

After any change of a body, a garment, a haircut or a movement run, in this order: `build_variety.py`, `build_levels.py`, `build_crowd.py`, `build_people.py`, `build_book.py`, `build_imports.py`. After a haircut or a beard run `build_hair_far.py` before `build_people.py`: it lays the real strands round the head and writes light, cover and direction for the hair seen from afar. `python studio/tools/check_levels.py` says whether anything seen from afar is older than what it was made from. The ready `medium.glb` and `far.glb` are imported files: open the project once in the editor, or run Godot with `--headless --import`, before you look.

## Add or change a movement

`build_motion.py` holds a list: for every clip the recording it comes from, its first and last frame and what is done to it. `python build_motion.py [man|woman|boy|girl] [clip ...]`, then `python build_crowd.py motion`. After a change of the bodies 0, 6, 8 or 14 it has to run too, and `build_acting.py bodies` before it: hands on the thighs and arms along the trunk are worked out on them. It writes `library/motion_man.people`, `motion_woman.people`, `motion_girl.people` and `motion_boy.people`: the same clips, frames and times, worked out on their own bodies. The 61 names, the skeleton and the length of the walks are the game's: do not change them.

- `rocket.py` reads the full recordings of Microsoft Rocketbox (`read_fbx.py` turns the FBX files into arrays once), `retarget.py` lays any BVH file on the skeleton, `posture.py` takes the lasting stoop out.
- `touch.py` measures how deep hands, forearms and elbows go into the body, the clothes and each other on dressed people of four sizes, and moves them out. `python touch.py <clip>` prints what is left.

## Add or change acting

A face never acts apart from its body. `build_acting.py` lists two kinds of cuts from the BEAT recordings:

- `WHOLE`: movements taken whole, body, fingers, head, gaze, blinks and face of one actor at the same frames. They go to `<cache>/acted/`, from where `build_motion.py` takes them untouched.
- `FACES`: faces alone, for the other movements. `WARM`, `JOY` and `TENSE` say which movement gets which; all others are calm.

The face numbers are Apple's blend shape coefficients, 0 to 1, and are laid on as recorded; only what the actor's resting face reads is taken off (`performance.py`). Do not limit, smooth or add to them: that is what made faces look like masks. The one exception is `meant()`: anger, argument, disgust, tension and grief are turned a little, because on these heads they read as smiles. After a new `acting.people` run `python build_levels.py body`. `library/acting.people` keeps them as a few modes, and how deep the skin folds at each moment.

In the game `PersonView.pose()` plays the acting of the clip by itself. `PersonView.face()` adds the thirteen shapes on top and lets the acting fade while a feeling is asked for.

## Put the studio on a web page

`python studio/tools/build_web.py <folder>` writes a copy that runs from any place that serves files. It holds fewer hairs, so that it stays under 256 MB.

## How hair and clothes move

The page and the game work the same numbers; change both together.

| What | Page | Game |
| --- | --- | --- |
| Clothes | `studio/src/cloth.js` | `people_cloth.gd`, `shaders/people_cloth.glsl` |
| The person as clothes feel them, floor, seat | `studio/src/solid.js`, the end of `outfit.js` | `people_solid.gd`, `shaders/people_cloth.glsl` |
| What hair falls on | `studio/src/worn.js` | `people_worn.gd`, `shaders/people_field.glsl` (skin and cloth), `shaders/people_solid.glsl` (head) |
| Hair | `studio/src/rods.js` | `people_hair_sim.gd`, `shaders/people_hair_sim.glsl` |
| Tied hair | `studio/src/tie.js` | `people_tie.gd` |
| Shorter, wider, other sleeves | `studio/src/tailor.js` | `people_tailor.gd` |

- Clothes are cloth over a solid body: one method, **no rule for any one pose or garment**. A new movement needs nothing done for it. If cloth fails somewhere, mend the method and measure again on poses drawn by lot (`random1`, `random2`, ... in `cloth_frames.cjs` and `shots.cjs`); do not add a case.
  1. A garment is made outside of everybody who may wear it (`outside.py`). It is put on the standing person, and both walk from there into the pose, so it never starts on the wrong side of a limb.
  2. Threads do not stretch. That they are pushed together they do not resist, cloth folds; how far it is from where the body carries it changes evenly from thread to thread (extended position based dynamics in small steps: Macklin, Müller and others, 2019).
  3. What is worn close goes with the body, what hangs is free, by how far it is made to stand off the skin; and no point goes further from where the body carries it than that lets it.
  4. The body is solid as it stands now: each point of cloth asks which place on the skin is nearest, for every part of the body within 36 mm, and stays outside of all of them. So are the floor, the seat, and trousers or a skirt for the shirt over them.
  5. What cloth covers is drawn as if it lay a little further from the eye (`veil.py`: skin, trousers, shirt, jacket), so that nothing shows between two points of the cloth.
- `PersonView.seat` takes the seat the game has put under somebody (a box about the person's feet); without one, movements that sit bring a plain one.
- Clothes move first. Then skin and cloth are drawn into a field of distances round the chest, anew in every frame. Then 640 threads fall on that field and on the head. At last every drawn hair is kept outside of it by itself.
- Hair is worked out in the head's own space, so what stands still is still. A thread is a chain of twenty rods that keep their length, bend and twist (Jolt Physics' method, MIT). It bends as a hair of 0.08 mm does, a lock three times and a braid forty times as stiff, and rubs with 0.30. Twenty centimetres held level sag 18.2 cm; the beam's equation says 18.4.
- The haircut as it is combed is where weight and stiffness balance. The skin holds the first 2.5 cm, what lies on the head keeps to it, all the rest hangs. Hair shorter than 9 cm and firm cuts (`firm` above 0.4) stand by themselves.
- `PeopleLibrary.simulate_hair` and `simulate_cloth` turn it off for slow machines.
- An appearance takes `hair.tie` (`{"high": 0..1, "side": -1..1}`), `hair.cuts` and `hair.grow` (how much of each thread is left, or how much longer it is), `hair.combed` (where each thread that was combed or pulled lies, seen from its root, in millimetres of the neutral head), `hair.fix` (0 to 1: how much combed hair holds against its weight), and for each garment `long`, `sleeve`, `wide`, `print_colour` and `print_size`.

### The hands of the page

Pull, comb, cut and grow work with a round brush; its size is the slider beside them, and the right button turns the person. Pulled or combed hair falls until it rests and is written into the person then. No hand but the scissors and `grow` changes how long hair is.

### Eyes

`eyes.py` runs once after `build_core.py`. It gives the balls their turn for the eight looks and writes down which points tell where an eye looks (`eye_pole`: the line from the back of the ball through the pupil) and where the lids end. `Person.straighten` and `openEyes` (`person.js`), `straighten` and `open_eyes` (`compose.py`) and `_straighten` and `_open_eyes` (`people_composer.gd`) then set both eyes straight ahead and open them 8 to 10 mm. Do not judge a look by the rim of the iris: its points lie at two depths and mislead by eight degrees.

### To check it

- `node studio/tools/try_hands.cjs 0 "tool=pull;drag=.62,.55>.85,.35:50;shot=a;up;wait=120;shot=b"` works the page's own loop with a mouse and takes pictures.
- `node studio/tools/try_live.cjs` goes through 38 situations of use. `node studio/tools/measure_calm.cjs 0 4` tells what moves by itself. `node studio/tools/measure_eyes.cjs all` tells how far eyes are open.
- `node studio/tools/cloth_frames.cjs FOLDER who[:slot=garment+slot=garment],... clip@second+second,...` then `python3 studio/tools/cloth_faults.py FOLDER [show]` measures garments in motion with libigl instead of by eye: cm2 of skin that comes in front of its cloth, cm2 of a garment that comes through the one over it, cm of sharp folds that are not there at rest, faces that cross. Each with the person, the movement and the place on the body. A frame takes about 0.06 s to judge. Do this before taking any picture. `studio/tools/godot/cloth_frames.gd` writes the same files out of Godot, from the graphics card: one judge for both.
- `python3 studio/generator/front.py [garment]`: the shirt front, collar and tie of a jacket, set between skin and jacket for everyone who wears it (OSQP). Needed again when bodies or a jacket change; then doit.
- `node studio/tools/measure_physics.cjs 0,6 walkN1,run 1.5` counts the points of hair and cloth that are inside of skin or cloth, against the real surfaces and not against the simulation's own field. Keep hair under 0.5 % and cloth under 1.5 %.

## Build everything again

Needs Python 3.11 or newer with `numpy scipy opencv-python numba meshoptimizer pillow scikit-image` (and `torch` for the first two steps), and these free sources:

- MPFB (MakeHuman data, CC0): <https://github.com/makehumancommunity/mpfb2>
- ICT-FaceKit (MIT): <https://github.com/ICT-VGL/ICT-FaceKit>
- FFHQ-UV (research, non-commercial), with its topology and the networks it names: <https://github.com/csbhr/FFHQ-UV>, into `free/ffhquv`
- USC-HairSalon (research, non-commercial, not to be passed on), into `free/usc`
- CT2Hair strands (CC BY-NC 4.0): <https://github.com/facebookresearch/CT2Hair>, into `free/ct2hair/x`
- Blender hair styles demo (CC BY-SA): <https://download.blender.org/demo/geometry-nodes/hair_nodes-female_hair_styles.blend>, as `free/blendhair/f.blend`
- Microsoft Rocketbox (MIT), its folder `Assets/Animations`, read into `free/rocket/npz`: <https://github.com/microsoft/Microsoft-Rocketbox>
- BEAT (research, non-commercial), the takes named in `build_acting.py`, into `free/moves/beat`: <https://huggingface.co/datasets/haiyangliu0/BEAT>
- Skins of the MakeHuman community (CC0), pack skins02: <https://static.makehumancommunity.org/assets/assetpacks/skins02.html>
- Scanned cloth (CC0) from <https://polyhaven.com> and Fabric070 from <https://ambientcg.com>, into one folder that `SCANNED_CLOTH` names
- Free head of 3D Scan Store (personal use only): <https://www.3dscanstore.com/blog/Free-3D-Head-Model>, into `free/scanstore/x`

`studio/generator/paths.py` says where it looks for them; set `PEOPLE_SOURCES`, `PEOPLE_KIT` (the folder with `reference/`) and `PEOPLE_CACHE` for other places.

Order: `synthetic.py`, `fit_people.py`, `real_faces.py`, `build_core.py`, `eyes.py`, `women.py`, `builds.py`, `ways.py`, `paint_skin.py`, `scan_skin.py`, `photo_skin.py`, `photo_body.py`, `build_faces.py`, `eye_map.py`, `weaves.py`, `wardrobe.py`, `shoes.py`, `build_hair.py ponytail bun buzz`, `read_strands.py`, `build_scan_hair.py`, `comb.py`, `sleek.py`, `pony.py` (it ties the ponytail: hair on the head as far as a small knot, then the tail), `groom.py` (hairlines, sideburns, lengths, waves and curls of 27 cuts, one recipe a cut), `build_beard.py`, `build_variety.py`, `read_fbx.py`, `build_acting.py`, `build_motion.py`, `calm.py`, `fitted.py`, `vee.py`, `trims.py`, `closed.py`, `pressed.py`, `solid.py`, `outside.py`, `covers.py`, `veil.py`, `build_levels.py`, `build_hair_far.py`, `build_crowd.py`, `build_people.py`, `build_book.py`, `build_imports.py`.

- `women.py` gives the women their builds from the anatomical shapes of the body model (chest, waist, hips, arms, hands), `builds.py` gives men and children theirs and everybody the hands and calves. The joints stay where the reference has them. After `women.py again` run `builds.py 0 1 2 3 4 5`. Person 4 and the children keep their plain bodies.
- `ways.py` comes after `builds.py`: how far stout people hold their arms off, how old people stoop, how high hands lie on the thighs (`arms`, `stoop`, `lap` in the heads of the shape files). A shape made anew loses them. A new loose pair of trousers needs a line in `LOFT` (ways.py, person.js, people_motion.gd).
- `fitted.py` ties tops and dresses to the body as cloth feels it: one smooth form that spans from breast to breast and over the hollow of the back (`compose.worn`, the same in `outfit.js` and `people_composer.gd`). Such a garment has `hang` in its head. `covers.py` says what each garment hides; run it after every change of a body or a top. It looks at who stands. `outside.py` comes before it: every point of a garment outside of the closed body of everyone who may wear that cut, by 2.2 mm (libigl). `veil.py` after it: how far the skin steps back behind the garment when it is drawn. `solid.py` once for the core: the body as clothes feel it. doit runs all of them.
- `trims.py` comes after everything that draws the garments' pictures: buttons with rim, holes and thread, buttonholes, where jeans are washed out. It also packs the pictures tighter without changing a point.
- `shoes.py` makes shoes with their socks; socks take the shoe's second colour (`tint2`). Run `build_levels.py` for the shoes afterwards.
- `weaves.py`: the fourth channel of a weave says how much its threads shine. `tricot` is the weave of leggings and track jackets.

`comb.py`, `sleek.py`, `calm.py` and `eyes.py` work on each file once and mark it; they leave marked files alone. So do `unlined.py`, which takes the turned-in strip out of every hem (its long stiff faces came through the cloth as tears), `tie.py`, which gives the suit its tie back from afar, `leaves.py`, which turns the bands of collars the right way out, lays jacket collars on the shoulders and puts single points of a jacket's hem in line and takes the crumpled tongue out of high shoes, and `vee.py`, which clears stains of old creases from the blouse's neck and the jackets' hems. Run them in that order. After `comb.py` or `sleek.py` always run `build_crowd.py`: it brings the game's copy of every strand up to date (`python3 studio/tools/check_strands.py` tells whether it is). The faces' `_skin.jpg` were touched up after `photo_skin.py`: running it again undoes that.

## Rules to keep

- **Before the game is sold**, replace or license what `people.json` marks NOT FOR SALE: the sixteen faces, the acted faces and the six performances, most haircuts and the face skin's pores. For the experiment the owner allowed anything free for personal use.
- Every source needs its line in `LICENCES` in `build_book.py`; it ends up in `people.json`.
- No face of a real, known person.
- A body is never exported or shown without clothes; `core.always_clothed` keeps those triangles out.

## The game that takes this in

It is `urbs-001` (private, by the same owner). It is only ever read from here; nothing is changed there. Its copy of this project stands in its `references/people`, and its plan in its `_refactor/notes/references/people.md` and `_refactor/notes/design/port-people-vehicles.md`. What that means for this side:

- Its core, in C++, reads the `.people` files as they are, and draws people by piece: one mesh for all who wear a garment. So the data are the contract, not the scripts. **Do not rename, drop or reorder** files, arrays, bones, movements, garments, haircuts, bodies or faces; new arrays and new files may come. One list of 40,165 points for every body; one topology for all cuts of a garment and all its levels.
- `python3 studio/tools/fits_game.py <clone>` holds all of that against the copy the game has, and the movements its `people_draw.json` plays. It is one of the checks (`GAME` names the clone).
- Its plan takes over the compute shaders whole. Since 31 December `people_drape.glsl` is `people_cloth.glsl`: one shader for body and clothes, two sets of buffers (0: a garment, 1: the person), 26 passes a garment and step, the order of passes in `people_solid.gd` (`SMALL`, `AFTER`, `run`). A person who appears walks from the standing pose into theirs, up to 96 steps once. What it reads besides: `solid*` and `groove*` in `core.people`, `veil` and `layer` in the garments (how far skin, shirt and trousers step back in depth; `layered` in `people_common.gdshaderinc`). All are new arrays; the old ones stand as they were.
- Beards have a shader of their own, `people_beard.gdshader` (blended: a hair covers just the part of a point it fills); the hair and it share `people_hair_strands.gdshaderinc`.
- Its project stops a script at any warning. `python3 studio/tools/as_in_game.py` compiles the add-on under those very settings.
- It dresses children by their own closed list. Here too: `PeopleLibrary.dressed` is the one door every look goes through; the lists are `children` in `variety.json`.
- `crowd_motion.people` tells how fast the ground goes by in each movement, for each of the four fits: `clips` men, `clips_f` women, `clips_g` girls, `clips_b` boys. Multiply by the hip of the body over `height`. Until 30 December 2026 the first two held the children's. The speeds are measured at the soles since that day (`footing.pace`); by the ankles they had been 5 to 19 per cent too slow, and feet slid 3 to 4 cm. Now none slides more than 18 mm in any walk or run (`check_feet.py`), the five movements told as sliding before (`walkN2`, `walkShuffle`, `walkDrunk`, `runInjured`, `standUp`) no more than 16.
- It draws with a lens of 35 to 55 degrees and changes levels by height on the screen, with MSAA, SMAA and FSR 1, never TAA.

## Working fast

Making the models is quick; what takes long is looking and checking on a machine without a graphics card. So:

1. `cd studio && doit -n 4` makes again only what a change touches, by the content of the files (`pip install doit libigl osqp`). Nothing changed: 5 seconds, against 6 to 7 minutes for everything. `doit list` names the steps, `doit info people:8` says why one would run.
2. `python3 studio/tools/check.py` after a change. Every check remembers the files it depends on and is left out when they are the same. `check.py clean` once, before a delivery: an empty project, no caches.
3. `studio/tools/parity.py` compares page, game and generator in numbers: bodies, clothes and all 53 bones of the 16 people in the 61 movements, in half a minute. What agrees there needs no second look in Godot; `same_numbers.py` does the same for the constants of hair and cloth. A change of a shader is compiled in a second by `check.py shaders` (`apt install glslang-tools`).
4. Correct on the page (some seconds a picture), Godot once at the end of a stage.
5. `studio/tools/album.py` takes the ten pictures of a person, keeps those that came out the same, and remembers which were looked at (`album.py ok 0:01,02`, `album.py left`): only what changed is looked at again. Look at each picture alone, in full size, never as a sheet.
6. What was found by eye once becomes a number: `stray.cjs` (locks left in the air), `clear.py look` (skin through cloth), `hems.py look` (notches in edges).
7. Prove a change on one woman and one man (0 and 8), then on everybody.
8. Pictures out of Godot (`studio/tools/godot`): while hair comes to rest nothing is drawn (`RenderingServer.render_loop_enabled = false`), only the last three frames are. Put many people in one run: starting costs more than a picture.
9. With a real graphics card set `GODOT` and `PEOPLE_WORK` and run the same commands there.
