# Continue here

State of 31 December 2026. Read this whole file, then `docs/HOW_TO_ADD.md` (how every piece is made). The order itself is `kit-pessoas/PROMPT.md`, which the owner attaches; it still holds. Talk to the owner in Brazilian Portuguese, in short sentences. Code, file names, documents and commit messages in English.

## What this is

Sixteen realistic people for a city-building game (Godot 4.7.2, Forward+, D3D12): bodies, faces, hair, beards, 32 garments, 7 shoes, 61 movements, facial acting. Two versions that must be the same: the studio, a web page (`studio/`, WebGL2), and the game add-on (`people/addons/people`, demo in `people/demo`). Scripts in `studio/generator` make all data.

The game that will take this in is `urbs-001`; look, but change nothing there. What it needs from here is told in `docs/HOW_TO_ADD.md`, "The game that takes this in".

## What the owner has ordered, and still wants

1. Commit and push after every step, without being asked.
2. Look at every person alone, in one big picture (`studio/tools/one.py`, 1400 x 1700). Never judge on a sheet of many small pictures. Say what is not good. Never call something ready that was not looked at.
3. No apologies, no agreeing phrases. Do the work and report it.
4. Show pictures as steps get done.
5. Real physics for hair and clothes. Pulled hair stays pulled; combing does not make hair longer; turning the view does not move the hair; hair does not swing wildly. Eyes alive, never crossed.
6. Real measurements with their source. Nothing by trial and error: find the cause, mend it at its origin. After three failures change the method.
7. Any free material may be used; its licence is written down (`studio/generator/build_book.py`). No Unreal, no MetaHuman, nothing paid. No face of a real known person.
8. No control without effect. No invented performance numbers: without a graphics card only counts.
9. Page, game and generator change together.

Fixed limits: every body keeps the 53 joints of its reference body (2 mm) and the 61 clip names. Children always wear ordinary children's clothes, no makeup, no beard, and their bodies stay plain. Person 4 is young: plain body, no makeup. The bare trunk and upper legs never leave the generator (`core.always_clothed`).

## Set up

```
git clone --depth 1 https://github.com/designathan1988/people.git citizens
```

- Use `--depth 1`: the history is over 9 GB. Best place: `/home/user/citizens`; some paths are written that way.
- The owner's kit goes to `/home/user/kit/kit-pessoas` (`PEOPLE_KIT`), or `check_delivery.py` and the reference bodies are missing.
- The generator's cache (`PEOPLE_CACHE`, the owner's zips `4_cache_do_gerador_a/b`) and MPFB (`PEOPLE_SOURCES`) are only needed to make bodies, faces, movements, garments or haircuts anew. Page, game, levels, crowd and ready people build without them.
- Python 3.11+: `numpy scipy opencv-python-headless numba meshoptimizer pillow scikit-image`. Node with Playwright. Godot 4.7.2 (`GODOT`), `xvfb`.
- First check: `python3 <kit>/check_delivery.py people` ends with `16 bodies, no fault`.
- Four cores: one Godot at a time, at most four generator processes. In Godot turn drawing off while hair settles (`RenderingServer.render_loop_enabled = false`).

## Commands

```
python3 studio/serve.py                                          # the studio
python3 studio/tools/one.py 8 body 25 .55 0 .2 idle 1 day man8   # one person, one big picture
cd studio && doit -n 4                                          # everything the game reads; only what changed, 5 seconds when nothing did
python3 studio/tools/check.py [clean] [names]                    # all checks; only those whose files changed
python3 studio/tools/build_web.py <out>                          # the page for the web (limit 268,435,456 bytes)
```

## Done on 26 December (looked at one by one, do not redo)

- Bodies: women from anatomical shapes (`women.py`), men and children with their own builds (`builds.py`), fingers, calves. Faces of all 16, skins, brows, lashes, blink that closes, beards.
- Hair: hairlines, 27 cuts groomed (`groom.py`), wind of walking and running (`pace` in `person.js`, `AIR` in `hair.js` and `people_hair_sim.gd`).
- Clothes: tops tied to the body as cloth feels it (`fitted.py`), straight trousers, suit with tie and cuffs, pointed collars, buttons (`trims.py`), shoes with socks, weaves, prints. Sitting: hem on the lap, hands on the cloth.
- Movements: arms by build, stoop of the old, hands on the thighs (`ways.py`), feet that hardly slide, children's own files. Soles on the ground (`ground` in `variety.json`).
- Game: everybody is composed live, so nobody shows an old body from afar; hair from afar out of the real strands; faces nobody sees are left out of the lighter clothes (`within.py`).
- Passed: delivery, import into an empty project with 0 errors and 0 warnings (137 s), demo, `measure.tscn` (16 people 373 MB, limit 400), 67 movements on the page with 0 faults, 219 controls none without effect, 0 page errors, live hair 0 faults. Demo, import and measure ran before the last changes to jackets and sitting: run them again.

## Still to do

1. State of 31 December: the 160 pictures of the sixteen are looked at and approved (`pictures/people/looked_at.json`); of `check.py`, delivery, shaders, numbers, as in game, fits game, feet, strands, levels, import into an empty project, parity, demo, movements, page and live hair passed on the final state. `street`, `measure` and `clothes` were still running when the delivery was closed: run them with `python3 studio/tools/check.py street measure clothes`.
2. The live page of the owner holds the final state of 31 December (173 files, 264,293,764 bytes of 268,435,456).
3. Seen in the demo only through a long lens: a thin dark line at the placket of the blue shirt, and a point of skin through the shorts of somebody far off in the street.
4. Speed on a real graphics card was never measured: open `res://people/demo/measure.tscn`, F6, or press M in the demo.
5. Known flaws: `dress_long`, which none of the sixteen wears, shows flat faces at the bust and small dark points at its left armhole (work on it, with all long faces of ten garments halved, waits unfinished on the branch `wip/finer-garments`: `finer.py`); garments none of the sixteen wears were looked at front and back only in part; the lining of the hood of `hoodie` runs a little unevenly where it was laid anew (`mended.py`); (persons 03 and 11; on 31 December every piece was painted in a colour of its own: the dark there is the jacket's own inner side in the shade, not a hole; what was a fault was skin beside it, where the shirt's front ended on top of the shoulder, and `yoke.py` now carries that front on beneath the jacket) some light points show under the right lapel of 03 and a chip of the jacket inside the shirt's collar of 11, both only from close; between the shirt's collar and the jacket's collar a gap of 5 to 10 mm stays dark (three ways were tried on 31 December and were worse: raising the shirt's edge, letting it step back in the drawing order, painting what is hidden like the jacket); a skirt shows in small spots through the blouse at the hip of who sits; pocket flaps are only drawn; the tie of 11 is ragged at medium when seen closer than it ever is; ears lack fine relief; women 0 to 4 are more alike than real people; boys' shoulders are 4 to 5 cm wide of the mean, because the joints are fixed; index finger tips of men have one corner.

## The cloth of 31 December

The cloth physics was written anew on the page and in Godot: cloth over a solid body, no rule for any one pose (see "How hair and clothes move" in HOW_TO_ADD.md). `drape.js`, `people_drape.gd` and `people_drape.glsl` with their nine special rules are gone. Measured on poses drawn by lot, which nobody had tuned: points of cloth inside of the body 3.4 % before, 0.2 to 0.3 % now; page and Godot agree (folds, stretched threads, inside) within a few per cent. `python3 studio/tools/cloth_proof.py` proves it again for both; it is the check `clothes`.
What was learnt on the way, so that nobody tries it again: stiffness between opposite points of two faces makes star-shaped dents (even out the deviation instead); a skirt carried by the hips alone is pierced by the knee of who sits, however slowly (thighs have to carry it too); a contact plane beyond the edge of its part of the body pushes cloth that lies over another part; the sign of the nearest face is wrong between thighs and under arms (use the winding number); a point pushed again and again piles up (look for the smallest even displacement).

Added on the last day, each in page and Godot alike: a shoe is part of the solid (`stands`, veil.py), or a hem lies in the leather; a finger is 7 mm thicker for cloth than it is, and a hand is drawn before what it lies on (`FORE`); cloth stays between the body it is worn on and the hand that presses it (it goes down to the body, not over the hand); a long thread is a chord, so a point of a large face keeps further off (`span` in cloth.js); trousers and shorts are put under a top only as far as they have room of their own, never into the leg. How far skin steps back in the drawing order goes by garment: 60 mm beneath trousers and shorts, 35 mm beneath tops, for a shoulder is thin and the cloth of the back would come before it.
Tried and given up: letting whatever looks away from the eye step back by itself. It opens cords and thin things at their tips.

## How cloth faults are found

Not by looking. `studio/tools/cloth_frames.cjs` writes down what the page works out, `studio/tools/cloth_faults.py` measures it with libigl, and prints who, when and where. When a fault has a number, find the step it is born in: take out one step of `cloth.js` at a time, measure again (seconds), and correct that step in `cloth.js` and in `people_cloth.glsl` alike. On 30 December this found in an afternoon what pictures had not in days: cloth tied to far skin, threads that would not give way at the belly, a shirt front 15 mm inside the chest. On 31 December: shorts 46 mm inside a sitting thigh, because a point looked for skin only 36 mm away; it now goes on from the place it knew (`SUNK` in `solid.js` and `people_cloth.glsl`). And teeth in necklines, because neighbours kept different bones (`shares.py`). And the lining of a shoe through its leather: first suspected in the mesh, found by painting each zone in its own colour and casting rays at the posed shoe, it was the order of drawing, which stepped from sector to sector round the leg (`layers` in `outfit.js`, `_shoes_under` in `people_composer.gd`). Buttons were small cloths of their own and stayed in the air over a lap: they now go with the face they are sewn to (`fastened.py`, `ride` in `cloth.js`, `seat` in `people_cloth.glsl`). Shoes below the ankle no longer go with the shin (`cuffs`), so laces stay whole; only the coarse levels are still drawn in under the hem (`far`).

## Do not do again

- Running `comb.py`, `sleek.py`, `pony.py` over groomed cuts (they skip them now). `women.py again` without `builds.py 0 1 2 3 4 5` and `ways.py` after it.
- Tying cloth to skin triangles: it tears under the bust. Smoothing clothes to hide a fault. Expressions as sums of muscles. Measuring gaze by the rim of the iris.
- Judging a hairstyle from one side only. Grids of small pictures.

## Before the game is sold

Replace what `people/people.json` marks NOT FOR SALE (faces, acting, most haircuts, pores and iris). USC-HairSalon hair may not be passed on: the repository should be private.
