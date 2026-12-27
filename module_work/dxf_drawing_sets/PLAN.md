# Drawing sets as DXF, with planlens as the home: a plan (BACKLOG PL-53, GM-357)

Written 2026-12-24 at the owner's request ("Can my GSE harness draw like this?"). Rewritten 2026-12-26 on the owner's word: the drawing engine moves to planlens, so Document Review can draw too and the visual testing is done here. Phase 1 was built on the owner's "Start" the same day ("Phase 1 as built", below); phases 2 and 3 are not built.

## What prompted it

A post on X of 2026-12-23 (the owner has the link) reports that Claude Opus 5.6 produced a six-sheet architectural set for a two-storey house as one editable DXF: floor plans, a roof plan, four elevations, building sections, door and window schedules. The model wrote Python that drew all 13,747 objects with real layers, blocks and dimensions, never opening a CAD program, then scripted its own checks (1,479 of them, such as door swings and bathroom clearances). It took about 4 hours and about $25 of API tokens. The post names no library and shares no prompt or code. X refused our fetch (HTTP 402), so these facts come from the session that read the post.

## Where things stand

The GSE app has drawn DXF sheets since 5.36.0 (GM-313, `dxf_export/DESIGN.md`, "Drawing sheets"):
- Fixed code takes a typed description (`drawing_sheet/1`: outlines with hatch, lines, bars, dimensions, callouts, notes, one table, the title block, the sheet) and builds one ezdxf document.
- The document is saved as the DXF (named layers; real DIMENSION, HATCH and LEADER entities; a clean audit) and rendered by ezdxf's drawing add-on to a one-page vector PDF and a PNG.
- The code chooses the scale and refuses a sheet that does not fit. Text heights, layers and the stamp are fixed by the code.
- Tools: `draw_wall_section` and `draw_sheet`; a calc package can end with its sheets.

The engine is about 1,650 lines (`drawing.py`, `sheet.py`, `render.py`, `_fonts.py`) and imports nothing else of the app. The wall section's layout rules (`wall_section.py`, about 720 lines) are geotechnical and stay in the app. Both repositories are MIT and the owner's, so the code can move.

## The decision and why

The engine moves to planlens, as its own part, `planlens/draw/`:
- **A second user.** Document Review can draw as well as mark up.
- **Visual testing here.** Every sheet is rendered and looked at in the developer's sessions.
- **No new install.** It uses only libraries both apps already have on Foundry (ezdxf and PyMuPDF are planlens dependencies), plus free font files.
- **Reuse.** It draws on what planlens already has:
  - the DXF reader, for the read-back check;
  - the plan markups' symbols and legends;
  - the fit from survey coordinates (`plan_marks.fit_frame`);
  - units and scales;
  - draw-then-look;
  - the host layer both apps plug into.
- **Not a separate package.** A separate package would need another Foundry mirror and another pin in each app, plus a PyPI project, repository, test run and release process of its own. `planlens/draw/` is kept so that no reading code imports it. If drawing ever grows into a product of its own, splitting it out is a move, not a rewrite.

The cost: every drawing fix is a planlens release that both apps feel (0.19.0 showed how). The rules since then handle it: a new tool is shown only to a host that asks, and the apps' planlens-facing tests run before every tag.

## Security

The plotting-code problems came from running Python the model wrote. This engine runs none: the model sends a description as data, and fixed code draws it, as planlens' plan markups already do on Foundry.

What a description-taking tool must still do, as the app's version does and planlens will keep doing:
- **Limits.** At most 2,000 items, 20,000 points in all, 300 characters a note, and coordinates within 10 km. A request over them is refused, not drawn.
- **Strict input.** An unknown key is refused by name.
- **Files.** It writes only its own DXF, PDF and PNG, in the host's working folder, and never over a file already there: it takes the next free name, as email attachments do since 0.20.1. Today's app version overwrites, which GM-313 noted and did not fix.
- **Plain output.** Only lines, text, dimensions, hatches, leaders and blocks: no embedded objects. A DXF holds no macros.
- **Input files.** Base plans the user gives (DXF or PDF) are read by planlens' existing readers, which already take untrusted files.

The post's route, with the model writing ezdxf code, is dropped from this plan. Letting ezdxf into the plotting box would widen exactly the gap the owner's open question about the box's kernel layer is about (OWN-157): ezdxf reads and writes files, and one add-on starts an outside program. The owner may still ask for it as an experiment later.

The risk that is left is professional, not technical: a CAD sheet looks authoritative. The checks and each app's stamp are the guard.

## What planlens will offer

**The engine (`planlens/draw/`).**
Nothing in the engine is a fixed kind of drawing: plans, profiles and sections are general parts the model combines for what it is asked to draw. Which geotech drawing is built and tested first is only the order of work.

- `sheet/1`: the app's `drawing_sheet/1`, drawn identically (the same geometry, text and pictures; only the layer names change, to the standard's), so the app's wall sections come out unchanged.
- Layer names follow the US National CAD Standard (the owner's answer of 2026-12-26), the same in both apps: a discipline letter, a four-letter major group, optional minor groups and a status letter (existing or new, for example). The names come from a printed copy, never from memory: the owner's office standard if it follows the NCS and the owner sends it, otherwise the US Army Corps of Engineers' A/E/C CAD Standard (free, and written to follow the NCS). Read 2026-12-26: Release 6.0 (ERDC/ITL TR-12-6, 2015, from the WBDG site), Appendix A, each name with its page in `planlens/draw/layers.py`; the current Release 6.1 (TR-19-7, 2019) could not be fetched here. The app's own `GSE-` names go when it switches (phase 4).
- The host sets what is the app's, not planlens': the stamp text (the GSE app's "CALCULATION SKETCH - NOT FOR CONSTRUCTION", Document Review's "DRAFT - NOT FOR CONSTRUCTION"), the default sheet and the title block's fixed fields.
- The lettering: today's comes from the plotting library's font, which planlens does not require, so planlens ships the DejaVu Sans font files itself (their licence allows it).

**Plans.**
- Model space in the site's own coordinates, in metres, so the DXF lays over a survey base file in the same frame.
- Symbols as DXF blocks with attributes (ID, ground elevation, depth), drawn from the plan markups' glyphs, so a symbol looks the same on a marked-up PDF and on a sheet. Which glyph means a boring is the host's word, not planlens'.
- A north arrow, coordinate ticks or a grid, a legend built from the symbols used, and a scale bar.
- Metres with ratio scales only (1:100, 1:200, 1:500 and so on), as today.
- At first from coordinates only. The engine is kept open to a user's own DXF plan as the sheet's background later (brought in as an external reference or a copied block), without a rewrite: the owner wants it flexible.

**Profiles.**
- An elevation axis (elevation up), the horizontal station, and the vertical exaggeration stated when it is not 1.
- Vertical sticks at stations with values beside them (a boring's SPT N, for example), and boundaries between them, solid where given and dashed where inferred.

**Sets.** One DXF per sheet and one PDF of all sheets, with sheet numbers and an index in the title blocks. No paper-space layouts, so every CAD program opens a sheet the same way.

**The host tool.** `planlens.review` gets a drawing tool, shown only to a host that asks (`toolkit_options={"draw_sheets": True}`, or its settings; the tool is `draw_dxf_sheet`, named apart from the app's `draw_sheet`), so no app's tool specification moves until it opts in. It returns the DXF, the PDF, the PNG and the checks.

**The plan markups stay.** Marking up a PDF plan the user already has (since 0.19.0) is often the better tool, and stays as it is. The drawing tool's description says which to use: mark up a plan that exists, draw a sheet that does not.

## Phase 1 as built (planlens, 2026-12-26)

- `planlens/draw/`: the engine, its layers, its checks, `SheetStyle` (stamp, sheet size, title fields), DejaVu Sans; `planlens/draw/DESIGN.md` says how it works.
- **Same drawings as the app's.** `compare_port.py` here draws nine descriptions with both engines, four of them full wall sections: the same entities and the same picture, pixel for pixel. (ezdxf nudges each hatch's origin at random, so both are drawn from the same starting point; planlens now always does, so a sheet draws the same every time.)
- **Checks** (`checks.py`): audit, layers, lettering height, read-back part by part, scale bar and border refuse a sheet; label collisions (text on text, or a line through a label) and an empty title block are said. On the app's wall layouts the label check found two real faults, for the GSE maintainer (GM-357): the "75" cover dimension under the ground line in front of the tall, long-heel wall, and the "400" key width cut by the base's extension line on the front-batter wall with a key.
- **Limits.** A sheet that takes longer than 60 s to draw is refused; a wall section takes about 1 s.
- **Pillow** is needed for the PDF and the PNG (ezdxf's drawing add-on imports it). The apps have it; planlens has a new optional extra, `planlens[draw]`, and says so plainly where it is missing.

## The checks, before anything is handed over

Each drawing runs its checks and returns them by name in `checks`, each passed or failed with its numbers. A failed check refuses the sheet, or warns by name where the drawing is still usable. Nothing fails silently.

- **Any sheet:**
  - a clean ezdxf audit;
  - every entity on a named layer;
  - every text at least 2.5 mm high on the printed sheet;
  - no two labels overlapping;
  - everything inside the drawing area;
  - the scale bar the length the scale says;
  - the legend listing every symbol used and nothing else;
  - the title block's fields filled.
- **A plan:**
  - every symbol in the description drawn once, at its coordinates (to 0.1 % of the sheet's width), labelled with its own ID;
  - existing and new on the standard's status layers, when the description marks them.
- **A profile:**
  - each stick at its station, its top at its stated elevation;
  - each boundary at the elevation given at each stick;
  - inferred boundaries dashed, and the joining rule stated in the sheet's notes. How layers join between borings is a judgement, and the owner's rules want it stated.
- **Read-back:** planlens' own DXF reader reopens the file and its layers, texts and blocks are compared with the description: the file a CAD user will open, read by other code.
- **The look:** where the host has a look, the PNG is looked at last (draw, then look, as plan markups are since 0.19.0). It is the last step, not the check.

## Who does what

| Phase | Who | What | Release |
|---|---|---|---|
| 0 | GSE maintainer | One `draw_wall_section` run on Foundry, the three files opened: confirms ezdxf, the fonts and the rendering on the host before the port (no model cost) | none |
| 1 | Developer (planlens) | Port the engine, drawing `drawing_sheet/1`'s sheets identically: GM-313's own tests ported, plus a picture-by-picture comparison with the app's output on its fixtures. The standard's layer names; the host-set stamp; the font files; the next free file name; the checks and the read-back; the host tool behind its opt-in | planlens 0.22.0, on the owner's word; no specification moves |
| 2 | Developer | Plans: site coordinates, symbol blocks, north arrow, grid, legend, status layers, the plan checks | planlens 0.22.x or 0.23.0 |
| 3 | Developer | Profiles and sets of sheets, with their checks | the next planlens |
| 4 | GSE maintainer | Move the app's planlens pin (from 0.16.0, skipping 0.19.0); point `draw_sheet` and `draw_wall_section` at planlens; keep `wall_section.py`; its own tests pass, then delete its copy of the engine. Then the geotech drawings on top: a boring location plan from report ingest's DIGGS borings, a profile from the logs (agreeing with the `subsurface_profile` figure), a pile or footing layout from the modules' results | its own build |
| 5 | DR Maintainer | Document Review opts in (`toolkit_options`), its core binding passes the tool on, and its suite gets a drawing task | its own build |

The developer's visual testing covers every phase in planlens: each new kind of sheet is rendered and looked at, tests use made-up values only, and the owner's real drawings are used only for checks on this laptop, never committed.

The GSE maintainer's phase 4 changes what its model is shown only if it takes planlens' host tool instead of keeping its own `draw_sheet` wrapper. Keeping the wrapper is the smaller step.

## The owner's answers (2026-12-26, on the Backlog Desk)

1. **Stamps.** The GSE app keeps "CALCULATION SKETCH - NOT FOR CONSTRUCTION"; Document Review's sheets carry "DRAFT - NOT FOR CONSTRUCTION".
2. **Units.** Metres with ratio scales only.
3. **Layers.** The US National CAD Standard's layer names, from a printed copy (above).
4. **The first geotech drawing.** The boring location plan. The owner asked why this needed deciding at all: it does not limit the engine, which stays general; it only orders the work.
5. **Base plans.** Coordinates only at first, with the engine kept open to a user's DXF later; the PDF plan markups stay, often the better tool.

Still to come: the release word for planlens 0.22.0 when phase 1 is ready, as for every release.
