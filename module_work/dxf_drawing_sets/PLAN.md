# Drawing sets as DXF: a plan (BACKLOG GM-357)

Written 2026-12-24 at the owner's request ("Can my GSE harness draw like this?"). A plan only: nothing is built. The work is the GSE maintainer's (the app's `dxf_export` and its tools), with one part for the DR Maintainer (the plotting box, in the core) and none for planlens.

## What prompted it

A post on X of 2026-12-23 (the owner has the link) reports that Claude Opus 5.6 produced a six-sheet architectural set for a two-storey house as one editable DXF: floor plans, a roof plan, four elevations, building sections, door and window schedules. The model wrote Python that drew all 13,747 objects with real layers, blocks and dimensions, never opening a CAD program, then scripted its own checks (1,479 of them, such as door swings and bathroom clearances). It took about 4 hours and about $25 of API tokens. The post names no library (ezdxf is a guess) and shares no prompt or code. X refused our fetch (HTTP 402), so these facts come from the session that read the post, not from the post itself.

## The short answer: partly, already

The app has drawn DXF sheets since 5.36.0 (GM-313, `dxf_export/DESIGN.md`, "Drawing sheets"):

- Fixed code takes a typed description (`drawing_sheet/1`: outlines with hatch, lines, bars, dimensions, callouts, notes, one table, the title block, the sheet) and builds one ezdxf document.
- That document is saved as the DXF (named `GSE-...` layers, real DIMENSION, HATCH and LEADER entities, a clean audit) and rendered by ezdxf's own drawing add-on to a one-page vector PDF and a PNG. The lettering needs no system font, which was tested with a read-only home folder.
- The code chooses the scale (1:1 to 1:1000) and refuses a sheet that does not fit. Text heights, layers and the stamp "CALCULATION SKETCH - NOT FOR CONSTRUCTION" are fixed by the code.
- Tools: `draw_wall_section` (the reinforced wall from GM-312) and `draw_sheet` (any typed description). A calc package can end with its sheets (`sheets=`).
- Matplotlib figures exist for the subsurface: `subsurface_profile`, `plot_plan_view` and `plot_cross_section` (PNG for reports).

What the post did that the app does not:
1. The model wrote the drawing code itself, so it could draw anything.
2. It made a set of many sheets.
3. It checked its own drawing with a script of rules before handing it over.

The app draws one sheet of one kind (a wall section) from data. The model gives data, not code, and the checks are in the code's tests, not in a report returned with each drawing.

## Two routes

**A. Typed descriptions, drawn by fixed code (what GM-313 does).** The model gives the geometry and labels; the code draws to the firm's rules.
- For: works with plotting code off (the default everywhere); every sheet meets the same standard; the checks are code, so they run every time.
- Against: each new kind of drawing needs a description type and layout rules.

**B. The model writes ezdxf code (the post's route), in the plotting box.**
- For: anything can be drawn, with no new code per drawing type.
- Against: the plotting box is off by default, and its trial is the owner's decision (OWN-133, OWN-157). The box would also need `ezdxf` added to its allowed libraries and `.dxf` to its writable files (`plot_box/child.py`: `ALLOWED_IMPORTS`, `WRITE_EXTENSIONS`; the core, so the DR Maintainer's). Standards and checks then depend on what the model writes.

**Recommendation.** Build the first geotechnical deliverables by route A, because they come from data the app already holds (borings from report ingest's DIGGS files, layers from the logs, foundation designs from the modules). Run route B as a measured comparison once the box trial is allowed: the same drawings, scored by the same checks. That follows the owner's rule to measure the plain model first and keep code only where it beats it. Route B is the plain model here, and it may win on drawings route A has no description for.

## Is ezdxf on Foundry?

Almost certainly already: planlens lists `ezdxf>=1.4` among its core dependencies (not an extra), and planlens runs on Foundry in both apps. ezdxf is on conda-forge (1.4.2, MIT), for a library list that takes no PyPI packages. The drawing add-on's PDF output uses PyMuPDF, which planlens also requires.

To confirm, with no model cost (the GSE maintainer, in its Foundry copy):
1. `import ezdxf; ezdxf.__version__` in the app's environment.
2. Call `draw_wall_section` once on the example description from GM-313's tests, then open the DXF, the PDF and the PNG. The notes here record no run of the drawing layer on Foundry, and its fonts and rendering are the part most likely to differ on a host.

## The drawing tool (route A, extended)

Extend `draw_sheet`'s description (`drawing_sheet/2`; `/1` keeps drawing as it does) with what plans and profiles need:

- **Site coordinates.** Model space in the site's own coordinates and units (what a surveyor's CAD file uses), so the DXF lays over the survey base file in CAD. Today's layer draws in millimetres at true size, which suits a wall section; a plan in feet or metres of site coordinates needs that choice made once.
- **Symbols as blocks:** boring, CPT, test pit, monitoring well, each existing or proposed, as DXF blocks with attributes (ID, ground elevation, depth). Inserted blocks are what CAD users expect and what the post's "blocks" means.
- **Plan furniture:** a north arrow, coordinate ticks or a grid, a legend built from the symbols used, and a scale bar.
- **Profile furniture:** an elevation axis (elevation up, per the owner's figure rule), the horizontal station, a stated vertical exaggeration when it is not 1, and boring sticks with SPT N or other test values.
- **Scales:** the US engineering scales (1" = 20', 40', 50', 100') beside the metric ratios.
- **Sets:** one DXF per sheet plus one PDF of all sheets, with sheet numbers and an index in the title blocks. This is simpler than paper-space layouts, which the layer avoids on purpose, so every CAD program opens the file the same way.

It returns the DXF, the PDF and the PNG (as today), plus a `checks` list (below).

## The self-check, before anything is handed over

Every drawing tool runs its checks after drawing and returns them by name, each passed or failed with the numbers. A failed check refuses the sheet, or warns by name where the drawing is still usable. Nothing fails silently.

Checks for any sheet:
- a clean ezdxf audit;
- every entity on a named layer;
- every text at least 2.5 mm high on the printed sheet;
- no two labels overlapping (their boxes);
- everything inside the drawing area;
- the scale bar the length the scale says;
- the legend listing every symbol used and nothing else;
- the title block's fields filled.

Checks for a boring location plan:
- every boring in the data drawn once, at its coordinates (to 0.1 % of the sheet's width), labelled with its own ID;
- existing and proposed borings drawn differently.

Checks for a profile:
- each boring's stick at its station, its top at its ground elevation;
- each layer boundary at the elevation its log gives, at each boring;
- groundwater at the logged level;
- boundaries between borings marked as inferred (dashed), and the interpolation rule stated in the notes. How layers are joined between borings is a judgement, and the owner's rules want it stated, not hidden.

Two more looks after the checks:
- **Read back by planlens.** planlens reads the DXF the tool wrote (its own `dxf` reader) and its layers, texts and inserted blocks are compared with the description. This is other code reading the file a CAD user will open.
- **The model looks at the PNG** (draw, then look, as planlens' plan markups do). This is the last step, not the check.

## First deliverables, in order

1. **Boring location plan.** Inputs: the borings and their coordinates from report ingest's DIGGS file, or a table; optionally the site outline and features from a DXF or PDF the user gives (planlens reads both). This complements planlens' plan markups (PL-50), which mark borings onto an existing PDF plan: the DXF plan is for when there is no base plan, or the user wants it in CAD.
2. **Subsurface profile along a line through borings.** It draws from the same data the `subsurface_profile` and `plot_cross_section` tools take, so the report's figure and the CAD sheet show the same layers. A check compares the two.
3. **Pile or footing layout plan.** Inputs: the foundation modules' results (pile coordinates, footing sizes), with dimensions, grid lines and a schedule table.

Later: slope sections from `slope_stability` geometry (the purpose `dxf_export` was first written for), and support-of-excavation plans.

## Phases

| Phase | Who | What | Model cost |
|---|---|---|---|
| 0 | GSE maintainer | Confirm ezdxf and one `draw_wall_section` run on Foundry; open the three files | none |
| 1 | GSE maintainer | Boring location plan: the description, block symbols, site coordinates, its checks, the planlens read-back; tests with made-up borings | none in tests |
| 2 | GSE maintainer | Profile sheet, and the check that it agrees with the PNG figure | none in tests |
| 3 | GSE maintainer | Sets of sheets (numbering, index, one PDF) and the pile or footing layout | none in tests |
| 4 | DR Maintainer, then GSE maintainer | Only on the owner's word for the plotting box trial: ezdxf and `.dxf` allowed in the box, then the plain model writing ezdxf code against route A on about five drawings, scored by the same checks | paid, on Foundry |

## Open questions for the owner

1. **Who is the drawing for?** A calculation sketch (the stamp "NOT FOR CONSTRUCTION" stays on every sheet, as now) or a drawing for a report's figures? The stamp cannot be removed by design.
2. **Units and scales:** US feet with engineering scales, metres with ratios, or both?
3. **A firm CAD standard to follow** (layer names, title block, text styles), or the app's own `GSE-` layers?
4. **First deliverable:** the boring location plan (recommended) or the profile?
5. **Base plans:** will users bring a site plan (DXF or PDF) to draw on, or only coordinates?
6. **Route B:** run the measured comparison once the plotting box trial is allowed (OWN-133)?
