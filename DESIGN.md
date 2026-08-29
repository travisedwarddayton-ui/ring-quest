# ring-quest — DESIGN / STATE ledger

**Goal:** all 131 photos in `~/Photos/spatial` → one integrated animated fantasy film
("based on a Lord of the Rings story"), data-rich: real GPS route map interludes +
real EXIF cartouche (date · lat/lon · altitude · compass heading) burned into every frame.

## Decisions
- **Story:** original LOTR-*structured* quest ("The Wanderer's Ring"), archetypal names only
  (no trademarked proper nouns) — safer for client-facing YouTube. 9 acts, 49 scenes,
  every scene 1–4 photos, every photo used exactly once (validated: 131/131, no dupes).
- **Casting from real clusters:** Sitges = the Shire (ring sculpture = the Ring found) ·
  Zaanse Schans gears = the Iron Mill · Strasbourg = the Hidden Valley ·
  Rust/Krønasår/Rulantica = mountain pass, drowned deep, sea-kings' halls ·
  balloons = the lanterns rise · hotel library = prologue/epilogue Red-Book frame.
- **Stylize:** FLUX.1-dev nf4 img2img (broll-poc recipe), strength 0.55 default.
  **Privacy:** IMG_4306/4307 (family member visible) strength 0.82 + "face turned away";
  identity must not survive — check before publishing.
- **Animate:** CogVideoX-5b-I2V, 12 hero scenes, 49f@8fps → minterpolate 24fps.
- **Maps:** real GPS centroids, 4 legs, OSM landmass (carto light_nolabels) → FLUX
  parchment restyle → PIL dashed crimson route animation; cartouche shows real km.
- **Data honesty:** every on-screen number from metadata_catalog.csv. Act cards show real
  date ranges + altitude range (Act III card: −0.9 m "beneath the sea").

## Files
- `scenes.json` — the whole story: acts, scenes, files, style/motion prompts, hero flags.
- `pipeline.py` — LangGraph: swap_to_render → start_server → ingest → maps_base →
  stylize → maps_anim → animate → assemble → restore_vllm. **Idempotent:** every artifact
  skip-if-exists; re-run resumes. Gallery: http://100.96.65.107:8012/
- `out/` — frames/ stylized/ annotated/ maps/ clips/ scenes/ final/ring_quest.mp4

## HARD RULE — spatial data drives complexity & physics (user, 2026-07-04)
Every camera move is derived from the capture's own measurements, never arbitrary:
- **Real sensor depth** (embedded iPhone disparity, 131/131 photos) → 2.5D parallax.
- **Physical depth range** (d_min/d_max in 1/meters from HEIF metadata, `out/depth_range.json`)
  → parallax amplitude scaling + thin-lens focus rack swept in true diopter space;
  measured meters shown in the cartouche.
- **Compass heading delta** to the next photo → arc direction; **altitude delta** → vertical
  drift; **GPS walking speed** → motion amplitude (computed in build_scene → _still_clip).
- **GPS route** → parchment map interludes (exact staticmap tile projection, real km).

## Memory reels (trip videos, 2026-07-04)
13 real .MOVs from ~/Downloads (copied to out/vids/, telemetry via exiftool -n →
out/videos_meta.json, UTC+2 for display). Two reels: V01 Strasbourg after S21,
V02 Rust after S47 — middle 3.5s per video, warm grade + vignette, per-clip GPS/alt/date
cartouche + "a true record". Animation backend since v3: **Wan2.2-TI2V-5B** native
1280x704@24fps (Cog fallback). Segments publish to the gallery the moment each is cut.

## State (2026-07-04)
- Scene plan validated. Deps ok (staticmap added to broll-poc venv). Launching full run:
  est. ~70 min stylize (135 frames) + ~75 min animate (12 clips) + ~25 min assemble.
- vLLM is stopped during render, restored by the pipeline at the end.

## Resume
`/mnt/projects/dev/broll-poc/.venv/bin/python /mnt/projects/dev/ring-quest/pipeline.py`
(safe to re-run any time; finished artifacts are skipped)
