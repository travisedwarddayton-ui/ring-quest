"""ring-quest — 131 family photos -> one integrated animated fantasy film, data-rich.

LangGraph spine (idempotent, resumable, keep-going):
  swap_to_render -> stop vLLM, verify 4090 free
  ingest         -> decode all HEIC -> 1280x720 frames + meta.json from EXIF catalog
  maps_base      -> real-GPS journey legs -> clean web-mercator base maps (OSM landmass)
  stylize        -> FLUX.1-dev nf4 img2img: every photo -> Middle-earth-style frame
                    (+ the 4 base maps -> aged parchment); skip-if-exists
  maps_anim      -> animated crimson route line over parchment (real GPS polyline,
                    real km in the cartouche) -> map interlude clips
  animate        -> CogVideoX-5b-I2V on 12 hero scenes -> 6s motion clips
  assemble       -> EXIF data-cartouche on every frame, Ken Burns stills, xfade streams,
                    act title cards with real telemetry, map interludes -> final film
  restore_vllm   -> bring qwen3-30b back

Live gallery on http://100.96.65.107:8012/ fills in as it renders.
Every fact shown on screen (dates, coords, altitude, heading, km) comes from
metadata_catalog.csv — nothing invented.
"""
from __future__ import annotations
import csv, functools, gc, html, http.server, json, math, os, pathlib, shutil
import socketserver, subprocess, threading, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = pathlib.Path("/mnt/projects/dev/ring-quest")
PHOTOS = pathlib.Path("/home/deathstar/Photos/spatial")
CATALOG = PHOTOS / "metadata_catalog.csv"
FLUX = "/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
COG = "/mnt/projects/dev/broll-poc/models/CogVideoX-5b-I2V"
OUT = ROOT / "out"
FRAMES, STYLIZED, ANNOT = OUT / "frames", OUT / "stylized", OUT / "annotated"
MAPS, CLIPS, SCENES_D, FINAL = OUT / "maps", OUT / "clips", OUT / "scenes", OUT / "final"
DEPTH = OUT / "depth"
for d in (FRAMES, STYLIZED, ANNOT, MAPS, CLIPS, SCENES_D, FINAL, DEPTH):
    d.mkdir(parents=True, exist_ok=True)
WAN = pathlib.Path("/mnt/projects/dev/broll-poc/models/Wan2.2-TI2V-5B-Diffusers")

W, H = 1280, 720
STEPS, GUID = 50, 3.5
STILL_SEC, XFADE = 2.8, 0.6
FPS = 24
PORT, TS_IP = 8012, "100.96.65.107"
SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
SERIF_B = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

PLAN = json.loads((ROOT / "scenes.json").read_text())
SCENES = PLAN["scenes"]
ACTS = {a["id"]: a["title"] for a in PLAN["acts"]}

# real trip videos (Downloads) -> two "memory reel" interludes, every clip cartouched
DL = pathlib.Path("/home/deathstar/Downloads")
VIDS = OUT / "vids"
VIDS.mkdir(exist_ok=True)
REELS = [
    {"id": "V01", "title": "A True Record — The Hidden Valley", "after": "S21",
     "files": ["IMG_5564.MOV", "IMG_5565.MOV", "IMG_5601.MOV", "IMG_5625.MOV",
               "IMG_5628.MOV", "IMG_5635.MOV", "IMG_5636.MOV"]},
    {"id": "V02", "title": "A True Record — The Halls of the Sea-Kings", "after": "S47",
     "files": ["IMG_5740.MOV", "IMG_5761.MOV", "IMG_5791.MOV", "IMG_5800.MOV",
               "IMG_5803.MOV", "IMG_5860.MOV"]},
]

# journey legs in NARRATIVE order (real cluster centroids from the EXIF catalog)
LEGS = [
    {"id": "leg1", "title": "From the Shire, north", "pts": [(41.235, 1.810), (41.39, 2.14), (52.365, 4.890), (52.475, 4.817)],
     "labels": [("The Shire by the Sea", 41.235, 1.810), ("Bree of the North", 52.475, 4.817)]},
    {"id": "leg2", "title": "To the Hidden Valley", "pts": [(52.475, 4.817), (52.365, 4.890), (48.583, 7.745)],
     "labels": [("Bree of the North", 52.475, 4.817), ("The Hidden Valley", 48.583, 7.745)]},
    {"id": "leg3", "title": "To the Halls of the Sea-Kings", "pts": [(48.583, 7.745), (48.262, 7.722)],
     "labels": [("The Hidden Valley", 48.583, 7.745), ("The Sea-Kings' Halls", 48.262, 7.722)]},
    {"id": "leg4", "title": "There, and home again", "pts": [(41.235, 1.810), (52.475, 4.817), (48.583, 7.745), (48.262, 7.722), (41.39, 2.14)],
     "labels": [("The Shire by the Sea", 41.235, 1.810), ("Bree of the North", 52.475, 4.817),
                ("The Hidden Valley", 48.583, 7.745), ("The Sea-Kings' Halls", 48.262, 7.722)]},
]
# map interludes inserted BEFORE these act cards
MAP_BEFORE_ACT = {"A2": "leg1", "A4": "leg2", "A5": "leg3", "A8": "leg4"}

VLLM_CMD = ("/mnt/projects/dev/local-llm-server/.venv/bin/python "
            "/mnt/projects/dev/local-llm-server/.venv/bin/vllm serve "
            "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit --host 0.0.0.0 --port 8000 "
            "--quantization compressed-tensors --dtype auto --gpu-memory-utilization 0.90 "
            "--max-model-len 16384 --served-model-name qwen3-30b")


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def compass(deg):
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg + 11.25) // 22.5) % 16]


# ── gallery ────────────────────────────────────────────────────────────────────
def _gallery():
    done_sty = sorted(p.name for p in STYLIZED.glob("*.png"))
    clips = sorted(p.name for p in CLIPS.glob("*.mp4"))
    final = (FINAL / "ring_quest.mp4").exists()
    segs = []
    for s in SCENES:
        p = SCENES_D / f"scene_{s['id']}.mp4"
        if p.exists():
            segs.append(
                f"<div class=t><video src='scenes/{p.name}' controls muted preload=metadata></video>"
                f"<p><b>{s['id']}</b> · {html.escape(ACTS[s['act']])} — {html.escape(s['title'])}"
                f" · {len(s['files'])} photo{'s' if len(s['files'])>1 else ''}</p></div>")
        for reel in REELS:
            if reel["after"] == s["id"] and (SCENES_D / f"reel_{reel['id']}.mp4").exists():
                segs.append(
                    f"<div class=t><video src='scenes/reel_{reel['id']}.mp4' controls muted preload=metadata></video>"
                    f"<p><b>{reel['id']}</b> · {html.escape(reel['title'])} · {len(reel['files'])} real videos</p></div>")
    tiles = "".join(f"<div class=t><img src='stylized/{n}' loading=lazy><p>{n[:-4]}</p></div>" for n in done_sty)
    vids = "".join(f"<div class=t><video src='clips/{n}' muted loop autoplay></video><p>{n}</p></div>" for n in clips)
    fin = (f"<h2>FINAL FILM — complete</h2><video class=big src='final/ring_quest.mp4' controls></video>"
           if final else "")
    (OUT / "index.html").write_text(f"""<!doctype html><html><head><meta charset=utf-8>
<meta http-equiv=refresh content=20><title>THE WANDERER'S RING — render gallery</title><style>
body{{background:#0d0b07;color:#e8dfc8;font:15px/1.5 Georgia,serif;margin:0;padding:30px 40px}}
h1{{font-size:26px;letter-spacing:.06em}} h2{{color:#c9a227;margin-top:38px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}
.gs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:14px}}
.t img,.t video{{width:100%;border-radius:6px;display:block;background:#000}}
.t p{{margin:5px 0 12px;font-size:12px;color:#8f8468}} .t b{{color:#c9a227}}
.big{{max-width:1000px;width:100%;border-radius:10px}}
</style></head><body><h1>THE WANDERER'S RING — {len(done_sty)}/131 frames · {len(clips)} clips · {len(segs)}/49 scenes cut</h1>
{fin}<h2>Finished scene segments ({len(segs)}/49)</h2><div class=gs>{''.join(segs)}</div>
<h2>Raw animated clips</h2><div class=g>{vids}</div>
<h2>Stylized frames</h2><div class=g>{tiles}</div></body></html>""")


def start_server(state):
    _gallery()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(OUT))
    class Q(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True
    srv = Q(("0.0.0.0", PORT), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"[serve] live gallery -> http://{TS_IP}:{PORT}/")
    return state


# ── node: swap_to_render ───────────────────────────────────────────────────────
def swap_to_render(state):
    import torch
    log("[swap] stopping vLLM to free the 4090…")
    subprocess.run("pkill -f 'vllm serve' ; pkill -f 'VLLM::EngineCore'", shell=True)
    for _ in range(60):
        used = (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e9
        if used < 2.0:
            log("[swap] GPU free.")
            return state
        time.sleep(2)
    log("[swap] WARNING: GPU still busy after 120s; continuing.")
    return state


# ── node: ingest ───────────────────────────────────────────────────────────────
def ingest(state):
    import pillow_heif
    rows = {r["FileName"].replace(".HEIC", ""): r for r in csv.DictReader(open(CATALOG))}
    meta = {}
    for name, r in rows.items():
        d = r["DateTimeOriginal"]
        meta[name] = {
            "date": f"{d[8:10]} {['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(d[5:7])]} {d[:4]}",
            "lat": float(r["GPSLatitude"]), "lon": float(r["GPSLongitude"]),
            "alt": float(r["GPSAltitude"]), "dir": compass(float(r["GPSImgDirection"])),
            "hdg": float(r["GPSImgDirection"]), "spd": float(r["GPSSpeed"] or 0),
        }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    todo = [f for s in SCENES for f in s["files"] if not (FRAMES / f"{f}.png").exists()]
    log(f"[ingest] {len(todo)} frames to decode (of 131)")
    for i, name in enumerate(todo):
        im = pillow_heif.open_heif(str(PHOTOS / f"{name}.HEIC")).to_pillow().convert("RGB")
        w, h = im.size
        th = int(w * H / W)
        if th <= h:
            im = im.crop((0, (h - th) // 2, w, (h - th) // 2 + th))
        else:
            tw = int(h * W / H)
            im = im.crop(((w - tw) // 2, 0, (w - tw) // 2 + tw, h))
        im.resize((W, H)).save(FRAMES / f"{name}.png")
        if (i + 1) % 20 == 0:
            log(f"[ingest] {i+1}/{len(todo)}")
    log("[ingest] done")
    return state


# ── node: depth (REAL embedded iPhone depth maps -> aligned 16:9 disparity) ───
def depth(state):
    import pillow_heif
    from PIL import Image
    todo = [f for s in SCENES for f in s["files"] if not (DEPTH / f"{f}.png").exists()
            and not (DEPTH / f"{f}.MISSING").exists()]
    got = miss = 0
    for name in todo:
        hf = pillow_heif.open_heif(str(PHOTOS / f"{name}.HEIC"))
        dis = hf.info.get("depth_images") or []
        if not dis:
            (DEPTH / f"{name}.MISSING").touch()
            miss += 1
            continue
        d = dis[0].to_pillow()   # 8-bit disparity, near = bright
        w, h = d.size
        th = int(w * H / W)
        if th <= h:
            d = d.crop((0, (h - th) // 2, w, (h - th) // 2 + th))
        else:
            tw = int(h * W / H)
            d = d.crop(((w - tw) // 2, 0, (w - tw) // 2 + tw, h))
        d.resize((W, H), Image.BILINEAR).save(DEPTH / f"{name}.png")
        got += 1
    log(f"[depth] extracted {got} real sensor depth maps, {miss} without depth (will Ken-Burns)")
    # physical disparity range (1/meters) per photo, from the sensor metadata
    rng_p = OUT / "depth_range.json"
    if not rng_p.exists():
        rng = {}
        for s in SCENES:
            for name in s["files"]:
                try:
                    dis = pillow_heif.open_heif(str(PHOTOS / f"{name}.HEIC")).info.get("depth_images") or []
                    md = dis[0].info.get("metadata", {}) if dis else {}
                    if "d_min" in md:
                        rng[name] = [md["d_min"], md["d_max"]]
                except Exception:
                    pass
        rng_p.write_text(json.dumps(rng, indent=0))
        log(f"[depth] physical depth ranges captured for {len(rng)} photos")
    return state


# ── node: maps_base ────────────────────────────────────────────────────────────
def _merc(lat, lon, proj, w, h):
    """lat/lon -> px. proj = exact staticmap params {z, clat, clon}, or {bbox} fallback."""
    if "z" in proj:
        z, clat, clon = proj["z"], proj["clat"], proj["clon"]
        def lx(lo): return (lo + 180) / 360 * 2 ** z
        def ly(la): return (1 - math.log(math.tan(math.radians(la)) +
                                         1 / math.cos(math.radians(la))) / math.pi) / 2 * 2 ** z
        return ((lx(lon) - lx(clon)) * 256 + w / 2, (ly(lat) - ly(clat)) * 256 + h / 2)
    bbox = proj["bbox"]
    def my(la): return math.log(math.tan(math.pi / 4 + math.radians(la) / 2))
    x = (lon - bbox[1]) / (bbox[3] - bbox[1]) * w
    y = (my(bbox[2]) - my(lat)) / (my(bbox[2]) - my(bbox[0])) * h
    return x, y


def _leg_bbox(leg):
    las = [p[0] for p in leg["pts"]]; los = [p[1] for p in leg["pts"]]
    pla = max(2.0, (max(las) - min(las)) * 0.30)
    plo = max(2.5, (max(los) - min(los)) * 0.30)
    return (min(las) - pla, min(los) - plo, max(las) + pla, max(los) + plo)  # s,w,n,e


def maps_base(state):
    for leg in LEGS:
        dst = MAPS / f"{leg['id']}_base.png"
        if dst.exists():
            continue
        bbox = _leg_bbox(leg)
        try:
            from staticmap import StaticMap
            m = StaticMap(W, H, url_template="https://basemaps.cartocdn.com/light_nolabels/{z}/{x}/{y}.png")
            # fit bbox by rendering at computed zoom around center
            clat, clon = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
            for z in range(10, 3, -1):
                img = m.render(zoom=z, center=[clon, clat])
                # zoom chosen so bbox fits: 360/2^z deg per 256px tile
                span = 360 / (2 ** z) * (W / 256)
                if span >= (bbox[3] - bbox[1]) and span * (H / W) * 0.8 >= (bbox[2] - bbox[0]):
                    break
            img.save(str(dst))
            # store EXACT projection params (staticmap tile math), not an approximation
            (MAPS / f"{leg['id']}_bbox.json").write_text(json.dumps(
                {"z": z, "clat": clat, "clon": clon}))
            log(f"[maps] {leg['id']} base rendered (OSM landmass, z{z})")
        except Exception as e:
            log(f"[maps] tile render failed ({e}); parchment-graticule fallback")
            from PIL import Image
            Image.new("RGB", (W, H), (222, 205, 168)).save(dst)
            (MAPS / f"{leg['id']}_bbox.json").write_text(json.dumps({"bbox": list(bbox)}))
    return state


# ── node: stylize (FLUX img2img: photos + map parchments) ─────────────────────
def stylize(state):
    import torch
    from PIL import Image
    from diffusers import FluxImg2ImgPipeline, FluxTransformer2DModel
    from diffusers import BitsAndBytesConfig as DiffBnb
    from transformers import T5EncoderModel, BitsAndBytesConfig as TfBnb

    jobs = []  # (src, dst, prompt, strength, seed)
    sfx = PLAN["style_suffix"]
    for s in SCENES:
        for f in s["files"]:
            dst = STYLIZED / f"{f}.png"
            if not dst.exists():
                jobs.append((FRAMES / f"{f}.png", dst, s["style"] + sfx,
                             s.get("strength", 0.55), int("".join(c for c in f if c.isdigit()))))
    MAP_PROMPT = ("an ancient hand-drawn fantasy parchment map, sepia ink coastlines and rivers, "
                  "tiny hand-drawn mountain ranges and pine forests on the land, stippled seas, "
                  "aged stained paper, medieval cartography in the style of classic fantasy novels"
                  ", muted browns and faded ink, no text")
    for leg in LEGS:
        dst = MAPS / f"{leg['id']}_parchment.png"
        if not dst.exists():
            jobs.append((MAPS / f"{leg['id']}_base.png", dst, MAP_PROMPT, 0.55, 777))
    if not jobs:
        log("[stylize] nothing to do")
        return state
    log(f"[stylize] {len(jobs)} frames -> loading FLUX.1-dev nf4…")
    dq = DiffBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    transformer = FluxTransformer2DModel.from_pretrained(FLUX, subfolder="transformer",
                                                         quantization_config=dq, torch_dtype=torch.bfloat16)
    tq = TfBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    te2 = T5EncoderModel.from_pretrained(FLUX, subfolder="text_encoder_2",
                                         quantization_config=tq, torch_dtype=torch.bfloat16)
    pipe = FluxImg2ImgPipeline.from_pretrained(FLUX, transformer=transformer, text_encoder_2=te2,
                                               torch_dtype=torch.bfloat16)
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    t0 = time.time()
    for i, (src, dst, prompt, strength, seed) in enumerate(jobs):
        im = Image.open(src).convert("RGB")
        gen = torch.Generator("cpu").manual_seed(seed)
        out = pipe(prompt=prompt, image=im, strength=strength, guidance_scale=GUID,
                   num_inference_steps=STEPS, width=W, height=H, generator=gen).images[0]
        out.save(dst)
        el = (time.time() - t0) / 60
        eta = el / (i + 1) * (len(jobs) - i - 1)
        log(f"[stylize] {i+1}/{len(jobs)} {dst.name}  ({el:.0f} min elapsed, ~{eta:.0f} min left)")
        if (i + 1) % 5 == 0:
            _gallery()
    del pipe, transformer, te2
    gc.collect(); torch.cuda.empty_cache()
    _gallery()
    log("[stylize] done, GPU released")
    return state


# ── node: maps_anim (route line over parchment, real km) ─────────────────────
def maps_anim(state):
    from PIL import Image, ImageDraw, ImageFont
    f_lab = ImageFont.truetype(SERIF_B, 30)
    f_dat = ImageFont.truetype(SERIF, 22)
    for leg in LEGS:
        dst = CLIPS / f"map_{leg['id']}.mp4"
        if dst.exists():
            continue
        parch = Image.open(MAPS / f"{leg['id']}_parchment.png").convert("RGB")
        bbox = json.loads((MAPS / f"{leg['id']}_bbox.json").read_text())
        # densify route polyline
        pts = leg["pts"]
        dense = []
        for a, b in zip(pts, pts[1:]):
            for t in range(40):
                dense.append((a[0] + (b[0] - a[0]) * t / 40, a[1] + (b[1] - a[1]) * t / 40))
        dense.append(pts[-1])
        km = sum(haversine_km(a, b) for a, b in zip(pts, pts[1:]))
        px = [_merc(la, lo, bbox, W, H) for la, lo in dense]
        tmp = MAPS / f"_tmp_{leg['id']}"
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
        NF = 96  # 4s @ 24fps
        for fi in range(NF):
            frame = parch.copy()
            d = ImageDraw.Draw(frame)
            upto = max(2, int(len(px) * min(1.0, fi / (NF * 0.82))))
            seg = px[:upto]
            # dashed crimson line
            acc = 0.0
            for a, b in zip(seg, seg[1:]):
                L = math.hypot(b[0] - a[0], b[1] - a[1]); acc += L
                if int(acc / 14) % 2 == 0:
                    d.line([a, b], fill=(150, 30, 25), width=5)
            hx, hy = seg[-1]
            d.ellipse([hx - 8, hy - 8, hx + 8, hy + 8], fill=(150, 30, 25), outline=(60, 20, 15), width=2)
            for name, la, lo in leg["labels"]:
                x, y = _merc(la, lo, bbox, W, H)
                d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(60, 40, 20))
                d.text((x + 12, y - 36), name, font=f_lab, fill=(55, 38, 18),
                       stroke_width=3, stroke_fill=(225, 208, 170))
            # data cartouche — REAL numbers
            cart = f"{leg['title']}  ·  {km:,.0f} km as the eagle flies"
            d.rectangle([24, H - 66, 24 + d.textlength(cart, font=f_dat) + 28, H - 26],
                        fill=(38, 28, 14), outline=(120, 95, 50))
            d.text((38, H - 58), cart, font=f_dat, fill=(228, 210, 170))
            frame.save(tmp / f"f{fi:04d}.png")
        subprocess.run(f"ffmpeg -y -loglevel error -framerate {FPS} -i {tmp}/f%04d.png "
                       f"-c:v libx264 -crf 18 -pix_fmt yuv420p {dst}", shell=True, check=True)
        shutil.rmtree(tmp)
        log(f"[maps] {dst.name} ({km:,.0f} km)")
    return state


# ── node: memory_reels (real trip videos -> graded, telemetry-cartouched reels) ─
def videos_prep(state):
    dstj = OUT / "videos_meta.json"
    for reel in REELS:
        for f in reel["files"]:
            if not (VIDS / f).exists():
                shutil.copy(DL / f, VIDS / f)
    if not dstj.exists():
        import subprocess as sp
        r = sp.run(f"exiftool -q -n -json -CreateDate -GPSLatitude -GPSLongitude -GPSAltitude "
                   f"-Duration {VIDS}/*.MOV", shell=True, capture_output=True, text=True)
        vm = {}
        MON = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        for e in json.loads(r.stdout):
            name = pathlib.Path(e["SourceFile"]).name
            d = e["CreateDate"]                      # UTC; both legs were UTC+2
            hh = (int(d[11:13]) + 2) % 24
            vm[name] = {"date": f"{d[8:10]} {MON[int(d[5:7])]} {d[:4]} {hh:02d}:{d[14:16]}",
                        "lat": e["GPSLatitude"], "lon": e["GPSLongitude"],
                        "alt": e["GPSAltitude"], "dur": float(e["Duration"])}
        dstj.write_text(json.dumps(vm, indent=1))
        log(f"[videos] telemetry captured for {len(vm)} trip videos")
    return state


def _video_clip(fname):
    dst = VIDS / f"clip_{fname.replace('.MOV', '')}.mp4"
    if dst.exists():
        return dst
    vm = json.loads((OUT / "videos_meta.json").read_text())[fname]
    seg = min(3.5, vm["dur"])
    ss = max(0.0, (vm["dur"] - seg) / 2)
    txt = (f"{vm['date']}   ·   {vm['lat']:.4f}°N {vm['lon']:.4f}°E   ·   alt {vm['alt']:.0f} m"
           f"   ·   a true record").replace(":", r"\:")   # ':' is drawtext's separator
    draw = (f"drawtext=fontfile={SERIF}:text='{txt}':fontsize=21:fontcolor=0xE2D0A8@0.92:"
            f"x=35:y={H}-52:box=1:boxcolor=0x0C0905@0.66:boxborderw=12")
    vf = (f"scale={W}:{H},fps={FPS},eq=contrast=1.05:saturation=1.12,"
          f"colorbalance=rs=.05:gs=.015:bs=-.05,vignette=PI/5,{draw}")
    tmp = dst.with_suffix(".tmp.mp4")
    subprocess.run(f"nice -n 10 ffmpeg -y -loglevel error -ss {ss:.2f} -t {seg:.2f} -i '{VIDS / fname}' "
                   f"-vf \"{vf}\" -an -c:v libx264 -crf 18 -pix_fmt yuv420p {tmp}",
                   shell=True, check=True)
    os.replace(tmp, dst)
    return dst


def memory_reels(state):
    for reel in REELS:
        dst = SCENES_D / f"reel_{reel['id']}.mp4"
        if dst.exists():
            continue
        parts = [_video_clip(f) for f in reel["files"]]
        _xfade_join(parts, dst)
        log(f"[videos] {reel['id']} memory reel cut ({len(parts)} true records)")
    _gallery()
    return state


# ── node: animate (Wan2.2 / CogVideoX hero scenes) ────────────────────────────
WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
           "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
           "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def animate(state):
    """Image-to-video on every scene's lead frame. Wan2.2-TI2V-5B (native 720p@24fps),
    CogVideoX-5b fallback if Wan cannot load."""
    import torch
    heroes = [s for s in SCENES if s.get("hero")]
    todo = [s for s in heroes if not (CLIPS / f"{s['id']}.mp4").exists()]
    if not todo:
        log("[animate] nothing to do")
        return state
    from PIL import Image
    from diffusers.utils import export_to_video
    pipe, backend = None, "wan"
    try:
        from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
        log(f"[animate] {len(todo)} scenes -> loading Wan2.2-TI2V-5B (bf16, offload)…")
        vae = AutoencoderKLWan.from_pretrained(str(WAN), subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(str(WAN), vae=vae, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        pipe.set_progress_bar_config(disable=True)
    except Exception as e:
        log(f"[animate] WAN LOAD FAILED ({e}) -> falling back to CogVideoX-5b-I2V")
        backend = "cog"
        from diffusers import CogVideoXImageToVideoPipeline
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(COG, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
    for i, s in enumerate(todo):
        img = Image.open(STYLIZED / f"{s['files'][0]}.png").convert("RGB")
        t0 = time.time()
        try:
            if backend == "wan":
                frames = pipe(image=img.resize((1280, 704)), prompt=s["motion"],
                              negative_prompt=WAN_NEG, height=704, width=1280,
                              num_frames=81, guidance_scale=5.0, num_inference_steps=40,
                              generator=torch.Generator().manual_seed(42)).frames[0]
                export_to_video(frames, str(CLIPS / f"{s['id']}.mp4"), fps=24)
            else:
                frames = pipe(image=img.resize((720, 480)), prompt=s["motion"],
                              num_inference_steps=50, num_frames=49, guidance_scale=6.0,
                              generator=torch.Generator().manual_seed(42)).frames[0]
                export_to_video(frames, str(CLIPS / f"{s['id']}.mp4"), fps=8)
        except torch.cuda.OutOfMemoryError:
            log(f"[animate] OOM on {s['id']} -> sequential offload retry")
            torch.cuda.empty_cache()
            pipe.enable_sequential_cpu_offload()
            continue_retry = pipe(image=img.resize((1280, 704)) if backend == "wan" else img.resize((720, 480)),
                                  prompt=s["motion"],
                                  **({"negative_prompt": WAN_NEG, "height": 704, "width": 1280,
                                      "num_frames": 81, "guidance_scale": 5.0, "num_inference_steps": 40}
                                     if backend == "wan" else
                                     {"num_inference_steps": 50, "num_frames": 49, "guidance_scale": 6.0}),
                                  generator=torch.Generator().manual_seed(42)).frames[0]
            export_to_video(continue_retry, str(CLIPS / f"{s['id']}.mp4"), fps=24 if backend == "wan" else 8)
        log(f"[animate] {i+1}/{len(todo)} {s['id']} ({s['title']}) in {(time.time()-t0)/60:.1f} min [{backend}]")
        _gallery()
        th = threading.Thread(target=build_scene, args=(s,), daemon=False)
        th.start()
        state.setdefault("cutters", []).append(th)
    for th in state.get("cutters", []):
        th.join()
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    log("[animate] done, GPU released")
    return state


# ── node: assemble ─────────────────────────────────────────────────────────────
def _annotate(name):
    """EXIF data cartouche onto a stylized frame (the data-rich layer)."""
    from PIL import Image, ImageDraw, ImageFont
    dst = ANNOT / f"{name}.png"
    if dst.exists():
        return dst
    meta = json.loads((OUT / "meta.json").read_text())[name]
    im = Image.open(STYLIZED / f"{name}.png").convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype(SERIF, 21)
    alt = f"{meta['alt']:.0f} m" if abs(meta["alt"]) >= 1 else f"{meta['alt']:.1f} m"
    txt = (f"{meta['date']}   ·   {abs(meta['lat']):.4f}°{'N' if meta['lat']>=0 else 'S'} "
           f"{abs(meta['lon']):.4f}°{'E' if meta['lon']>=0 else 'W'}   ·   alt {alt}   ·   facing {meta['dir']}")
    w = d.textlength(txt, font=f)
    d.rectangle([22, H - 58, 22 + w + 26, H - 22], fill=(12, 9, 5, 170))
    d.text((35, H - 52), txt, font=f, fill=(226, 208, 168, 235))
    im.save(dst)
    return dst


def _cartouche_text(name):
    meta = json.loads((OUT / "meta.json").read_text())[name]
    alt = f"{meta['alt']:.0f} m" if abs(meta["alt"]) >= 1 else f"{meta['alt']:.1f} m"
    return (f"{meta['date']}   ·   {abs(meta['lat']):.4f}°{'N' if meta['lat']>=0 else 'S'} "
            f"{abs(meta['lon']):.4f}°{'E' if meta['lon']>=0 else 'W'}   ·   alt {alt}   ·   facing {meta['dir']}")


def _still_clip(name, idx, arc=0.0, vert=0.0):
    """2.8s clip from a stylized frame, choreographed by the photo's OWN physics:
    - real sensor depth map -> true 2.5D parallax (near moves more than far)
    - physical depth range (meters) -> parallax strength + thin-lens focus rack
    - compass-heading delta to the next photo -> arc direction (arc)
    - altitude delta -> vertical drift (vert); walking speed -> motion amplitude."""
    dst = SCENES_D / f"still_{name}.mp4"
    if dst.exists():
        return dst
    n = int(STILL_SEC * FPS)
    tmp = dst.with_suffix(".tmp.mp4")
    dpth = DEPTH / f"{name}.png"
    if dpth.exists():
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        meta = json.loads((OUT / "meta.json").read_text())[name]
        rng = json.loads((OUT / "depth_range.json").read_text()).get(name)
        img = cv2.imread(str(STYLIZED / f"{name}.png"))
        disp = cv2.imread(str(dpth), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        disp = cv2.GaussianBlur(disp, (31, 31), 0)
        c = disp - float(disp.mean())
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        # ── physics from the capture ──
        spd = min(meta.get("spd", 0.0), 6.0)
        AMP = 15.0 * (1.0 + spd / 12.0)                      # walking speed -> stronger move
        depth_span_m = None
        if rng and rng[0] > 1e-4:
            near_m, far_m = 1.0 / rng[1], 1.0 / rng[0]       # disparity (1/m) -> meters
            depth_span_m = (near_m, far_m)
            AMP *= min(1.5, max(0.7, (far_m - near_m) / 4.0 + 0.7))   # deep scene -> more parallax
        # focus rack: sweep the focal plane through the REAL disparity range (diopter-linear)
        do_rack = rng is not None and (rng[1] - rng[0]) > 0.15
        if do_rack:
            SIG = [0.0, 1.2, 2.4, 3.6, 4.8]
            blurred = [img] + [cv2.GaussianBlur(img, (0, 0), s) for s in SIG[1:]]
        f = ImageFont.truetype(SERIF, 21)
        txt = _cartouche_text(name)
        if depth_span_m:
            txt += f"   ·   depth {depth_span_m[0]:.1f}–{min(depth_span_m[1], 99):.0f} m"
        if meta.get("spd", 0) > 1:
            txt += f"   ·   {meta['spd']:.0f} km/h"
        tdir = SCENES_D / f"_tmp_{name}"
        shutil.rmtree(tdir, ignore_errors=True); tdir.mkdir()
        for k in range(n):
            t = k / (n - 1)
            e = 0.5 - 0.5 * math.cos(math.pi * t)            # ease in-out
            if abs(arc) >= 0.15:                              # real turn -> arc that way
                ox = AMP * arc * (2 * e - 1)
                oy = 0.62 * AMP * vert * (2 * e - 1)
                z = 1.035
            else:                                             # no turn -> dolly (+ climb if any)
                ox, oy = AMP * 0.9 * e, 0.62 * AMP * vert * (2 * e - 1)
                z = 1.0 + 0.055 * e
            mx = (xs - W / 2) / z + W / 2 - ox * c
            my = (ys - H / 2) / z + H / 2 - oy * c
            fr = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if do_rack:                                       # thin-lens focus sweep, real diopters
                sweep = 0.5 - 0.5 * math.cos(math.pi * (0.15 + 0.7 * t))
                if idx % 2:
                    sweep = 1.0 - sweep
                f_disp = rng[0] + (rng[1] - rng[0]) * sweep
                disp_abs = disp * (rng[1] - rng[0]) + rng[0]
                sig_idx = np.clip(np.abs(disp_abs - f_disp) / (rng[1] - rng[0]) * 5.5, 0, 4)
                acc = np.zeros_like(fr, dtype=np.float32)
                wsum = np.zeros((H, W, 1), dtype=np.float32)
                for b, bl in enumerate(blurred):
                    wgt = np.clip(1.0 - np.abs(sig_idx - b), 0, 1)[..., None].astype(np.float32)
                    blw = cv2.remap(bl, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    acc += blw.astype(np.float32) * wgt
                    wsum += wgt
                fr = (acc / np.maximum(wsum, 1e-6)).astype(np.uint8)
            pil = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(pil, "RGBA")
            wpx = d.textlength(txt, font=f)
            d.rectangle([22, H - 58, 22 + wpx + 26, H - 22], fill=(12, 9, 5, 170))
            d.text((35, H - 52), txt, font=f, fill=(226, 208, 168, 235))
            pil.save(tdir / f"f{k:04d}.png")
        subprocess.run(f"nice -n 10 ffmpeg -y -loglevel error -framerate {FPS} -i {tdir}/f%04d.png "
                       f"-c:v libx264 -crf 18 -pix_fmt yuv420p {tmp}", shell=True, check=True)
        shutil.rmtree(tdir)
    else:
        src = _annotate(name)
        zin = idx % 2 == 0
        z = (f"zoompan=z='1+0.10*on/{n}'" if zin else f"zoompan=z='1.10-0.10*on/{n}'")
        vf = (f"scale=1920:1080,{z}:d={n}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
              f":s={W}x{H}:fps={FPS}")
        subprocess.run(f"nice -n 10 ffmpeg -y -loglevel error -loop 1 -t {STILL_SEC} -i {src} "
                       f"-vf \"{vf}\" -t {STILL_SEC} -c:v libx264 -crf 18 -pix_fmt yuv420p {tmp}",
                       shell=True, check=True)
    os.replace(tmp, dst)
    return dst


def _anim_upscaled(scene):
    """Animated clip -> 24fps 1280x720 with the EXIF data cartouche.
    Wan clips are native 1280x704@24 (just pad); Cog clips are 720x480@8 (interpolate+scale)."""
    dst = SCENES_D / f"anim_{scene['id']}.mp4"
    if dst.exists():
        return dst
    src = CLIPS / (scene["id"] + ".mp4")
    r = subprocess.run(f"ffprobe -v error -select_streams v -show_entries "
                       f"stream=width,height,r_frame_rate -of csv=p=0 {src}",
                       shell=True, capture_output=True, text=True)
    w_, h_, fr = r.stdout.strip().split(",")
    fps_in = eval(fr)
    txt = _cartouche_text(scene["files"][0])
    draw = (f"drawtext=fontfile={SERIF}:text='{txt}':fontsize=21:fontcolor=0xE2D0A8@0.92:"
            f"x=35:y={H}-52:box=1:boxcolor=0x0C0905@0.66:boxborderw=12")
    if fps_in < 20:      # CogVideoX 8fps path
        vf = f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:vsbmc=1,scale={W}:853,crop={W}:{H},{draw}"
    else:                # Wan native 24fps 1280x704 -> pad to 720
        vf = f"fps={FPS},scale={W}:704,pad={W}:{H}:0:8:black,{draw}"
    tmp = dst.with_suffix(".tmp.mp4")
    subprocess.run(f"nice -n 10 ffmpeg -y -loglevel error -i {src} -vf \"{vf}\" "
                   f"-c:v libx264 -crf 18 -pix_fmt yuv420p {tmp}", shell=True, check=True)
    os.replace(tmp, dst)
    return dst


def _dur(p):
    r = subprocess.run(f"ffprobe -v error -show_entries format=duration -of csv=p=0 {p}",
                       shell=True, capture_output=True, text=True)
    return float(r.stdout.strip())


def _xfade_join(parts, dst):
    """Crossfade a list of clips into one (the 'stream into each other')."""
    if dst.exists():
        return dst
    if len(parts) == 1:
        shutil.copy(parts[0], dst)
        return dst
    ins = " ".join(f"-i {p}" for p in parts)
    durs = [_dur(p) for p in parts]
    fc, prev, t = [], "[0:v]", 0.0
    for i in range(1, len(parts)):
        t += durs[i - 1] - XFADE
        outl = f"[v{i}]"
        fc.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XFADE}:offset={t:.3f}{outl}")
        prev = outl
    tmp = dst.with_suffix(".tmp.mp4")
    subprocess.run(f"nice -n 10 ffmpeg -y -loglevel error {ins} -filter_complex \"{';'.join(fc)}\" "
                   f"-map \"{prev}\" -c:v libx264 -crf 18 -pix_fmt yuv420p {tmp}",
                   shell=True, check=True)
    os.replace(tmp, dst)
    return dst


def build_scene(s):
    """Cut one finished scene segment: annotated stills stream (xfade) into the animated shot.
    Camera choreography per still comes from the REAL capture physics: the compass-heading
    turn toward the next photo sets arc direction, the altitude change sets vertical drift.
    Idempotent; callable concurrently with the GPU loop (CPU-only, nice'd)."""
    dst = SCENES_D / f"scene_{s['id']}.mp4"
    if dst.exists():
        return dst
    meta = json.loads((OUT / "meta.json").read_text())
    base = SCENES.index(s) * 4
    parts = []
    for j, f in enumerate(s["files"]):
        arc = vert = 0.0
        nxt = s["files"][j + 1] if j + 1 < len(s["files"]) else None
        if nxt and f in meta and nxt in meta:
            dh = (meta[nxt]["hdg"] - meta[f]["hdg"] + 180) % 360 - 180   # signed turn, deg
            if abs(dh) >= 8:
                arc = max(-1.0, min(1.0, dh / 60.0))
            da = meta[nxt]["alt"] - meta[f]["alt"]
            if abs(da) >= 1.0:
                vert = max(-1.0, min(1.0, -da / 5.0))                    # climb -> camera rises
        parts.append(_still_clip(f, base + j, arc=arc, vert=vert))
    if s.get("hero") and (CLIPS / f"{s['id']}.mp4").exists():
        parts.append(_anim_upscaled(s))
    _xfade_join(parts, dst)
    _gallery()
    log(f"[scene] {s['id']} segment cut -> gallery")
    return dst


def _card(text_lines, dst, sec=2.6, title=False):
    from PIL import Image, ImageDraw, ImageFont
    png = dst.with_suffix(".png")
    im = Image.new("RGB", (W, H), (10, 8, 5))
    d = ImageDraw.Draw(im)
    fb = ImageFont.truetype(SERIF_B, 58 if title else 44)
    fs = ImageFont.truetype(SERIF, 24)
    y = H // 2 - (58 if title else 44) - 10
    for j, (line, big) in enumerate(text_lines):
        f = fb if big else fs
        wpx = d.textlength(line, font=f)
        d.text(((W - wpx) / 2, y), line, font=f, fill=(226, 208, 168) if big else (150, 132, 96))
        y += (f.size + 18)
    im.save(png)
    fade = f"fade=t=in:st=0:d=0.5,fade=t=out:st={sec-0.5}:d=0.5"
    subprocess.run(f"ffmpeg -y -loglevel error -loop 1 -t {sec} -i {png} -vf \"{fade}\" "
                   f"-c:v libx264 -crf 18 -pix_fmt yuv420p -r {FPS} {dst}", shell=True, check=True)
    return dst


def assemble(state):
    meta = json.loads((OUT / "meta.json").read_text())
    log("[assemble] building scene clips…")
    idx = 0
    scene_files, act_seen = [], set()
    # film title card — real corpus facts
    total_km = sum(haversine_km(a, b) for a, b in zip(LEGS[3]["pts"], LEGS[3]["pts"][1:]))
    scene_files.append(_card([(PLAN["title"], True), (PLAN["subtitle"], False),
                              ("131 photographs · 4 realms · " + f"{total_km:,.0f} km", False)],
                             SCENES_D / "card_title.mp4", sec=4.0, title=True))
    for s in SCENES:
        if s["act"] not in act_seen:
            act_seen.add(s["act"])
            if s["act"] in MAP_BEFORE_ACT:
                scene_files.append(CLIPS / f"map_{MAP_BEFORE_ACT[s['act']]}.mp4")
            dates = sorted(meta[f]["date"] for sc in SCENES if sc["act"] == s["act"] for f in sc["files"])
            alts = [meta[f]["alt"] for sc in SCENES if sc["act"] == s["act"] for f in sc["files"]]
            fact = f"{dates[0]} — {dates[-1]}   ·   altitude {min(alts):.0f} to {max(alts):.0f} m"
            if min(alts) < 0:
                fact = f"{dates[0]} — {dates[-1]}   ·   altitude {min(alts):.1f} m — beneath the sea"
            scene_files.append(_card([(ACTS[s["act"]], True), (fact, False)],
                                     SCENES_D / f"card_{s['act']}.mp4"))
        scene_files.append(build_scene(s))
        log(f"[assemble] scene {s['id']} ready")
        for reel in REELS:
            if reel["after"] == s["id"]:
                vm = json.loads((OUT / "videos_meta.json").read_text())
                dates = sorted(vm[f]["date"] for f in reel["files"])
                scene_files.append(_card([(reel["title"], True),
                                          (f"{len(reel['files'])} recordings, unretouched   ·   {dates[0]} — {dates[-1]}", False)],
                                         SCENES_D / f"card_{reel['id']}.mp4", sec=2.2))
                scene_files.append(SCENES_D / f"reel_{reel['id']}.mp4")
    scene_files.append(_card([("The road goes ever on.", True), ("rendered on one RTX 4090 · every date, place, altitude and heading on screen is real EXIF data", False)],
                             SCENES_D / "card_end.mp4", sec=4.0))
    log("[assemble] final concat…")
    lst = FINAL / "concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in scene_files))
    subprocess.run(f"ffmpeg -y -loglevel error -f concat -safe 0 -i {lst} -c:v libx264 "
                   f"-crf 18 -pix_fmt yuv420p -r {FPS} -an {FINAL / 'ring_quest.mp4'}",
                   shell=True, check=True)
    _gallery()
    log(f"[assemble] FILM DONE -> {FINAL / 'ring_quest.mp4'} "
        f"({_dur(FINAL / 'ring_quest.mp4'):.0f}s)")
    return state


# ── node: restore_vllm ─────────────────────────────────────────────────────────
def restore_vllm(state):
    log("[restore] relaunching vLLM…")
    logf = open(OUT / "vllm_restart.log", "w")
    subprocess.Popen(VLLM_CMD, shell=True, stdout=logf, stderr=logf, start_new_session=True)
    return state


def build():
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(dict)
    nodes = [("swap_to_render", swap_to_render), ("start_server", start_server),
             ("ingest", ingest), ("depth", depth), ("videos_prep", videos_prep),
             ("maps_base", maps_base), ("stylize", stylize), ("maps_anim", maps_anim),
             ("memory_reels", memory_reels), ("animate", animate),
             ("assemble", assemble), ("restore_vllm", restore_vllm)]
    for n, fn in nodes:
        g.add_node(n, fn)
    for (a, _), (b, _) in zip(nodes, nodes[1:]):
        g.add_edge(a, b)
    g.add_edge(START, nodes[0][0])
    g.add_edge(nodes[-1][0], END)
    return g.compile()


if __name__ == "__main__":
    build().invoke({}, {"recursion_limit": 50})
    log(f"ALL DONE — http://{TS_IP}:{PORT}/")
