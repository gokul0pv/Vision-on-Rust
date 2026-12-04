"""Vision on Rust <-> Vision Station, through Vision Station's own code.

  python vs_bridge.py prepare <job side folder> <out>
      out/data       training pictures exactly as a "Model teaching run" makes them
      out/state.pkl  what the check below needs (pictures, fixtures, checks)
  python vs_bridge.py compare <out> <model.onnx> <imgsz> <result.json>
      the teaching run's own test (checks learned, found on the good pictures and
      on moved copies, painted-out parts caught) for this model and for the job's
      current model (advanced/model.onnx, cached in out/current_check.json)

Progress goes out as JSON lines. VS_ROOT names the Vision Station folder.
"""
import json
import os
import pickle
import sys
import time

ROOT = os.environ.get("VS_ROOT") or r"C:\Users\ADMIN\Desktop\vision-station-desktop"
sys.path.insert(0, ROOT)
os.environ.setdefault("VS_DEVICE", "CPU")


def say(**kw):
    sys.stdout.write(json.dumps(kw) + "\n")
    sys.stdout.flush()


try:
    from vision_station.core import advanced, engine  # noqa: E402
except Exception as e:  # pragma: no cover
    say(t="error", message="Vision Station not found at %s: %s" % (ROOT, e))
    sys.exit(2)


def session(folder, out):
    s = advanced.Session(engine.Project(folder), grab=None)
    s.new = out

    def stage(name, frac=0.0, detail=""):
        say(t="progress", stage=name, frac=round(float(frac), 3), detail=detail)
    s._stage = stage
    return s


def prepare(folder, out):
    os.makedirs(out, exist_ok=True)
    s = session(folder, out)
    good = os.path.join(advanced.folder_of(folder), "good")
    if not os.path.isdir(good):
        say(t="error", message="This job has no teaching pictures yet (advanced/good). "
                               "Run a Model teaching run in Vision Station once.")
        return 1
    pics = sorted(os.path.join(good, f) for f in os.listdir(good) if f.endswith(".png"))
    t = time.time()
    fixtures, report = s._check_pictures(pics)
    data, zoom, items, skipped = s._prepare(pics, fixtures)
    with open(os.path.join(out, "state.pkl"), "wb") as f:
        pickle.dump({"folder": folder, "pics": pics, "fixtures": fixtures, "zoom": zoom,
                     "items": items, "fail_on": s.fail_on}, f)
    say(t="prepared", data=os.path.dirname(data), tiles=s.tiles, checks=len(items),
        skipped=skipped, seconds=round(time.time() - t, 1))
    return 0


def check(out, onnx, imgsz=None):
    with open(os.path.join(out, "state.pkl"), "rb") as f:
        st = pickle.load(f)
    s = session(st["folder"], out)
    s.fail_on = st["fail_on"]
    zoom = st["zoom"]
    base = advanced.IMGSZ
    if imgsz and int(imgsz) != base:
        # a smaller network over the same tiles: the detector cuts imgsz/zoom pixels
        zoom = zoom * int(imgsz) / base
        advanced.IMGSZ = int(imgsz)
    advanced.clear_cache()
    t = time.time()
    try:
        v = s._validate(onnx, st["pics"], st["fixtures"], zoom, st["items"])
    finally:
        advanced.IMGSZ = base
    cm = v.pop("conf_min")
    v.pop("thresholds", None)
    learned = v["learned"]
    return {"learned": len(learned), "checks": len(st["items"]), "not_learned": v["not_learned"],
            "found_share": v["found_share"], "missing_caught": v["missing_caught"],
            "missing_tried": v["missing_tried"], "pictures": v["pictures"],
            "conf_min": round(min([cm[k] for k in learned] or [0.0]), 3),
            "seconds": round(time.time() - t, 1)}


def compare(out, onnx, imgsz, result):
    with open(os.path.join(out, "state.pkl"), "rb") as f:
        st = pickle.load(f)
    say(t="progress", stage="forge", frac=0.0, detail="testing the new model")
    mine = check(out, onnx, imgsz)
    cur_path = os.path.join(advanced.folder_of(st["folder"]), "model.onnx")
    cache = os.path.join(out, "current_check.json")
    current = None
    if os.path.isfile(cur_path):
        key = [cur_path, os.path.getmtime(cur_path)]
        try:
            with open(cache) as f:
                c = json.load(f)
            if c.get("key") == key:
                current = c["result"]
        except (OSError, ValueError, KeyError):
            pass
        if current is None:
            say(t="progress", stage="current", frac=0.0, detail="testing the job's current model")
            current = check(out, cur_path)
            with open(cache, "w") as f:
                json.dump({"key": key, "result": current}, f)
    res = {"forge": mine, "current": current, "job": st["folder"], "time": time.time()}
    with open(result, "w") as f:
        json.dump(res, f, indent=1)
    say(t="vscheck", **res)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit({"prepare": prepare, "compare": compare}[cmd](*sys.argv[2:]) or 0)
