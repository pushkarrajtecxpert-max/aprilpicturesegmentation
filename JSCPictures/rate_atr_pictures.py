"""
Rate the pictures in the ATR file (audit_photo1-3 and atr_photo1-3) with the YOLO classification
model of each record's parameter, and write a ratings file for the ATR portal.

    ATR_csv.csv  +  pt_files_list.csv   ->   atr_ratings.csv
    (records)       (classification models)  (load it in the portal's "Ratings / scores file" box,
                                              then load the Positive / Negative CSV -> Accuracy + Health pages)

Where the pictures come from (all optional, use what you have):
    --atr_dir    folder with the downloaded ATR pictures      (default D:\\SeptemberPictures\\ATR_Images; skipped if missing)
    --audit_dir  one or more folders with the audit pictures  (searched recursively)
    --sas        (optional) a blob SAS token; pictures that are in none of the folders are downloaded from their
                 BlobURL + token into --download_dir. Without --sas nothing is downloaded.
Pictures are matched by file name, ignoring upper/lower case and the extension (many ATR links have none).
A picture that cannot be found is listed with Status image_not_found; nothing stops the run.

Safe to stop and re-run: every prediction is written as it is made, finished pictures are skipped on re-run,
and pictures that were not found are retried (so you can add a folder or a token later).

Usage:
    python rate_atr_pictures.py --atr_csv ATR_csv.csv --pt_list pt_files_list.csv --limit 200            (try 200 records first)
    python rate_atr_pictures.py --atr_csv ATR_csv.csv --pt_list pt_files_list.csv --audit_dir "D:\\SeptemberPictures\\Audit_Images"
    python rate_atr_pictures.py ... --kinds atr          (rate only the ATR pictures)
"""

import os
import re
import csv
import sys
import time
import argparse
import faulthandler
import traceback
from urllib.parse import urlparse, urlsplit, urlunsplit, unquote, quote
from urllib.request import Request, urlopen

# A native crash (segfault, DLL, GPU driver) writes its stack trace here instead of silently closing the console.
_crash_log = open("rate_atr_crash.log", "w")
faulthandler.enable(file=_crash_log, all_threads=True)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd

EXCLUDE_RUNS = ["all_categories", "all_parameter", "_split_model"]       # same selection as yolo_classify_predict_from_pt_list.py
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
NOT_IMAGE = re.compile(r"\.(mp4|mov|webm|m4a|mp3|wav|aac)(\?|$)", re.I)
COLUMNS = ["BlobURL", "FileName", "PictureKind", "RecordId", "ParameterName", "Model", "RatingName",
           "Confidence", "RankingScore", "Status"]
DONE = ("ok", "no_model", "not_an_image")


def key_of(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower().replace("&", "and"))


def read_csv_any(path):
    for enc in ("utf-8-sig", "cp1252", "utf-16", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"Could not decode {path}")


def url_name(url):
    return os.path.basename(unquote(urlparse(str(url)).path)).lower()


def stem(name):
    return re.sub(r"\.[^.]+$", "", name)


def index_folders(dirs):
    idx = {}
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower().endswith(IMAGE_EXT):
                    p = os.path.join(root, f)
                    idx[f.lower()] = p
                    idx[stem(f.lower())] = p          # ATR links often have no extension
    return idx


def load_pictures(atr_csv, kinds, jsc_filter, limit):
    df = read_csv_any(atr_csv)
    df = df.replace("NULL", "")
    df = df.rename(columns={df.columns[0]: "RecordId"}) if "RecordId" not in df.columns else df
    if jsc_filter:
        df = df[df["JSCName"].str.contains(jsc_filter, case=False, regex=False)]
    if limit:
        df = df.head(limit)
    pics = []
    for _, r in df.iterrows():
        for kind, prefix in (("audit", "audit_photo"), ("atr", "atr_photo")):
            if kind not in kinds:
                continue
            for n in (1, 2, 3):
                url = r.get(f"{prefix}{n}", "").strip()
                if url:
                    pics.append({"url": url, "kind": kind, "rec": r["RecordId"], "param": r["ParameterName"].strip()})
    return df, pics


def download(url, sas, dest_dir, kind):
    """Fetch BlobURL(+SAS) into dest_dir; returns the local path or None."""
    name = os.path.basename(unquote(urlparse(url).path)) or "picture"
    if not name.lower().endswith(IMAGE_EXT):
        name += ".jpg"                                   # ultralytics only reads files with an image extension
    path = os.path.join(dest_dir, kind, name)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    u = urlsplit(url)                                    # blob links can contain spaces: percent-encode the path
    full = urlunsplit((u.scheme, u.netloc, quote(unquote(u.path), safe="/"), u.query, u.fragment))
    if sas:
        full += ("&" if u.query else "?") + sas.lstrip("?&")
    try:
        with urlopen(Request(full), timeout=60) as resp, open(path, "wb") as f:
            f.write(resp.read())
        return path
    except Exception as e:
        print(f"  download failed ({e}): {url}")
        if os.path.exists(path):
            os.remove(path)
        return None


def main(a):
    from ultralytics import YOLO
    try:
        import torch
        device = 0 if (torch.cuda.is_available() and os.environ.get("FORCE_CPU") != "1") else "cpu"
    except ImportError:
        device = "cpu"

    os.makedirs(a.out_dir, exist_ok=True)
    print("Python:", sys.version.split()[0], "| Device:", device)

    # ---------------------------------------------------------- records and pictures
    try:
        records, pics = load_pictures(a.atr_csv, a.kinds, a.jsc, a.limit)
    except FileNotFoundError:
        return print(f"STOPPED: ATR file not found: {a.atr_csv}")
    print(f"{len(records)} records -> {len(pics)} pictures to rate ({', '.join(a.kinds)})")

    # ---------------------------------------------------------- models
    pt = None
    try:
        pt = read_csv_any(a.pt_list)
    except FileNotFoundError:
        return print(f"STOPPED: model list not found: {a.pt_list}")
    if "FullName" not in pt.columns:
        return print(f"STOPPED: no 'FullName' column in {a.pt_list}")
    specs = {}                                         # parameter key -> (run, path)
    for full in pt["FullName"].dropna().astype(str):
        if os.path.basename(full.replace("\\", "/")).lower() != a.weights.lower():
            continue
        run = full.replace("\\", "/").split("/")[-3]
        if any(x.lower() in run.lower() for x in EXCLUDE_RUNS):
            continue
        specs[key_of(re.sub(r"_model$", "", run))] = (run, full)
    print(f"{len(specs)} classification models in the list")

    by_model, no_model = {}, []
    for p in pics:
        if NOT_IMAGE.search(p["url"]):
            p["status"] = "not_an_image"
        elif key_of(p["param"]) not in specs:
            p["status"] = "no_model"
        else:
            by_model.setdefault(key_of(p["param"]), []).append(p)

    # ---------------------------------------------------------- resume
    out_csv = os.path.join(a.out_dir, "atr_ratings.csv")
    done = set()
    append = os.path.exists(out_csv) and os.path.getsize(out_csv) > 0
    if append:
        try:
            prev = pd.read_csv(out_csv, usecols=["BlobURL", "Status"], dtype=str, on_bad_lines="skip").dropna()
            done = set(prev.loc[prev["Status"].isin(DONE), "BlobURL"])
            with open(out_csv, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) not in (b"\n", b"\r"):
                    open(out_csv, "a", encoding="utf-8", newline="").write("\n")
            print(f"Resuming: {len(done)} pictures already rated")
        except Exception as e:
            print("Could not read the existing ratings file, starting a new one:", e)
            done, append = set(), False

    fh = open(out_csv, "a" if append else "w", encoding="utf-8-sig" if not append else "utf-8", newline="")
    w = csv.DictWriter(fh, fieldnames=COLUMNS)
    if not append:
        w.writeheader()

    def write(p, model="", rating="", conf="", status=""):
        w.writerow({"BlobURL": p["url"], "FileName": url_name(p["url"]), "PictureKind": p["kind"], "RecordId": p["rec"],
                    "ParameterName": p["param"], "Model": model, "RatingName": rating,
                    "Confidence": conf, "RankingScore": "" if conf == "" else round(conf / 100, 4), "Status": status})
        fh.flush()

    atr_dir = a.atr_dir if a.atr_dir and os.path.isdir(a.atr_dir) else None
    if a.atr_dir and not atr_dir:
        print(f"ATR folder not found, continuing without it: {a.atr_dir}")
    audit_idx = index_folders(a.audit_dir)
    atr_idx = index_folders([atr_dir]) if atr_dir else {}
    print(f"Indexed {len(audit_idx) // 2} audit files and {len(atr_idx) // 2} ATR files"
          + (f"; downloads go to {a.download_dir}" if a.sas is not None else ""))

    counts = {}
    def count(s): counts[s] = counts.get(s, 0) + 1

    for p in pics:                                     # pictures that cannot be rated by any model
        if "status" in p and p["url"] not in done:
            write(p, status=p["status"])
        if "status" in p:
            count(p["status"])

    # ---------------------------------------------------------- predict, one model at a time
    t_start = time.time()
    try:
        for k, items in by_model.items():
            run, path = specs[k]
            todo = [p for p in items if p["url"] not in done]
            print(f"\n[{run}] {len(todo)} pictures", flush=True)
            if not todo:
                continue
            if not os.path.exists(path):
                print("  MISSING MODEL FILE, skipped:", path)
                continue
            try:
                model = YOLO(path)
                if getattr(model, "task", "classify") != "classify":
                    print("  not a classification model, skipped")
                    continue
            except Exception as e:
                print("  ERROR loading model:", e)
                continue

            located = []                               # (picture, local path)
            for p in todo:
                n = url_name(p["url"])
                first, second = (audit_idx, atr_idx) if p["kind"] == "audit" else (atr_idx, audit_idx)
                local = first.get(n) or first.get(stem(n)) or second.get(n) or second.get(stem(n))
                if not local and a.sas is not None:
                    local = download(p["url"], a.sas, a.download_dir, p["kind"])
                if local:
                    located.append((p, local))
                else:
                    write(p, model=run, status="image_not_found"); count("image_not_found")

            for i in range(0, len(located), a.chunk):
                chunk = located[i:i + a.chunk]
                by_path = {lp: p for p, lp in chunk}
                seen = set()
                try:
                    for res in model.predict(source=[lp for _, lp in chunk], stream=True, batch=a.batch,
                                             device=device, verbose=False):
                        p = by_path.get(res.path)
                        if p is None:
                            continue
                        write(p, run, res.names[int(res.probs.top1)], round(float(res.probs.top1conf) * 100, 2), "ok")
                        seen.add(res.path); count("ok")
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    print(f"  batch error ({e}); retrying one by one")
                for p, lp in chunk:                    # anything the batch did not return
                    if lp in seen:
                        continue
                    try:
                        res = model.predict(source=lp, device=device, verbose=False)[0]
                        write(p, run, res.names[int(res.probs.top1)], round(float(res.probs.top1conf) * 100, 2), "ok")
                        count("ok")
                    except KeyboardInterrupt:
                        raise
                    except Exception as e:
                        write(p, model=run, status=f"error: {str(e)[:80]}"); count("error")
                os.fsync(fh.fileno())
                print(f"  {run}: {min(i + a.chunk, len(located))}/{len(located)}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped by user. Ratings so far are saved; run the same command again to resume.")
    finally:
        fh.flush()
        fh.close()

    # ---------------------------------------------------------- report
    res = pd.read_csv(out_csv, dtype=str, on_bad_lines="skip", keep_default_na=False)
    last = res.drop_duplicates("BlobURL", keep="last")
    lines = [f"{len(last)} pictures in {out_csv}", "", "By status:", last["Status"].value_counts().to_string(),
             "", "By picture kind and status:", last.groupby(["PictureKind", "Status"]).size().to_string()]
    nm = last[last["Status"] == "no_model"]["ParameterName"].value_counts().head(10)
    if len(nm):
        lines += ["", "Parameters with no model (most pictures first):", nm.to_string()]
    nf = (last["Status"] == "image_not_found").sum()
    if nf:
        lines += ["", f"{nf} pictures were not found. Add the folder that holds them (--atr_dir / --audit_dir),",
                  "or give --sas to download them, and run the same command again."]
    report = "\n".join(lines)
    open(os.path.join(a.out_dir, "atr_rating_report.txt"), "w", encoding="utf-8").write(report)
    print("\n" + report)
    print(f"\nLoad {out_csv} in the portal's 'Ratings / scores file' box, then load the Positive / Negative CSV,")
    print("choose RatingName as the rating column and press Apply. The Accuracy and Health pages then use the ratings.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atr_csv", default="ATR_csv.csv")
    ap.add_argument("--pt_list", default="pt_files_list.csv")
    ap.add_argument("--atr_dir", default=r"D:\SeptemberPictures\ATR_Images", help="optional; skipped if the folder does not exist")
    ap.add_argument("--audit_dir", nargs="*", default=[], help="optional; one or more folders with the audit pictures")
    ap.add_argument("--sas", default=None, help="optional blob SAS token; if given, pictures not found in the folders are downloaded")
    ap.add_argument("--download_dir", default="atr_downloads")
    ap.add_argument("--out_dir", default="atr_ratings")
    ap.add_argument("--kinds", nargs="+", choices=["audit", "atr"], default=["audit", "atr"])
    ap.add_argument("--weights", default="best.pt", help="best.pt or last.pt")
    ap.add_argument("--jsc", default=None, help="only records whose JSC name contains this text")
    ap.add_argument("--limit", type=int, default=None, help="only the first N records (test run)")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    try:
        main(args)
    except Exception:
        err = traceback.format_exc()
        print("\nUNEXPECTED ERROR:\n" + err)
        open("rate_atr_error.log", "w").write(err)
        print("The error was also saved to rate_atr_error.log")
        if sys.stdin and sys.stdin.isatty():
            input("Press Enter to close ...")
