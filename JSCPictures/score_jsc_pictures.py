"""
Score and rank every picture listed in JSCPictures.csv with your existing pipeline:

    image -> segmentation (YOLO) -> parameter confidence -> ResNet-50 rating -> ranking score

It imports the functions from your server file, so the segmentation model, the
object->parameter mapping, the parameter/domain CSV and the ResNet models are exactly
the ones your API uses. Nothing is duplicated here.

Because each picture in the CSV already has a known ParameterName and DomainName, the
script scores THAT parameter instead of guessing the top-3:

    parameter_confidence = segmentation confidence of the objects that map to this parameter
                           (0.0 if the parameter's objects were not detected at all;
                            empty if no segmentation class maps to this parameter)
    rating, rating_confidence = ResNet model for this parameter
    RankingScore = parameter_confidence * rating_confidence
                   (rating_confidence alone when parameter_confidence is empty; see ScoreBasis)

Outputs (in --out_dir):
    scores_partial.csv   one row per picture, appended as it goes (safe to stop and re-run: it resumes)
    ranked_pictures.csv  the full manifest + scores + RankInGroup / RankInPeriod
                         -> load this in the portal's "Ratings / scores file" box

Usage (run on the machine that has the models; set --image_dir to wherever the pictures are):
    python score_jsc_pictures.py --manifest JSCPictures.csv --image_dir "E:\\AI\\JSCPictures\\JSCPictures" ^
        --out_dir "E:\\AI\\JSCPictures\\scores" --limit 50          (try 50 first)
    python score_jsc_pictures.py --manifest JSCPictures.csv --image_dir "E:\\AI\\JSCPictures\\JSCPictures" ^
        --out_dir "E:\\AI\\JSCPictures\\scores"                      (then the full run)
"""

import os
import sys
import csv
import time
import argparse
import importlib
from urllib.parse import urlparse, unquote

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RESULT_COLS = ["BlobURL", "RatingName", "RatingConfidence", "ParameterConfidence",
               "RankingScore", "ScoreBasis", "Status", "DetectedObjects"]
KEYS = ["JSCName", "DomainName", "ParameterName"]


def load_manifest(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("Could not decode the manifest")
    df.columns = [str(c).strip() for c in df.columns]
    need = {"BlobURL", "ParameterName", "DomainName", "JSCName", "AuditMonth", "AuditCycle"}
    if need - set(df.columns):
        raise ValueError(f"Manifest is missing columns: {need - set(df.columns)}")
    for c in ("ParameterName", "DomainName", "JSCName"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    return df


def fname_of(url):
    return os.path.basename(unquote(urlparse(str(url)).path))


def index_images(image_dir):
    idx = {}
    for root, _d, files in os.walk(image_dir):
        for f in files:
            idx[f.lower()] = os.path.join(root, f)
    return idx


def score_picture(srv, mapped_params, path, parameter, domain, seg_conf):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    arr = np.array(image)

    objects = srv.run_segmentation(arr, conf=seg_conf)
    cands = srv.map_to_parameters(objects, domain=domain or None, topk=1000)
    pkey = srv.normalize_text(parameter)

    hit = next((c for c in cands if srv.normalize_text(c["parameter"]) == pkey), None)
    if hit is not None:
        p_conf = float(hit["score"])
    elif pkey in mapped_params:
        p_conf = 0.0          # a segmentation class maps to this parameter, but none was detected
    else:
        p_conf = None         # no segmentation class maps to this parameter

    rating, r_conf = srv.predict_rating_for_parameter(parameter, arr)

    out = {"DetectedObjects": ";".join(f"{n}:{c:.2f}" for n, c in objects[:3])}
    if r_conf is None:
        out.update(RatingName="", RatingConfidence="", ParameterConfidence="" if p_conf is None else round(p_conf, 4),
                   RankingScore="", ScoreBasis="", Status="no_resnet_model")
    elif p_conf is None:
        out.update(RatingName=rating, RatingConfidence=round(r_conf, 4), ParameterConfidence="",
                   RankingScore=round(r_conf, 4), ScoreBasis="rating_only", Status="ok")
    else:
        out.update(RatingName=rating, RatingConfidence=round(r_conf, 4), ParameterConfidence=round(p_conf, 4),
                   RankingScore=round(p_conf * r_conf, 4), ScoreBasis="param_x_rating", Status="ok")
    return out


def main(a):
    sys.path.insert(0, a.server_dir)
    print(f"Importing {a.server_module} (loads segmentation + ResNet models)...")
    srv = importlib.import_module(a.server_module)
    mapped_params = {srv.normalize_text(p) for entries in srv.OBJECT_TO_PARAMETERS.values()
                     for p, _d, _w in entries}

    df = load_manifest(a.manifest)
    if a.months:
        df = df[df["AuditMonth"].isin(a.months)]
    if a.limit:
        df = df.head(a.limit)
    print(f"{len(df)} pictures to score")

    print(f"Indexing images under {a.image_dir} ...")
    if not os.path.isdir(a.image_dir):
        raise SystemExit(f"image_dir does not exist on this machine: {a.image_dir}")
    idx = index_images(a.image_dir)
    print(f"Indexed {len(idx)} files")

    os.makedirs(a.out_dir, exist_ok=True)
    partial = os.path.join(a.out_dir, "scores_partial.csv")
    done = set()
    if os.path.exists(partial):
        prev = pd.read_csv(partial, encoding="utf-8-sig", usecols=["BlobURL", "Status"])
        # only finished rows count as done; image_not_found / error rows are retried on re-run
        done = set(prev.loc[prev["Status"].isin(["ok", "no_resnet_model"]), "BlobURL"])
        print(f"Resuming: {len(done)} pictures already scored (not-found and error rows will be retried)")
    new_file = not os.path.exists(partial)

    todo = df[~df["BlobURL"].isin(done)]
    t0, n, found = time.time(), 0, 0
    with open(partial, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_COLS)
        if new_file:
            w.writeheader()
        for _, r in todo.iterrows():
            row = {c: "" for c in RESULT_COLS}
            row["BlobURL"] = r["BlobURL"]
            path = idx.get(fname_of(r["BlobURL"]).lower())
            if path is None:
                row["Status"] = "image_not_found"
                if n >= 30 and found == 0:
                    fh.flush()
                    sample = list(idx)[:3]
                    raise SystemExit(
                        "\nStopped: the first 30 pictures were all missing from image_dir.\n"
                        f"  image_dir : {a.image_dir}  ({len(idx)} files indexed)\n"
                        f"  expected  : {fname_of(r['BlobURL'])} (and the others in the CSV)\n"
                        f"  indexed   : {sample}\n"
                        "Point --image_dir at the folder that actually holds the pictures "
                        "(on this machine), then re-run; nothing is lost.")
            else:
                found += 1
                try:
                    row.update(score_picture(srv, mapped_params, path, r["ParameterName"], r["DomainName"], a.seg_conf))
                except Exception as e:                      # keep going; the row is flagged
                    row["Status"] = f"error: {str(e)[:120]}"
            w.writerow(row)
            n += 1
            if n % 25 == 0:
                fh.flush()
            if n % 200 == 0:
                rate = n / (time.time() - t0)
                print(f"{n}/{len(todo)} scored  ({rate:.1f}/s, ~{(len(todo) - n) / rate / 60:.0f} min left)")

    res = pd.read_csv(partial, encoding="utf-8-sig").drop_duplicates("BlobURL", keep="last")
    out = df.merge(res, on="BlobURL", how="left")
    out["RankingScore"] = pd.to_numeric(out["RankingScore"], errors="coerce")
    per = ["AuditMonth", "AuditCycle"]
    out["RankInGroup"] = out.groupby(KEYS)["RankingScore"].rank(ascending=False, method="first", na_option="bottom").astype(int)
    out["RankInPeriod"] = out.groupby(KEYS + per)["RankingScore"].rank(ascending=False, method="first", na_option="bottom").astype(int)
    final = os.path.join(a.out_dir, "ranked_pictures.csv")
    out.to_csv(final, index=False, encoding="utf-8-sig")

    print("\nStatus counts:\n" + out["Status"].fillna("not scored yet").value_counts().to_string())
    print(f"\nWrote {final}\nLoad it in the portal's 'Ratings / scores file' box.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures.csv")
    p.add_argument("--image_dir", default=r"E:\AI\JSCPictures\JSCPictures",
                   help="folder to search (recursively) for the pictures; the sorted_by_jsc folder is fine")
    p.add_argument("--out_dir", default=r"E:\AI\JSCPictures\scores")
    p.add_argument("--server_module", default="server_predict_segementation_parameter_resnet_ranking",
                   help="your server file name without .py")
    p.add_argument("--server_dir", default=os.path.dirname(os.path.abspath(__file__)),
                   help="folder that contains the server file and resnet_rating.py")
    p.add_argument("--seg_conf", type=float, default=0.25)
    p.add_argument("--months", nargs="*", help="only score these AuditMonth values, e.g. Aug-26 Sep-26 Oct-26")
    p.add_argument("--limit", type=int, default=None, help="score only the first N pictures (for a test run)")
    main(p.parse_args())
