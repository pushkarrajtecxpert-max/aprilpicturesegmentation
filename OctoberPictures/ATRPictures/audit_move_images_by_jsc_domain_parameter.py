"""
Sort already-downloaded images into folders using a manifest (.csv/.xlsx) with:
    JSCName, DomainName, ParameterName   (required)
    AuditMonth, AuditCycle               (optional, for --by_period)
    audit_photo1..3, atr_photo1..3, BlobURL   (any of these that exist are used)

Each matched file ends up in:
    OUTPUT_DIR/<JSCName>/<DomainName>/<ParameterName>/<filename>
or, with --by_period:
    OUTPUT_DIR/<JSCName>/<AuditMonth>_<AuditCycle>/<DomainName>/<ParameterName>/<filename>

Matching is by filename: the basename of each URL/path in the image columns is
looked up against every file found (recursively) under SOURCE_DIR.

Files are MOVED by default; pass --copy to keep originals. If one image belongs
to several folders, the first is a move and the rest are copies.
Use --dry_run to see what would happen without touching any files.
"""

import os
import re
import argparse
import shutil
import pandas as pd
from urllib.parse import urlparse, unquote

REQUIRED_COLS = ["JSCName", "DomainName", "ParameterName"]
IMAGE_COLS = ["audit_photo1", "audit_photo2", "audit_photo3",
              "atr_photo1", "atr_photo2", "atr_photo3", "BlobURL"]
PERIOD_COLS = ["AuditMonth", "AuditCycle"]
MAX_FOLDER_LEN = 60  # keeps Windows paths under the 260-char limit
RESERVED = {"con", "prn", "aux", "nul",
            *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10))}


def load_manifest(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
                print(f"Read manifest with encoding: {enc}")
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("Could not decode the manifest CSV")

    # normalise header whitespace and match column names case-insensitively
    df.columns = [str(c).strip() for c in df.columns]
    lookup = {c.lower(): c for c in df.columns}
    rename = {}
    for want in REQUIRED_COLS + IMAGE_COLS + PERIOD_COLS:
        if want.lower() in lookup:
            rename[lookup[want.lower()]] = want
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}\n"
                         f"Columns found: {list(df.columns)}")
    image_cols = [c for c in IMAGE_COLS if c in df.columns]
    if not image_cols:
        raise ValueError(f"No image columns found. Expected any of {IMAGE_COLS}\n"
                         f"Columns found: {list(df.columns)}")
    return df, image_cols


def safe_folder_name(value, fallback="Unknown"):
    if pd.isna(value) or not str(value).strip():
        return fallback
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value))
    name = re.sub(r"\s+", " ", name).strip(" .")
    name = name[:MAX_FOLDER_LEN].rstrip(" .")
    if not name:
        return fallback
    if name.lower() in RESERVED:
        name = f"_{name}"
    return name


def filename_from_value(value):
    """URL or plain path -> bare filename (query string and %-encoding removed)."""
    s = str(value).strip()
    path = urlparse(s).path if "://" in s else s
    return os.path.basename(unquote(path).replace("\\", "/"))


def index_source_dir(source_dir, skip_dir):
    """Index every file under source_dir by lowercase name (and by stem as fallback)."""
    by_name, by_stem, dupes = {}, {}, 0
    skip_dir = os.path.abspath(skip_dir)
    for root, dirs, files in os.walk(source_dir):
        # don't index the output folder if it lives inside the source folder
        dirs[:] = [d for d in dirs if os.path.abspath(os.path.join(root, d)) != skip_dir]
        for f in files:
            key = f.lower()
            if key in by_name:
                dupes += 1
            by_name[key] = os.path.join(root, f)
            by_stem[os.path.splitext(key)[0]] = os.path.join(root, f)
    if dupes:
        print(f"[warn] {dupes} duplicate filenames in source_dir; last one found is used")
    return by_name, by_stem


def main(manifest_path, source_dir, output_dir, copy_mode, by_period, dry_run):
    df, image_cols = load_manifest(manifest_path)
    print(f"Loaded manifest: {len(df)} rows")
    print(f"JSCs: {df['JSCName'].nunique()} | Domains: {df['DomainName'].nunique()} "
          f"| Parameters: {df['ParameterName'].nunique()}")
    print(f"Image columns used: {image_cols}")

    if by_period and not all(c in df.columns for c in PERIOD_COLS):
        print("[warn] --by_period needs AuditMonth and AuditCycle columns; ignoring")
        by_period = False

    print(f"Indexing files under {source_dir} ...")
    by_name, by_stem = index_source_dir(source_dir, output_dir)
    print(f"Indexed {len(by_name)} files")
    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)

    placed_at = {}                      # source path -> first destination (for later copies)
    per_col = {c: 0 for c in image_cols}
    done = skipped = 0
    missing, errors = [], []

    for _, row in df.iterrows():
        parts = [safe_folder_name(row["JSCName"], "Unknown_JSC")]
        if by_period:
            parts.append(f"{safe_folder_name(row['AuditMonth'], 'NA')}_"
                         f"{safe_folder_name(row['AuditCycle'], 'NA')}")
        parts += [safe_folder_name(row["DomainName"], "Unknown_Domain"),
                  safe_folder_name(row["ParameterName"], "Unknown_Parameter")]
        dest_dir = os.path.join(output_dir, *parts)

        for col in image_cols:
            val = row[col]
            if pd.isna(val) or not str(val).strip():
                continue
            fname = filename_from_value(val)
            if not fname:
                continue

            src = by_name.get(fname.lower()) or by_stem.get(os.path.splitext(fname.lower())[0])
            if src is None:
                missing.append((col, val, fname))
                continue

            dest = os.path.join(dest_dir, os.path.basename(src))
            if os.path.exists(dest):
                skipped += 1
                continue

            per_col[col] += 1
            done += 1
            if dry_run:
                continue
            try:
                os.makedirs(dest_dir, exist_ok=True)
                if copy_mode:
                    shutil.copy2(src, dest)
                elif src in placed_at:
                    shutil.copy2(placed_at[src], dest)
                elif os.path.exists(src):
                    shutil.move(src, dest)
                    placed_at[src] = dest
                else:
                    raise FileNotFoundError(src)
            except Exception as e:
                errors.append((col, val, src, dest, str(e)))
                done -= 1
                per_col[col] -= 1

    action = "would be placed" if dry_run else ("copied" if copy_mode else "moved/copied")
    print(f"\nDone. {done} files {action}. {skipped} already in place. "
          f"{len(missing)} not found in source_dir. {len(errors)} errors.")
    print("Matched per column:", per_col)

    # when nothing matched, show why
    if done + skipped == 0 and missing:
        print("\n[diagnostic] Nothing matched. Compare these:")
        print("  Names the manifest expects:")
        for _, _, f in missing[:5]:
            print("   ", f)
        print("  Names actually in source_dir:")
        for f in list(by_name)[:5]:
            print("   ", f)

    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)
    if missing and not dry_run:
        log = os.path.join(output_dir, "missing_source_files.csv")
        pd.DataFrame(missing, columns=["Column", "Value", "ExpectedFilename"]).to_csv(log, index=False)
        print(f"Missing-file details: {log}")
    if errors and not dry_run:
        log = os.path.join(output_dir, "move_errors.csv")
        pd.DataFrame(errors, columns=["Column", "Value", "SourcePath", "DestPath", "Error"]).to_csv(log, index=False)
        print(f"Error details: {log}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=r"D:\SeptemberPictures\ATR_csv.csv",
                   help="Path to .csv or .xlsx manifest")
    p.add_argument("--source_dir", default=r"D:\SeptemberPictures\Audit_Images")
    p.add_argument("--output_dir", default=r"D:\SeptemberPictures\Audit_Images\sorted_by_jsc")
    p.add_argument("--copy", action="store_true",
                   help="copy instead of move (leaves originals in source_dir)")
    p.add_argument("--by_period", action="store_true",
                   help="add an <AuditMonth>_<AuditCycle> level under each JSC")
    p.add_argument("--dry_run", action="store_true",
                   help="report what would happen without moving or copying anything")
    a = p.parse_args()
    main(a.manifest, a.source_dir, a.output_dir, a.copy, a.by_period, a.dry_run)