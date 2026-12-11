"""
Sort already-downloaded images into folders using a manifest with columns:
    BlobURL, ParameterName, DomainName, JSCName, AuditMonth, AuditCycle

Each matched file ends up in:
    OUTPUT_DIR/<JSCName>/<DomainName>/<ParameterName>/<original filename>
or, with --by_period:
    OUTPUT_DIR/<JSCName>/<AuditMonth>_<AuditCycle>/<DomainName>/<ParameterName>/<original filename>

Matching is by filename: the basename of each BlobURL (GUID.jpg) is looked up
against every file found (recursively) under SOURCE_DIR.

Usage:
    python move_images_by_jsc_domain_parameter.py --manifest manifest.xlsx ^
        --source_dir "D:\\Junejuly2026\\10000+images\\10000+images" ^
        --output_dir "D:\\aprilpicturesegmentation\\sorted_by_jsc"

By default files are MOVED. Pass --copy to copy and keep the originals.
If the same image appears in several manifest rows (e.g. under two parameters),
it is placed in every matching folder (the first by move, the rest by copy).
"""

import os
import re
import argparse
import shutil
import pandas as pd
from urllib.parse import urlparse, unquote

REQUIRED_COLS = {"BlobURL", "ParameterName", "DomainName", "JSCName"}
OPTIONAL_COLS = {"AuditMonth", "AuditCycle"}
MAX_FOLDER_LEN = 60  # JSC names are long; keeps Windows paths under the 260 limit
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10))}


def load_manifest(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")
    return df


def safe_folder_name(value, fallback="Unknown"):
    if pd.isna(value) or not str(value).strip():
        return fallback
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value))
    name = re.sub(r"\s+", " ", name).strip(" .")      # Windows dislikes trailing dots/spaces
    name = name[:MAX_FOLDER_LEN].rstrip(" .")
    if not name:
        return fallback
    if name.lower() in RESERVED:
        name = f"_{name}"
    return name


def index_source_dir(source_dir):
    """Recursively index every file under source_dir by lowercase filename."""
    index, dupes = {}, set()
    for root, _dirs, files in os.walk(source_dir):
        for f in files:
            key = f.lower()
            if key in index:
                dupes.add(key)
            index[key] = os.path.join(root, f)
    if dupes:
        print(f"[warn] {len(dupes)} filenames appeared more than once in source_dir; "
              f"using the last one found for each")
    return index


def main(manifest_path, source_dir, output_dir, copy_mode, by_period):
    df = load_manifest(manifest_path)
    print(f"Loaded manifest: {len(df)} rows")
    print(f"JSCs: {df['JSCName'].nunique()} | Domains: {df['DomainName'].nunique()} "
          f"| Parameters: {df['ParameterName'].nunique()}")

    print(f"Indexing files under {source_dir} ...")
    file_index = index_source_dir(source_dir)
    print(f"Indexed {len(file_index)} files")
    os.makedirs(output_dir, exist_ok=True)

    has_period = OPTIONAL_COLS.issubset(df.columns)
    if by_period and not has_period:
        print("[warn] --by_period needs AuditMonth and AuditCycle columns; ignoring")
        by_period = False

    placed_at = {}   # source path -> where it was first moved (so later rows can copy from it)
    matched, skipped_existing, missing, errors = 0, 0, [], []

    for _, row in df.iterrows():
        url_filename = os.path.basename(unquote(urlparse(str(row["BlobURL"])).path))
        key = url_filename.lower()
        src_path = file_index.get(key)
        if src_path is None:
            missing.append((row["BlobURL"], url_filename))
            continue

        parts = [safe_folder_name(row["JSCName"], "Unknown_JSC")]
        if by_period:
            parts.append(f"{safe_folder_name(row['AuditMonth'], 'NA')}_"
                         f"{safe_folder_name(row['AuditCycle'], 'NA')}")
        parts += [safe_folder_name(row["DomainName"], "Unknown_Domain"),
                  safe_folder_name(row["ParameterName"], "Unknown_Parameter")]
        dest_dir = os.path.join(output_dir, *parts)
        dest_path = os.path.join(dest_dir, url_filename)

        if os.path.exists(dest_path):
            skipped_existing += 1   # already sorted on a previous run
            continue

        try:
            os.makedirs(dest_dir, exist_ok=True)
            if copy_mode:
                shutil.copy2(src_path, dest_path)
            elif src_path in placed_at:
                shutil.copy2(placed_at[src_path], dest_path)   # same image, another folder
            elif os.path.exists(src_path):
                shutil.move(src_path, dest_path)
                placed_at[src_path] = dest_path
            else:
                raise FileNotFoundError(src_path)
            matched += 1
        except Exception as e:
            errors.append((row["BlobURL"], src_path, dest_path, str(e)))

    verb = "copied" if copy_mode else "moved/copied"
    print(f"\nDone. {matched} files {verb}. {skipped_existing} already in place. "
          f"{len(missing)} not found in source_dir. {len(errors)} errors.")

    if missing:
        log = os.path.join(output_dir, "missing_source_files.csv")
        pd.DataFrame(missing, columns=["BlobURL", "ExpectedFilename"]).to_csv(log, index=False)
        print(f"Missing-file details: {log}")
    if errors:
        log = os.path.join(output_dir, "move_errors.csv")
        pd.DataFrame(errors, columns=["BlobURL", "SourcePath", "DestPath", "Error"]).to_csv(log, index=False)
        print(f"Error details: {log}")


if __name__ == "__main__":"""
Sort already-downloaded images into folders using a manifest with columns:
    BlobURL, ParameterName, DomainName, JSCName, AuditMonth, AuditCycle

Each matched file ends up in:
    OUTPUT_DIR/<JSCName>/<DomainName>/<ParameterName>/<original filename>
or, with --by_period:
    OUTPUT_DIR/<JSCName>/<AuditMonth>_<AuditCycle>/<DomainName>/<ParameterName>/<original filename>

Matching is by filename: the basename of each BlobURL (GUID.jpg) is looked up
against every file found (recursively) under SOURCE_DIR.

Usage:
    python move_images_by_jsc_domain_parameter.py --manifest manifest.xlsx ^
        --source_dir "D:\\Junejuly2026\\10000+images\\10000+images" ^
        --output_dir "D:\\aprilpicturesegmentation\\sorted_by_jsc"

By default files are MOVED. Pass --copy to copy and keep the originals.
If the same image appears in several manifest rows (e.g. under two parameters),
it is placed in every matching folder (the first by move, the rest by copy).
"""

import os
import re
import argparse
import shutil
import pandas as pd
from urllib.parse import urlparse, unquote

REQUIRED_COLS = {"BlobURL", "ParameterName", "DomainName", "JSCName"}
OPTIONAL_COLS = {"AuditMonth", "AuditCycle"}
MAX_FOLDER_LEN = 60  # JSC names are long; keeps Windows paths under the 260 limit
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10))}


def load_manifest(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):   # CSV exports are often Windows-1252
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
                print(f"Read manifest with encoding: {enc}")
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("Could not decode the manifest CSV with utf-8, cp1252 or latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")
    return df


def safe_folder_name(value, fallback="Unknown"):
    if pd.isna(value) or not str(value).strip():
        return fallback
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value))
    name = re.sub(r"\s+", " ", name).strip(" .")      # Windows dislikes trailing dots/spaces
    name = name[:MAX_FOLDER_LEN].rstrip(" .")
    if not name:
        return fallback
    if name.lower() in RESERVED:
        name = f"_{name}"
    return name


def index_source_dir(source_dir):
    """Recursively index every file under source_dir by lowercase filename."""
    index, dupes = {}, set()
    for root, _dirs, files in os.walk(source_dir):
        for f in files:
            key = f.lower()
            if key in index:
                dupes.add(key)
            index[key] = os.path.join(root, f)
    if dupes:
        print(f"[warn] {len(dupes)} filenames appeared more than once in source_dir; "
              f"using the last one found for each")
    return index


def main(manifest_path, source_dir, output_dir, copy_mode, by_period):
    df = load_manifest(manifest_path)
    print(f"Loaded manifest: {len(df)} rows")
    print(f"JSCs: {df['JSCName'].nunique()} | Domains: {df['DomainName'].nunique()} "
          f"| Parameters: {df['ParameterName'].nunique()}")

    print(f"Indexing files under {source_dir} ...")
    file_index = index_source_dir(source_dir)
    print(f"Indexed {len(file_index)} files")
    os.makedirs(output_dir, exist_ok=True)

    has_period = OPTIONAL_COLS.issubset(df.columns)
    if by_period and not has_period:
        print("[warn] --by_period needs AuditMonth and AuditCycle columns; ignoring")
        by_period = False

    placed_at = {}   # source path -> where it was first moved (so later rows can copy from it)
    matched, skipped_existing, missing, errors = 0, 0, [], []

    for _, row in df.iterrows():
        url_filename = os.path.basename(unquote(urlparse(str(row["BlobURL"])).path))
        key = url_filename.lower()
        src_path = file_index.get(key)
        if src_path is None:
            missing.append((row["BlobURL"], url_filename))
            continue

        parts = [safe_folder_name(row["JSCName"], "Unknown_JSC")]
        if by_period:
            parts.append(f"{safe_folder_name(row['AuditMonth'], 'NA')}_"
                         f"{safe_folder_name(row['AuditCycle'], 'NA')}")
        parts += [safe_folder_name(row["DomainName"], "Unknown_Domain"),
                  safe_folder_name(row["ParameterName"], "Unknown_Parameter")]
        dest_dir = os.path.join(output_dir, *parts)
        dest_path = os.path.join(dest_dir, url_filename)

        if os.path.exists(dest_path):
            skipped_existing += 1   # already sorted on a previous run
            continue

        try:
            os.makedirs(dest_dir, exist_ok=True)
            if copy_mode:
                shutil.copy2(src_path, dest_path)
            elif src_path in placed_at:
                shutil.copy2(placed_at[src_path], dest_path)   # same image, another folder
            elif os.path.exists(src_path):
                shutil.move(src_path, dest_path)
                placed_at[src_path] = dest_path
            else:
                raise FileNotFoundError(src_path)
            matched += 1
        except Exception as e:
            errors.append((row["BlobURL"], src_path, dest_path, str(e)))

    verb = "copied" if copy_mode else "moved/copied"
    print(f"\nDone. {matched} files {verb}. {skipped_existing} already in place. "
          f"{len(missing)} not found in source_dir. {len(errors)} errors.")

    if missing:
        log = os.path.join(output_dir, "missing_source_files.csv")
        pd.DataFrame(missing, columns=["BlobURL", "ExpectedFilename"]).to_csv(log, index=False)
        print(f"Missing-file details: {log}")
    if errors:
        log = os.path.join(output_dir, "move_errors.csv")
        pd.DataFrame(errors, columns=["BlobURL", "SourcePath", "DestPath", "Error"]).to_csv(log, index=False)
        print(f"Error details: {log}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures.csv",
                   help="Path to .csv or .xlsx manifest")
    p.add_argument("--source_dir", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures")
    p.add_argument("--output_dir", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures\sorted_by_jsc")
    p.add_argument("--copy", action="store_true",
                   help="copy instead of move (leaves originals in source_dir)")
    p.add_argument("--by_period", action="store_true",
                   help="add an <AuditMonth>_<AuditCycle> level under each JSC")
    a = p.parse_args()
    main(a.manifest, a.source_dir, a.output_dir, a.copy, a.by_period)
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures.csv",
                   help="Path to .csv or .xlsx manifest")
    p.add_argument("--source_dir", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures")
    p.add_argument("--output_dir", default=r"D:\aprilpicturesegmentation\JSCPictures\JSCPictures\sorted_by_jsc")
    p.add_argument("--copy", action="store_true",
                   help="copy instead of move (leaves originals in source_dir)")
    p.add_argument("--by_period", action="store_true",
                   help="add an <AuditMonth>_<AuditCycle> level under each JSC")
    a = p.parse_args()
    main(a.manifest, a.source_dir, a.output_dir, a.copy, a.by_period)