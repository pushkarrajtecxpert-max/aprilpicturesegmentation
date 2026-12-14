"""
Match images already downloaded on disk against a manifest with columns:
    FileCode, GroupName, ParameterName, RatingName, ImageUrl

and MOVE each matched file into:
    OUTPUT_DIR/<GroupName>/<ParameterName>/<RatingName>/<FileCode><ext>

Matching is done by filename: the basename of each ImageUrl (the GUID.jpg
part) is looked up against every file found (recursively) under SOURCE_DIR.

Usage:
    python move_images_by_parameter_rating.py --manifest manifest.xlsx --source_dir "D:\\Junejuly2026\\10000+images\\10000+images" --output_dir "D:\\aprilpicturesegmentation\\sorted_by_parameter_rating"

By default this MOVES files (removes them from source_dir). Pass --copy to
copy instead and leave the originals in place.
"""
import chardet

def load_manifest(manifest_path):
    with open(manifest_path, "rb") as f:
        raw = f.read()
    encoding = chardet.detect(raw)["encoding"] or "utf-8"
    df = pd.read_csv(manifest_path, sep=None, engine="python", encoding=encoding)
    return df


import os
import argparse
import shutil
import pandas as pd
from urllib.parse import urlparse

REQUIRED_COLS = {"FileCode", "GroupName", "ParameterName", "RatingName", "ImageUrl"}


def load_manifest(manifest_path):
    ext = os.path.splitext(manifest_path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(manifest_path)
    else:
        df = pd.read_csv(manifest_path, sep=None, engine="python")

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")
    return df


def safe_folder_name(name):
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, "_")
    return name.strip()


def index_source_dir(source_dir):
    """Recursively index every file under source_dir by lowercase filename."""
    index = {}
    dupes = set()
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


def main(manifest_path, source_dir, output_dir, copy_mode):
    df = load_manifest(manifest_path)
    print(f"Loaded manifest: {len(df)} rows")
    print("Domains (GroupName) found:", sorted(df["GroupName"].dropna().unique()))
    print("Parameters found:", sorted(df["ParameterName"].dropna().unique()))
    print("Ratings found:", sorted(df["RatingName"].dropna().unique()))

    print(f"Indexing files under {source_dir} ...")
    file_index = index_source_dir(source_dir)
    print(f"Indexed {len(file_index)} files")

    os.makedirs(output_dir, exist_ok=True)

    matched, missing, errors = 0, [], []
    action = shutil.copy2 if copy_mode else shutil.move

    for _, row in df.iterrows():
        url_filename = os.path.basename(urlparse(str(row["ImageUrl"])).path)
        src_path = file_index.get(url_filename.lower())

        if src_path is None:
            missing.append((row["FileCode"], row["ImageUrl"], url_filename))
            continue

        domain_folder = safe_folder_name(str(row["GroupName"]))
        param_folder = safe_folder_name(str(row["ParameterName"]))
        rating_folder = safe_folder_name(str(row["RatingName"]))
        dest_dir = os.path.join(output_dir, domain_folder, param_folder, rating_folder)
        os.makedirs(dest_dir, exist_ok=True)

        ext = os.path.splitext(url_filename)[1] or ".jpg"
        dest_path = os.path.join(dest_dir, f"{row['FileCode']}{ext}")

        if os.path.exists(dest_path):
            matched += 1  # already sorted from a previous run
            continue

        try:
            action(src_path, dest_path)
            matched += 1
        except Exception as e:
            errors.append((row["FileCode"], src_path, dest_path, str(e)))

    verb = "copied" if copy_mode else "moved"
    print(f"\nDone. {matched} files {verb}. {len(missing)} not found in source_dir. {len(errors)} errors.")

    if missing:
        missing_log = os.path.join(output_dir, "missing_source_files.csv")
        pd.DataFrame(missing, columns=["FileCode", "ImageUrl", "ExpectedFilename"]).to_csv(missing_log, index=False)
        print(f"Missing-file details written to: {missing_log}")

    if errors:
        error_log = os.path.join(output_dir, "move_errors.csv")
        pd.DataFrame(errors, columns=["FileCode", "SourcePath", "DestPath", "Error"]).to_csv(error_log, index=False)
        print(f"Error details written to: {error_log}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=r"D:\SeptemberPictures\dataset_export (1)_csv.xlsx",
                         help="Path to .csv or .xlsx manifest")
    parser.add_argument("--source_dir", default=r"D:\SeptemberPictures\dataset_export (1)")
    parser.add_argument("--output_dir", default=r"D:\SeptemberPictures\sorted_by_parameter_rating_domain")
    parser.add_argument("--copy", action="store_true",
                         help="copy instead of move (leaves originals in source_dir)")
    args = parser.parse_args()

    main(args.manifest, args.source_dir, args.output_dir, args.copy)