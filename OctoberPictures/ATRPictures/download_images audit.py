import os
import pandas as pd
import requests
from urllib.parse import urlparse, quote

#EXCEL_FILE   = "photos2.xlsx"       # keep in same folder as script
#EXCEL_FILE   = "photos2_1_5.xlsx"       # keep in same folder as script
EXCEL_FILE   = r"D:\SeptemberPictures\ATR_csv.csv"       # keep in same folder as script
URL_COLUMN   = r"audit_photo1"         # exact column name from your file
OUTPUT_DIR   = r"D:\SeptemberPictures\Audit_Images"  # where to save images

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(EXCEL_FILE, encoding="cp1252")

# Drop duplicates — your file has several repeated URLs
urls = df[URL_COLUMN].dropna().drop_duplicates().tolist()
print(f"Total unique images to download: {len(urls)}")

for i, url in enumerate(urls, start=1):
    url = str(url).strip()
    try:
        parsed = urlparse(url)

        # URL-encode path to fix spaces like "Jan-2026-Cycle 2"
        encoded_path = quote(parsed.path)
        safe_url = parsed._replace(path=encoded_path).geturl()

        fname    = os.path.basename(parsed.path)
        out_path = os.path.join(OUTPUT_DIR, fname)

        # Skip already downloaded files (safe to re-run)
        if os.path.exists(out_path):
            print(f"[{i}] Skipping (exists) -> {fname}")
            continue

        resp = requests.get(safe_url, timeout=30)
        if resp.status_code == 200:
            with open(out_path, "wb") as f:
                f.write(resp.content)
            print(f"[{i}] Downloaded -> {fname}")
        else:
            print(f"[{i}] Failed (HTTP {resp.status_code}) -> {url}")

    except Exception as e:
        print(f"[{i}] Error: {e}")

print("\n✅ All done!")