import os, shutil, pandas as pd

csv = r"AIVerification_Mismatches_20261026.csv"
src = r"E:\AI\OctoberPictures\PictureMismatches"
dst = r"E:\AI\OctoberPictures\ToAnnotate"

df = pd.read_csv(csv)
df["file"] = df.ImageUrl.str.rsplit("/", n=1).str[-1]

# index local files (handles subfolders)
local = {}
for root, _, files in os.walk(src):
    for f in files:
        local[f.lower()] = os.path.join(root, f)

def tier(r):
    fallback = (r.PredictedParameter == "Signage Visibility"
                and 55 <= r.ParameterConfidence <= 58)
    if fallback:
        return "1_fallback"
    if r.ParameterConfidence >= 70:
        return "2_confident_review"
    return "3_lowconf"

df["tier"] = df.apply(tier, axis=1)
missing = 0
for r in df.itertuples():
    p = local.get(r.file.lower())
    if not p:
        missing += 1
        continue
    cls = r.ActualParameter.replace("/", "-").replace(" ", "_")
    out = os.path.join(dst, r.tier, cls)
    os.makedirs(out, exist_ok=True)
    shutil.copy2(p, os.path.join(out, r.file))

df.to_csv(os.path.join(dst, "triage_manifest.csv"), index=False)
print("missing locally:", missing, "of", len(df))
print(df.tier.value_counts())