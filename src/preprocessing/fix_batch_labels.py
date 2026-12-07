import re
import pandas as pd

IN_PATH = ".local/data/processed/batch_hybrid_600_v1_combined.csv"
OUT_PATH = ".local/data/processed/batch_hybrid_600_v1_combined_FIXED.csv"

df = pd.read_csv(IN_PATH, sep=";", dtype=str).fillna("")

# strip + lower for key fields
df["target"] = df["target"].astype(str).str.strip().str.lower()
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
df["confidence"] = df["confidence"].astype(str).str.strip()
df["notes"] = df["notes"].astype(str)

# normalize common target variants
target_map = {
    "iphone ": "iphone",
    "iphone17": "iphone",
    "iphone 17": "iphone",
    "iph": "iphone",
    "ip": "iphone",
    "other ": "other",
}
df["target"] = df["target"].replace(target_map)

# normalize sentiment variants (only for iphone rows)
sent_map = {
    "pos": "positive",
    "+": "positive",
    "positive ": "positive",
    "neg": "negative",
    "-": "negative",
    "negative ": "negative",
    "neu": "neutral",
    "neutral ": "neutral",
}
df["sentiment"] = df["sentiment"].replace(sent_map)

# normalize confidence: allow "0,7" -> "0.7", "1" -> "1.0", "70%" -> "0.7"
def norm_conf(s: str) -> str:
    s = str(s).strip()
    if s == "" or s.lower() in ["nan", "none", "null"]:
        return ""
    s = s.replace(",", ".")
    # percent
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", s)
    if m:
        try:
            x = float(m.group(1)) / 100.0
            return f"{x:.3f}".rstrip("0").rstrip(".")
        except ValueError:
            return s
    # plain number
    try:
        x = float(s)
        return f"{x}".rstrip("0").rstrip(".") if "." in f"{x}" else f"{x}.0"
    except ValueError:
        return s

df["confidence"] = df["confidence"].map(norm_conf)

# Out-of-scope records do not carry a sentiment label or confidence.
mask_other = df["target"] == "other"
df.loc[mask_other, "sentiment"] = ""
df.loc[mask_other, "confidence"] = ""

# write back with ';'
df.to_csv(OUT_PATH, sep=";", index=False, encoding="utf-8")
print(f"Saved: {OUT_PATH} | rows={len(df)}")