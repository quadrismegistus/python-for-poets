"""
Rebuild txtlab_txt.zip, the novels that p4p.load_novel450() downloads.

Source: Andrew Piper, "txtlab Multilingual Novels" (figshare, 2016, CC-BY 4.0,
https://doi.org/10.6084/m9.figshare.2062002.v3). figshare's own record of the
dataset leaves the licence blank; the DOI registry's record gives it. This
script saves both next to the zip.

Our first copy lacked the 40 novels with accented letters in their names. The
original zip stores those names in a way that some unzipping programs misread;
here they are written so that Mac, Windows and Linux agree.

Run from the repo's folder:

    python scripts/prepare_novel450.py

It writes data/raw/novel450/txtlab_txt.zip, and changes nothing online.
"""

import hashlib
import json
import os
import unicodedata
import zipfile

import pandas as pd

from python4poets._corpus import NOVEL450_METADATA_URL, download
from python4poets._net import urlopen

FOLDER = os.path.join("data", "raw", "novel450")
FIGSHARE_RECORD_URL = "https://api.figshare.com/v2/articles/2062002"
DOI_RECORD_URL = "https://api.datacite.org/dois/10.6084/m9.figshare.2062002.v3"

# The file for Senancour's Obermann is named 1840 (as in the metadata's "year"),
# but its id in the metadata says 1804, when the novel first came out.
RENAME = {
    "FR_1840_Senancour,EtiennePivertDe_Obermann_Novel": "FR_1804_Senancour,EtiennePivertDe_Obermann_Novel",
}
# In the original zip, but not in the metadata.
LEAVE_OUT = {"FR_1824_Balzac,HonoreDe_AnnetteEtLeCriminel_Novel"}


def save_record(url, filename):
    with urlopen(url) as response:
        record = json.load(response)
    with open(os.path.join(FOLDER, filename), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return record


def original_name(info):
    # The names are UTF-8, but the zip doesn't say so, so Python reads them as cp437.
    name = info.filename if info.flag_bits & 0x800 else info.filename.encode("cp437").decode("utf-8")
    return unicodedata.normalize("NFC", os.path.basename(name))


def main():
    os.makedirs(FOLDER, exist_ok=True)
    save_record(DOI_RECORD_URL, "datacite_record.json")
    file_info = save_record(FIGSHARE_RECORD_URL, "figshare_record.json")["files"][0]

    original = os.path.join(FOLDER, "original.zip")
    if not os.path.exists(original):
        print("Downloading the original (106 MB) ...")
        with urlopen(file_info["download_url"]) as response, open(original, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
    with open(original, "rb") as f:
        if hashlib.md5(f.read()).hexdigest() != file_info["computed_md5"]:
            raise SystemExit(f"{original} is damaged: delete it and run this again.")

    download(NOVEL450_METADATA_URL, FOLDER, "txtlab_metadata.zip")
    metadata = pd.read_csv(os.path.join(FOLDER, "metadata.csv"))
    ids = {unicodedata.normalize("NFC", i) for i in metadata["id"]}

    texts = {}
    with zipfile.ZipFile(original) as zf:
        for info in zf.infolist():
            if info.filename.startswith("__MACOSX") or not info.filename.endswith(".txt"):
                continue
            doc_id = original_name(info)[: -len(".txt")]
            if doc_id not in LEAVE_OUT:
                texts[RENAME.get(doc_id, doc_id)] = zf.read(info)
    if set(texts) != ids:
        raise SystemExit(f"Texts and metadata don't match: {sorted(set(texts) ^ ids)}")

    path = os.path.join(FOLDER, "txtlab_txt.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for doc_id in sorted(texts):
            # A fixed date, so that the same texts always make the same zip.
            # Python marks names with accents as UTF-8.
            info = zipfile.ZipInfo(f"txt/{doc_id}.txt", date_time=(2016, 1, 28, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, texts[doc_id])
    print(f"Wrote {path}: {len(texts)} novels, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
