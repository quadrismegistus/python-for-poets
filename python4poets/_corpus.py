"""Downloading and loading corpora."""

import os
import shutil
import unicodedata
import urllib.parse
import warnings
import zipfile
from importlib.resources import files

import pandas as pd

from ._net import urlopen

DATA_FOLDER = "p4p_data"

SOTU_METADATA_URL = "https://www.dropbox.com/s/6gyueael6smbxyg/sotu_metadata.zip?dl=1"
SOTU_TXT_URL = "https://www.dropbox.com/s/w73qio0thhfzdpx/sotu_txt.zip?dl=1"
SOTU_PARTIES_URL = (
    "https://docs.google.com/spreadsheets/d/e/2PACX-1vSdeAmHi47hihQ1JxK3SmoBBVH7sOCK7qcBioALss9T2EeOFV57"
    "Gi0tI7qmX0_RS_AAdZtkKmi0cxyI/pub?gid=0&single=true&output=csv"
)

NOVEL450_METADATA_URL = (
    "https://www.dropbox.com/scl/fi/hgb3vm357s3zjmsxgi62h/txtlab_metadata.zip"
    "?rlkey=0zimp348e24qwlqjvxrt9u33z&st=74dmierx&dl=1"
)
NOVEL450_TXT_URL = (
    "https://www.dropbox.com/scl/fi/mapo8e2grwpszct9503xn/txtlab_txt.zip"
    "?rlkey=7wmn97nvm0zzsm4bzaihul3zs&st=98zmx6sg&dl=1"
)

# Made by scripts/prepare_hansard.py (the hansard_sample.parquet it writes).
HANSARD_SAMPLE_URL = (
    "https://www.dropbox.com/scl/fi/lu40ytfnbmmeiwozlixpv/hansard_sample.parquet"
    "?rlkey=jlf1lwsjjcnpklu5tkw5povs9&dl=1"
)


def download(url, folder=DATA_FOLDER, filename=None):
    """
    Download a file into `folder`, unless it's already there. Zip files are unzipped.

    Returns the path to the downloaded file.

    Example:
        >>> p4p.download("https://example.com/corpus.zip", folder="my_corpus")
        'my_corpus/corpus.zip'
    """
    if filename is None:
        filename = os.path.basename(urllib.parse.urlparse(url).path)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)

    # A file left by an earlier, broken download: throw it away and try again.
    if os.path.exists(path) and not _looks_complete(path):
        os.remove(path)

    if not os.path.exists(path):
        print(f"Downloading {filename} ...")
        # Download to a temporary name first, so a half-finished download
        # isn't mistaken for a finished one next time.
        with urlopen(url) as response, open(path + ".part", "wb") as f:
            shutil.copyfileobj(response, f)
        if not _looks_complete(path + ".part", filename):
            os.remove(path + ".part")
            raise RuntimeError(
                f"Downloading {filename} gave a web page (or a damaged file) instead of the file. "
                f"The link may be broken, or the file moved or deleted: {url}"
            )
        os.replace(path + ".part", path)

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX")]
            if not all(os.path.exists(os.path.join(folder, n)) for n in names):
                zf.extractall(folder, members=names)

    return path


def _download_zip(url, folder, filename, holds):
    # Download a zip, unless what it `holds` (a file, or a folder of .txt files)
    # is already in `folder` without it: corpora can be handed out unzipped, for
    # use with no internet. If the zip is there too, download() won't fetch it
    # again, but will finish any unzipping that was interrupted.
    unzipped = os.path.join(folder, holds)
    if not os.path.exists(os.path.join(folder, filename)):
        if os.path.isfile(unzipped) or (os.path.isdir(unzipped) and _list_txt_files(unzipped)):
            return
    download(url, folder, filename)


def _looks_complete(path, filename=None):
    # Is this the kind of file its name says? Sharing sites answer a broken
    # link with a web page, which would otherwise be saved under the file's name.
    filename = (filename or path).lower()
    with open(path, "rb") as f:
        start = f.read(512)
    if not start:
        return False
    if filename.endswith(".zip"):
        return zipfile.is_zipfile(path)
    if filename.endswith(".parquet"):
        if os.path.getsize(path) < 8:
            return False
        with open(path, "rb") as f:
            f.seek(-4, os.SEEK_END)
            return start[:4] == b"PAR1" and f.read(4) == b"PAR1"
    if not filename.endswith((".html", ".htm")):
        return not start.lstrip().lower().startswith((b"<!doctype html", b"<html"))
    return True


def load_corpus(metadata_csv, txt_folder, id_col="id", text_col="txt"):
    """
    Load a corpus: a spreadsheet of metadata plus one .txt file per row.

    Reads `metadata_csv` and, for each row, the file `{txt_folder}/{id}.txt`,
    putting its text in a new column (`text_col`, default "txt").

    Returns a pandas DataFrame.

    Example:
        >>> df = p4p.load_corpus("metadata.csv", "txt")
    """
    df = pd.read_csv(metadata_csv)
    files = _list_txt_files(txt_folder)
    texts = []
    missing = []
    for doc_id in df[id_col]:
        path = files.get(unicodedata.normalize("NFC", str(doc_id)))
        if path is None:
            missing.append(doc_id)
            texts.append("")
            continue
        with open(path, encoding="utf-8-sig", errors="replace") as f:  # -sig: drop the invisible mark Notepad may put first
            texts.append(f.read())
    if missing:
        warnings.warn(
            f"{len(missing)} of {len(df)} rows have no text file in {txt_folder!r} "
            f"(e.g. {missing[0]!r}); their text is left empty.",
            stacklevel=2,
        )
    df[text_col] = texts
    return df


def _list_txt_files(txt_folder):
    # Map each file's id (filename minus .txt) to its path. Filenames are
    # normalized because zips made on a Mac store accented letters
    # ("ä") in a different Unicode form from spreadsheets.
    files = {}
    for filename in os.listdir(txt_folder):
        if filename.endswith(".txt"):
            doc_id = unicodedata.normalize("NFC", filename[: -len(".txt")])
            files[doc_id] = os.path.join(txt_folder, filename)
    return files


def load_sotu(folder=os.path.join(DATA_FOLDER, "sotu")):
    """
    Load the U.S. State of the Union corpus (1790–2018), with each speaker's party.

    Columns: id, author, title, year, president, party, txt.
    Downloads the corpus the first time; later calls reuse the files.

    Source: Project Gutenberg's volumes for each president (ebooks 5010-5049),
    for 207 of the 228 speeches. The other 21 (Hoover 1932, Bush 1989, Clinton
    1993, and all from 2001 on) are official speeches, transcriber not recorded.
    Washington gave two addresses in 1790; this has the first, of 8 January.

    Example:
        >>> df = p4p.load_sotu()
        >>> df["party"].value_counts()
    """
    _download_zip(SOTU_METADATA_URL, folder, "sotu_metadata.zip", holds="metadata.csv")
    _download_zip(SOTU_TXT_URL, folder, "sotu_txt.zip", holds="txt")
    download(SOTU_PARTIES_URL, folder, "parties.csv")

    df = load_corpus(os.path.join(folder, "metadata.csv"), os.path.join(folder, "txt"))
    # Washington's speech is an empty file in the zip, so it comes with the package.
    empty = (df["id"] == "Washington_1790") & (df["txt"].str.strip() == "")
    df.loc[empty, "txt"] = washington_1790()
    parties = pd.read_csv(os.path.join(folder, "parties.csv"), keep_default_na=False)
    parties.columns = ["year", "president", "party"]

    # Match each speech to its speaker's party by surname, using the nearest
    # year on or before the speech (or else the first year after it, for a
    # president's first speech in the year he took office). Matching on year
    # alone gets handover years wrong: Truman's 1953 speech is not Eisenhower's.
    surnames = parties["president"].str.split().str[-1]
    presidents, party_names = [], []
    for author, year in zip(df["author"], df["year"]):
        rows = parties[surnames == author]
        before = rows[rows["year"] <= year]
        after = rows[rows["year"] > year]
        if len(before):
            match = before.sort_values("year").iloc[-1]
        elif len(after):
            match = after.sort_values("year").iloc[0]
        else:
            presidents.append("")
            party_names.append("")
            continue
        presidents.append(match["president"])
        party_names.append(match["party"].strip())
    df.insert(df.columns.get_loc("year") + 1, "president", presidents)
    df.insert(df.columns.get_loc("president") + 1, "party", party_names)

    return df.sort_values("year").reset_index(drop=True)


def washington_1790():
    # From https://www.gutenberg.org/ebooks/5010
    return files("python4poets").joinpath("texts", "Washington_1790.txt").read_text(encoding="utf-8")


def load_novel450(folder=os.path.join(DATA_FOLDER, "novel450")):
    """
    Load the txtLAB Novel450 corpus: 450 novels in English, French and German (1771–1932).

    Columns: id, id_orig, author, title, year, language, date, gender, person,
    length, txt. Downloads the corpus the first time; later calls reuse the files.

    Caution: our copy has no text for 40 of the novels (31 German, 9 French, all
    with accented letters in their names); their `txt` is empty.

    Source: Andrew Piper, "txtlab Multilingual Novels" (figshare, 2016, CC-BY 4.0,
    https://doi.org/10.6084/m9.figshare.2062002.v3). See https://txtlab.org/novel450/

    Example:
        >>> df = p4p.load_novel450()
        >>> df["language"].value_counts()
    """
    _download_zip(NOVEL450_METADATA_URL, folder, "txtlab_metadata.zip", holds="metadata.csv")
    _download_zip(NOVEL450_TXT_URL, folder, "txtlab_txt.zip", holds="txt")
    df = load_corpus(os.path.join(folder, "metadata.csv"), os.path.join(folder, "txt"))
    return df.sort_values("year").reset_index(drop=True)


def load_hansard(folder=os.path.join(DATA_FOLDER, "hansard")):
    """
    Load a sample of ~96,000 House of Commons speeches (1979–2021).

    Each year has 1,000 Conservative and 1,000 Labour speeches; the other
    parties are sampled at the same rate, so they keep their real share.
    Only speeches of 50–1000 words by MPs with a party are included.

    Columns:
        date, year, decade            when the speech was given
        speaker, mnis_id, gender      who gave it (mnis_id: Parliament's ID for the MP)
        party, party_main             party as recorded; and grouped into Conservative,
                                      Labour, Liberal Democrat, SNP, Other
        side                          "government" or "opposition" on that date
        frontbench, post              whether the MP held a ministerial or shadow post
                                      that day, and which
        constituency
        major_heading, minor_heading  the debate's topic headings
        word_count                    the speech's length in words
        id, txt                       the speech's ID in Hansard, and the speech

    Caution: opposition (shadow) posts are under-recorded before about 2000,
    so `frontbench` is reliable for the government side throughout, but for
    the opposition only from around then.

    Sources: Evan Odell, "Hansard Speeches 1979–2021: Version 3.1.0" (Zenodo, 2021,
    CC-BY 4.0, https://doi.org/10.5281/zenodo.4843485), built on mySociety's parlparse;
    gender and posts from the UK Parliament Members API (members-api.parliament.uk).

    Downloads the file (~60 MB) the first time; later calls reuse it.

    Example:
        >>> df = p4p.load_hansard()
        >>> df.groupby("year")["gender"].value_counts(normalize=True)
    """
    path = download(HANSARD_SAMPLE_URL, folder, "hansard_sample.parquet")
    df = pd.read_parquet(path)
    # Older Hansard markup leaves line breaks and tabs around some headings.
    for col in ["major_heading", "minor_heading"]:
        if col in df.columns:
            df[col] = df[col].str.strip()
    # The ids are long and unreadable; put them at the end, next to the text,
    # so tables (and p4p.kwic) start with the date and speaker.
    if "id" in df.columns:
        df = df[[c for c in df.columns if c not in ("id", "txt")] + ["id", "txt"]]
    return df
