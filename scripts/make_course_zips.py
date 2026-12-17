"""
Build the two zips that students download: a ready project folder, and the novels.

    python scripts/make_course_zips.py

writes, in data/raw/course/:

    python-for-poets.zip          the scripts in course/, the API card, and Hansard
    python-for-poets-novels.zip   the txtLAB novels, as a folder to put in p4p_data

The State of the Union speeches are left out until we know where our copy came
from. To add them, with their script, put the source in SOTU_CREDIT below and run
it again with --with-sotu.

Needs data/raw/novel450/ (made by scripts/prepare_novel450.py). Nothing is
uploaded.
"""

import argparse
import os
import zipfile

import python4poets as p4p

OUT = os.path.join("data", "raw", "course")
CACHE = os.path.join(OUT, "downloads")
NOVELS = os.path.join("data", "raw", "novel450")
TOP = "python-for-poets"

HANSARD_CREDIT = """Hansard sample (p4p_data/hansard): about 96,000 speeches made in the House of Commons, 1979-2021.
- Speeches: Evan Odell, "Hansard Speeches 1979-2021: Version 3.1.0" (Zenodo, 2021), https://doi.org/10.5281/zenodo.4843485, built on mySociety's parlparse. Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- MPs' gender and posts: UK Parliament Members API, https://members-api.parliament.uk
- Contains Parliamentary information licensed under the Open Parliament Licence v3.0. https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/
- What we changed: this is a sample, not the whole record. It has only speeches of 50 to 1,000 words by MPs with a recorded party. For each year there are 1,000 Conservative and 1,000 Labour speeches, chosen at random, and other parties' speeches at the same rate. We added the gender, post and grouping columns."""

NOVELS_CREDIT = """- Source: Andrew Piper, "txtlab Multilingual Novels" (figshare, 2016), https://doi.org/10.6084/m9.figshare.2062002.v3. See also https://txtlab.org/novel450/
- Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"""

METADATA_CREDIT = f"""Spreadsheet of 450 novels (p4p_data/novels_metadata.csv): English, French and German, 1771-1932.
{NOVELS_CREDIT}
- What we changed: nothing in the spreadsheet except its file name."""

# Where did our copy of the speeches come from? Fill this in before using --with-sotu.
SOTU_CREDIT = ""

NOVELS_README = f"""450 NOVELS IN ENGLISH, FRENCH AND GERMAN, 1771-1932

Move this whole folder, "novel450", into the p4p_data folder of your python-for-poets folder. Then, in Python:

    import python4poets as p4p
    df = p4p.load_novel450()

metadata.csv describes the novels, one per row. The folder txt holds their texts.

You may copy and share these, if you keep these credits with them.

{NOVELS_CREDIT}
- What we changed: one file was renamed to match its row in the spreadsheet (Senancour, Obermann), and one was left out because it has no row (Balzac, Annette et le criminel). The texts themselves are as we found them.

Two things to know. The text of Dumas's "Le fils du forçat" has some damaged characters. And the spreadsheet dates Obermann to 1840, but it was first published in 1804.
"""


def write_zip(path, files):
    """Write {name in the zip: path on disk, or bytes} to a zip."""
    if os.path.exists(path):
        os.remove(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, source in sorted(files.items()):
            if not isinstance(source, bytes):
                with open(source, "rb") as f:
                    source = f.read()
            # A fixed date, so that the same files always make the same zip.
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 17, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, source)
    print(f"{path}: {len(files)} files, {os.path.getsize(path) / 1e6:.0f} MB")


def text_file(text):
    # Windows line endings and a byte order mark, so that Notepad shows it properly.
    return text.replace("\n", "\r\n").encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-sotu", action="store_true", help="add the State of the Union speeches")
    with_sotu = parser.parse_args().with_sotu
    if with_sotu and not SOTU_CREDIT:
        raise SystemExit("First say where the State of the Union speeches came from, in SOTU_CREDIT.")
    os.makedirs(CACHE, exist_ok=True)

    # --- the course folder ---
    scripts = sorted(f for f in os.listdir("course") if f.endswith(".py"))
    if not with_sotu:
        scripts.remove("3_distinctive_words.py")
    files = {f"{TOP}/{name}": os.path.join("course", name) for name in scripts}
    files[f"{TOP}/API_CARD.txt"] = os.path.join("course", "API_CARD.txt")

    p4p.load_hansard(folder=os.path.join(CACHE, "hansard"))  # downloads it the first time
    files[f"{TOP}/p4p_data/hansard/hansard_sample.parquet"] = os.path.join(CACHE, "hansard", "hansard_sample.parquet")
    files[f"{TOP}/p4p_data/novels_metadata.csv"] = os.path.join(NOVELS, "metadata.csv")
    credits = [HANSARD_CREDIT, METADATA_CREDIT]

    if with_sotu:
        folder = os.path.join(CACHE, "sotu")
        p4p.load_sotu(folder=folder)
        for name in ["metadata.csv", "parties.csv"] + [f"txt/{t}" for t in os.listdir(os.path.join(folder, "txt"))]:
            files[f"{TOP}/p4p_data/sotu/{name}"] = os.path.join(folder, name)
        credits.append(SOTU_CREDIT)

    with open(os.path.join("course", "README.txt"), encoding="utf-8") as f:
        readme = f.read()
    descriptions = []
    for name in scripts:
        with open(os.path.join("course", name), encoding="utf-8") as f:
            descriptions.append(f"{name}: {first_question(f.read())}")
    readme = readme.replace("@SCRIPTS@", "\n".join(descriptions)).replace("@CREDITS@", "\n\n".join(credits))
    files[f"{TOP}/README.txt"] = text_file(readme)
    write_zip(os.path.join(OUT, "python-for-poets.zip"), files)

    # --- the novels (they rarely change: delete the zip to build it again) ---
    novels_zip = os.path.join(OUT, "python-for-poets-novels.zip")
    if os.path.exists(novels_zip):
        print(f"{novels_zip}: kept as it is")
        return
    with zipfile.ZipFile(os.path.join(NOVELS, "txtlab_txt.zip")) as zf:
        files = {f"novel450/{name}": zf.read(name) for name in zf.namelist()}
    files["novel450/metadata.csv"] = os.path.join(NOVELS, "metadata.csv")
    files["novel450/README.txt"] = text_file(NOVELS_README)
    write_zip(novels_zip, files)


def first_question(script):
    # The comment at the top of a script, up to the first blank comment line.
    lines = []
    for line in script.splitlines():
        if not line.startswith("# "):
            break
        lines.append(line[2:])
    return " ".join(lines)


if __name__ == "__main__":
    main()
