import subprocess
import sys
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

import python4poets as p4p


@pytest.fixture
def corpus():
    return pd.DataFrame(
        {
            "id": ["d1", "d2", "r1", "r2"],
            "year": [1990, 2000, 1995, 2005],
            "party": ["D", "D", "R", "R"],
            "txt": [
                "Health care for working families. Don't cut health care!",
                "Working families need health care and jobs.",
                "Lower taxes. Freedom and lower taxes for the nation.",
                "Taxes, freedom, and the nation’s strength.",
            ],
        }
    )


# --- namespace -------------------------------------------------------------


def test_namespace_shows_only_public_functions():
    public = [name for name in dir(p4p) if not name.startswith("_")]
    assert sorted(public) == sorted(p4p.__all__)


# --- tokenize --------------------------------------------------------------


def test_tokenize_keeps_contractions_and_drops_punctuation():
    assert p4p.tokenize("I don't know—do you?") == ["i", "don't", "know", "do", "you"]


def test_tokenize_curly_apostrophe_matches_straight():
    assert p4p.tokenize("don’t") == p4p.tokenize("don't") == ["don't"]


def test_tokenize_options():
    assert p4p.tokenize("In 1776 we", numbers=True) == ["in", "1776", "we"]
    assert p4p.tokenize("In 1776 we") == ["in", "we"]
    assert p4p.tokenize("The Cat", lower=False) == ["The", "Cat"]
    assert p4p.tokenize("the cat", stopwords={"the"}) == ["cat"]


def test_tokenize_non_english_letters():
    assert p4p.tokenize("Fräulein von Sternheim, élève") == ["fräulein", "von", "sternheim", "élève"]


def test_stopwords_contractions_are_normalized():
    stops = p4p.get_stopwords()
    assert "the" in stops and "don't" in stops
    assert p4p.tokenize("don't stop", stopwords="english") == ["stop"]


# --- counting --------------------------------------------------------------


def test_count_words_returns_independent_copies():
    c1 = p4p.count_words("a a b")
    c1["a"] = 100
    assert p4p.count_words("a a b")["a"] == 2


def test_count_words_by_group(corpus):
    counts = p4p.count_words_by_group(corpus, "party")
    assert counts["D"]["health"] == 3
    assert counts["R"]["taxes"] == 3
    assert counts["R"]["nation's"] == 1


def test_count_words_by_group_skips_missing_groups(corpus):
    corpus.loc[0, "party"] = None
    assert set(p4p.count_words_by_group(corpus, "party")) == {"D", "R"}


def test_count_word_over_time(corpus):
    result = p4p.count_word_over_time(corpus, "Health")
    assert list(result["year"]) == [1990, 1995, 2000, 2005]
    assert list(result["count"]) == [2, 0, 1, 0]
    assert "txt" not in result.columns
    row = result.iloc[0]
    assert row["fpm"] == pytest.approx(2 / row["total"] * 1_000_000)


def test_count_word_over_time_several_words(corpus):
    result = p4p.count_word_over_time(corpus, ["health", "taxes"])
    assert len(result) == 8
    assert set(result["word"]) == {"health", "taxes"}


# --- distinctive words -----------------------------------------------------


def test_g2_matches_scipy():
    a = Counter({"x": 30, "y": 5, "z": 965})
    b = Counter({"x": 10, "y": 20, "z": 1970})
    result = p4p.distinctive_words(a, b, min_count=1).set_index("word")
    for word in "xyz":
        table = [[a[word], b[word]], [1000 - a[word], 2000 - b[word]]]
        g2, p, _, _ = chi2_contingency(table, correction=False, lambda_="log-likelihood")
        assert result.loc[word, "g2"] == pytest.approx(g2)
        assert result.loc[word, "p"] == pytest.approx(p)


def test_log_ratio_and_obs_exp():
    a = Counter({"x": 20, "other": 980})
    b = Counter({"x": 10, "other": 990})
    row = p4p.distinctive_words(a, b, min_count=1).set_index("word").loc["x"]
    assert row["log_ratio"] == pytest.approx(1.0)  # twice as frequent
    assert row["obs_exp_a"] == pytest.approx(20 / 15)
    assert row["fpm_a"] == pytest.approx(20_000)


def test_words_used_by_only_one_group_are_kept():
    a = Counter({"only_a": 50, "shared": 500})
    b = Counter({"shared": 500})
    result = p4p.distinctive_words(a, b, min_count=1)
    row = result.set_index("word").loc["only_a"]
    assert np.isfinite(row["log_ratio"]) and row["log_ratio"] > 0
    assert row["significant"]
    assert result.iloc[0]["word"] == "only_a"


def test_min_count_uses_totals_before_filtering():
    a = Counter({"rare": 1, "common": 99})
    b = Counter({"common": 100})
    result = p4p.distinctive_words(a, b, min_count=5)
    assert list(result["word"]) == ["common"]
    assert result.iloc[0]["fpm_a"] == pytest.approx(99 / 100 * 1_000_000)


def test_sort_by_signed_g2():
    a = Counter({"big_a": 300, "small_a": 12, "small_b": 8, "big_b": 100, "rest": 10_000})
    b = Counter({"big_a": 100, "small_a": 8, "small_b": 12, "big_b": 300, "rest": 10_000})
    result = p4p.distinctive_words(a, b, min_count=1, sort="g2")
    assert result.iloc[0]["word"] == "big_a"
    assert result.iloc[-1]["word"] == "big_b"
    with pytest.raises(ValueError):
        p4p.distinctive_words(a, b, sort="nonsense")


def test_distinctive_words_by_group(corpus):
    result = p4p.distinctive_words_by_group(corpus, "party", "D", "R", min_count=1)
    assert {"count_D", "count_R", "fpm_D", "fpm_R", "obs_exp_D"} <= set(result.columns)
    assert result.iloc[0]["log_ratio"] > 0 > result.iloc[-1]["log_ratio"]
    with pytest.raises(ValueError):
        p4p.distinctive_words_by_group(corpus, "party", "D", "Whig")


def test_min_texts_counts_texts_not_uses():
    # "care" is used 4 times but in only 2 texts; "taxes" 3 times in 2 texts;
    # "jobs" once, in 1 text.
    df = pd.DataFrame({
        "group": ["a", "a", "b", "b"],
        "txt": ["care care care", "jobs care", "taxes taxes", "taxes"],
    })
    result = p4p.distinctive_words_by_group(df, "group", "a", "b", min_count=1)
    row = result.set_index("word").loc["care"]
    assert (row["count_a"], row["texts_a"], row["texts_b"]) == (4, 2, 0)
    filtered = p4p.distinctive_words_by_group(df, "group", "a", "b", min_count=1, min_texts=2)
    assert set(filtered["word"]) == {"care", "taxes"}
    # Leaving out rare words doesn't change the totals frequencies are based on.
    assert filtered.set_index("word").loc["care", "fpm_a"] == row["fpm_a"]


def test_crosstab_stats_matches_scipy():
    df = pd.DataFrame({"g": list("mmmmffff" * 5), "l": list("eeefeffe" * 5)})
    chi2, p, obs_exp = p4p.crosstab_stats(df, "g", "l")
    expected_chi2, expected_p, _, expected = chi2_contingency(pd.crosstab(df["g"], df["l"]))
    assert chi2 == pytest.approx(expected_chi2) and p == pytest.approx(expected_p)
    assert obs_exp.loc["m", "e"] == pytest.approx(15 / expected[1][0])
    g2, _, _ = p4p.crosstab_stats(df, "g", "l", method="g2")
    assert g2 != chi2


# --- kwic ------------------------------------------------------------------


def test_kwic_string_keeps_punctuation_and_case():
    result = p4p.kwic("One. Two, Three four five! Six", "four", window=2)
    assert result.to_dict("records") == [{"left": "Two, Three", "keyword": "four", "right": "five! Six"}]


def test_kwic_phrase_and_edges():
    text = "The United States of America. united   states!"
    result = p4p.kwic(text, "united states", window=3)
    assert list(result["keyword"]) == ["United States", "united states"]
    assert result.iloc[0]["left"] == "The"
    assert result.iloc[1]["right"] == ""


def test_kwic_curly_apostrophes():
    result = p4p.kwic("I don’t know.", "don't")
    assert list(result["keyword"]) == ["don’t"]


def test_kwic_dataframe_keeps_metadata(corpus):
    result = p4p.kwic(corpus, "health")
    assert list(result.columns) == ["id", "left", "keyword", "right", "year", "party"]
    assert list(result["id"]) == ["d1", "d1", "d2"]
    empty = p4p.kwic(corpus, "zebra")
    assert len(empty) == 0 and "left" in empty.columns


# --- corpus loading --------------------------------------------------------


def test_load_corpus_matches_unicode_filenames(tmp_path):
    (tmp_path / "txt").mkdir()
    # Filename in decomposed form (as zips made on a Mac store it), id in composed form.
    (tmp_path / "txt" / (unicodedata.normalize("NFD", "Fräulein") + ".txt")).write_text("hallo")
    pd.DataFrame({"id": [unicodedata.normalize("NFC", "Fräulein"), "missing"]}).to_csv(tmp_path / "m.csv", index=False)
    with pytest.warns(UserWarning, match="1 of 2"):
        df = p4p.load_corpus(tmp_path / "m.csv", tmp_path / "txt")
    assert list(df["txt"]) == ["hallo", ""]


# --- plots -----------------------------------------------------------------


def test_plots_render(corpus):
    p4p.plot_word_over_time(corpus, "health", color="party").draw()
    p4p.plot_word_over_time(corpus, ["health", "taxes"]).draw()
    p4p.plot_word_over_time(corpus, ["health", "taxes"], color="party").draw()
    result = p4p.distinctive_words_by_group(corpus, "party", "D", "R", min_count=1)
    p4p.plot_distinctive_words(result, significant_only=False).draw()
    p4p.plot_distinctive_words(result, significant_only=False, by="g2").draw()
    p4p.plot_word_over_time(corpus, "health", per_text=True).draw()


def test_plot_word_over_time_adds_up_each_year():
    df = pd.DataFrame({
        "year": [2000, 2000, 2001],
        "party": ["D", "D", "D"],
        "txt": ["war war peace peace", "peace peace peace peace peace peace", "war"],
    })
    data = p4p.plot_word_over_time(df, "war", color="party").data
    # 2000: 2 uses of "war" in 10 words, not the average of 50% and 0%.
    assert data.set_index("year").loc[2000, "fpm"] == pytest.approx(200_000)
    assert len(data) == 2


def test_load_hansard_reads_downloaded_file(tmp_path):
    # With the file already in the folder, nothing is downloaded.
    pd.DataFrame({"id": ["a"], "year": [1979], "txt": ["Order, order."]}).to_parquet(
        tmp_path / "hansard_sample.parquet"
    )
    df = p4p.load_hansard(folder=tmp_path)
    assert df["txt"].tolist() == ["Order, order."]


@pytest.mark.parametrize("loader", ["load_sotu", "load_novel450"])
def test_corpora_handed_out_unzipped_need_no_internet(tmp_path, monkeypatch, loader):
    monkeypatch.setattr("python4poets._corpus.urlopen", lambda *a, **k: pytest.fail("tried to download"))
    (tmp_path / "txt").mkdir()
    (tmp_path / "txt" / "Lincoln_1861.txt").write_text("Fellow citizens.")
    (tmp_path / "metadata.csv").write_text("id,author,title,year\nLincoln_1861,Lincoln,Address,1861\n")
    (tmp_path / "parties.csv").write_text("Year,President,Party\n1861,Abraham Lincoln,Republican\n")
    assert getattr(p4p, loader)(folder=tmp_path)["txt"].tolist() == ["Fellow citizens."]


def test_load_corpus_drops_byte_order_mark(tmp_path):
    (tmp_path / "a.txt").write_text("Candide", encoding="utf-8-sig")  # as Windows Notepad can save it
    (tmp_path / "metadata.csv").write_text("id\na\n")
    assert p4p.load_corpus(tmp_path / "metadata.csv", tmp_path)["txt"].tolist() == ["Candide"]


def test_load_sotu_fills_in_washington_1790(tmp_path):
    (tmp_path / "txt").mkdir()
    (tmp_path / "txt" / "Washington_1790.txt").write_text("")
    (tmp_path / "txt" / "Washington_1791.txt").write_text("Fellow-Citizens")
    (tmp_path / "metadata.csv").write_text(
        "id,author,title,year\nWashington_1790,Washington,Address,1790\nWashington_1791,Washington,Address,1791\n"
    )
    (tmp_path / "parties.csv").write_text("Year,President,Party\n1789,George Washington,None\n")
    first, second = p4p.load_sotu(folder=tmp_path)["txt"]
    assert "State of the Union" not in first and "congratulating you on the present favorable prospects" in " ".join(first.split())
    assert second == "Fellow-Citizens"


def test_corpus_with_no_unzipped_texts_is_downloaded(tmp_path, monkeypatch):
    class Asked(Exception):
        pass

    def refuse(*args, **kwargs):
        raise Asked

    monkeypatch.setattr("python4poets._corpus.urlopen", refuse)
    (tmp_path / "metadata.csv").write_text("id,author,title,year\n")
    (tmp_path / "txt").mkdir()  # empty: the texts still have to be fetched
    with pytest.raises(Asked):
        p4p.load_sotu(folder=tmp_path)


@pytest.mark.parametrize("wrong, hint", [
    ("Truman", "Did you mean 'Harry S. Truman'?"),
    ("Franklin D. Roosevelt", "Did you mean 'Franklin Roosevelt' or 'Theodore Roosevelt'?"),
    ("Nobody", "It has: 'Harry S. Truman', 'Franklin Roosevelt', 'Theodore Roosevelt'."),
])
def test_wrong_group_name_suggests_the_right_one(wrong, hint):
    df = pd.DataFrame({"president": ["Harry S. Truman", "Franklin Roosevelt", "Theodore Roosevelt"], "txt": ["a b", "a c", "a d"]})
    with pytest.raises(ValueError) as error:
        p4p.distinctive_words_by_group(df, "president", "Theodore Roosevelt", wrong)
    assert str(error.value).endswith(hint)


def test_empty_table_gives_a_warning(corpus):
    nobody = corpus[corpus["party"] == "Whig"]
    for search in (
        lambda: p4p.kwic(nobody, "taxes"),
        lambda: p4p.count_word_over_time(nobody, "taxes"),
        lambda: p4p.count_words_by_group(nobody, "party"),
    ):
        with pytest.warns(UserWarning, match="no texts"):
            search()


# --- topics ----------------------------------------------------------------


@pytest.fixture
def two_topic_corpus():
    rng = np.random.default_rng(0)
    farm = ["cows", "sheep", "barley", "harvest", "tractor", "milk"]
    sea = ["boats", "nets", "harbour", "tide", "herring", "sail"]
    rows = []
    for i in range(80):
        group, words = ("farm", farm) if i % 2 else ("sea", sea)
        rows.append({"year": 2000 + i % 20, "group": group, "txt": " ".join(rng.choice(words, 30))})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("method", ["lda", "nmf"])
def test_topic_model_separates_obvious_topics(two_topic_corpus, method):
    model = p4p.topic_model(two_topic_corpus, n_topics=2, method=method, min_texts=2, max_share=1.0)
    shares = model.texts[model.columns]
    assert np.allclose(shares.sum(axis=1), 1)
    # Every farm text has the same top topic, and every sea text the other.
    by_group = model.texts.groupby("group")["top_topic"].agg(["nunique", "first"])
    assert (by_group["nunique"] == 1).all() and by_group["first"].nunique() == 2
    farm_topic = by_group.loc["farm", "first"]
    assert set(model.top_words(farm_topic, n=6)["word"]) == {"cows", "sheep", "barley", "harvest", "tractor", "milk"}
    assert model.top_texts(farm_topic, n=3)["group"].eq("farm").all()


def test_topic_model_with_fewer_texts_than_words():
    # scikit-learn before 1.9 stops with "ndarray is not C-contiguous" here
    rng = np.random.default_rng(0)
    words = ["".join(w) for w in rng.choice(list("bcdfglmnprst"), size=(60, 6))]
    df = pd.DataFrame({"txt": [" ".join(rng.choice(words, 40)) for _ in range(12)]})
    model = p4p.topic_model(df, n_topics=3, min_texts=1, max_share=1.0)
    assert model.topic_words.shape[0] == 3 and model.topic_words.shape[1] > len(df)


def test_topic_model_tables_and_plots(two_topic_corpus):
    model = p4p.topic_model(two_topic_corpus, n_topics=2, method="nmf", min_texts=2, max_share=1.0)
    assert model.text_topics(0, n=2)["share"].sum() == pytest.approx(1)
    assert model.find_topic("Herring") == model.find_topic("boats") != model.find_topic("cows")
    model.name_topic(0, "zero")
    assert model.topics.loc[0, "label"] == "0: zero"
    assert model.topics_by_group("group").shape == (2, 2)
    result = model.distinctive_topics("group", "farm", "sea")
    assert result["significant"].all() and result.iloc[0]["log_ratio"] > 0 > result.iloc[-1]["log_ratio"]
    p4p.plot_distinctive_words(result).draw()
    model.plot_over_time(0).draw()
    model.plot_over_time([0, 1], color="group").draw()
    # A model matches itself perfectly.
    assert np.allclose(model.match(model)["similarity"], 1)
    later = model.distinctive_topics("group", "farm", "sea", rows=model.texts["year"] >= 2010)
    assert later["significant"].all()
    with pytest.raises(ValueError):
        model.distinctive_topics("group", "farm", "mountain")


def test_download_rejects_web_page_and_replaces_broken_cache(tmp_path):
    # A "file deleted" page served instead of the data.
    page = tmp_path / "page.html"
    page.write_text("<!DOCTYPE html><html><title>File Deleted</title></html>")
    folder = tmp_path / "data"
    with pytest.raises(RuntimeError, match="web page"):
        p4p.download(page.as_uri(), folder=folder, filename="sample.parquet")
    assert not list(folder.iterdir())  # nothing cached

    # A broken file cached by an older version gets replaced by a good one.
    good = tmp_path / "good.parquet"
    pd.DataFrame({"txt": ["Order, order."]}).to_parquet(good)
    (folder / "sample.parquet").write_bytes(page.read_bytes())
    path = p4p.download(good.as_uri(), folder=folder, filename="sample.parquet")
    assert pd.read_parquet(path)["txt"].tolist() == ["Order, order."]


# --- word vectors ----------------------------------------------------------


def _toy_vectors(name, flip=False):
    words = ["fair", "just", "equal", "boat", "ship"]
    vectors = [[1, 0, 0], [0.9, 0.1, 0], [0.8, 0, 0.2] if not flip else [0, 1, 0], [0, 1, 0], [0, 0.9, 0.1]]
    return p4p.WordVectors(words, vectors, counts=[50, 40, 30, 20, 10], name=name)


def test_word_vectors_similar_and_analogy():
    wv = _toy_vectors("toy")
    near = wv.similar("fair", n=2)
    assert near["word"].tolist() == ["just", "equal"]
    assert near["similarity"].iloc[0] == pytest.approx(wv.similarity("fair", "just"))
    assert "fair" not in wv.analogy("boat", "ship", "fair")["word"].tolist()
    with pytest.raises(KeyError):
        wv.similar("absent")


def test_compare_similar_sorts_by_difference():
    a, b = _toy_vectors("a"), _toy_vectors("b", flip=True)
    table = p4p.compare_similar("fair", [a, b], n=2)
    # "equal" is close to "fair" in a, but not in b: it should come first.
    assert table["word"].iloc[0] == "equal"
    assert table["difference"].is_monotonic_decreasing


def test_load_word_vectors_reads_downloaded_file(tmp_path):
    df = pd.DataFrame({"word": ["fair", "just"], "count": [5, 3], "v0": [1.0, 0.9], "v1": [0.0, 0.1]})
    df.to_parquet(tmp_path / "hansard_w2v_labour.parquet")
    wv = p4p.load_word_vectors("labour", folder=tmp_path)
    assert wv.name == "labour" and wv.similar("fair", n=1)["word"].tolist() == ["just"]


# --- stopwords -------------------------------------------------------------


def test_stopwords_come_with_the_package(monkeypatch):
    # No download: these must work even where nltk.download can't.
    import nltk

    monkeypatch.setattr(nltk, "download", lambda *a, **k: pytest.fail("tried to download"))
    english = p4p.get_stopwords("english")
    assert {"the", "of", "don't"} <= english and "poetry" not in english
    assert "le" in p4p.get_stopwords("French")
    assert len(p4p.stopword_languages()) == 33
    with pytest.raises(ValueError, match="Choose one of"):
        p4p.get_stopwords("klingon")


def test_download_nltk_data_keeps_data_in_folder_and_skips_existing(tmp_path, monkeypatch):
    import nltk

    folder = tmp_path / "nltk_data"
    (folder / "tokenizers" / "punkt_tab").mkdir(parents=True)  # as if already downloaded
    monkeypatch.setattr(nltk.data, "path", list(nltk.data.path))
    monkeypatch.setattr(nltk, "download", lambda *a, **k: pytest.fail("downloaded again"))
    p4p.download_nltk_data("punkt_tab", folder=folder)
    assert str(folder) in nltk.data.path

    calls = []
    monkeypatch.setattr(nltk, "download", lambda name, **kw: calls.append((name, kw["download_dir"])) or True)
    p4p.download_nltk_data("wordnet", folder=folder)
    assert calls == [("wordnet", str(folder))]


def test_matplotlib_gets_a_writable_folder(tmp_path, monkeypatch):
    # In a sandbox that can't write to the home folder, matplotlib's cache
    # goes to p4p_data/matplotlib; otherwise matplotlib is left alone.
    import os
    import sys

    from python4poets import _mplconfig

    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)  # as if not yet imported
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(_mplconfig, "_usual_folders", lambda: [tmp_path / "writable"])
    _mplconfig.use_writable_folder()
    assert "MPLCONFIGDIR" not in os.environ

    monkeypatch.setattr(_mplconfig, "_writable", lambda folder: False)
    _mplconfig.use_writable_folder()
    assert os.environ["MPLCONFIGDIR"] == str(tmp_path / "p4p_data" / "matplotlib")


# --- downloads -------------------------------------------------------------


def test_downloads_trust_certifi_not_just_the_system(monkeypatch, tmp_path):
    # Python from python.org on a Mac has no certificate list of its own;
    # p4p must bring one (certifi), even when the system's is empty.
    import ssl

    from python4poets import _net

    empty = tmp_path / "empty.pem"
    empty.write_text("")
    monkeypatch.setenv("SSL_CERT_FILE", str(empty))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    assert len(ssl.create_default_context().get_ca_certs()) == 0
    assert len(_net.ssl_context().get_ca_certs()) > 50



# --- gutenberg -------------------------------------------------------------


OLD_STYLE_BOOK = (
    "﻿The Project Gutenberg EBook of Works, by Aphra Behn\r\n\r\nTitle: Works\r\n\r\n"
    "*** START OF THIS PROJECT GUTENBERG EBOOK WORKS ***\r\n\r\n"
    "Produced by Some Volunteers\r\n\r\n"
    "First paragraph of the book.\r\n\r\nSecond paragraph.\r\n\r\n"
    "End of the Project Gutenberg EBook of Works\r\n\r\n"
    "*** END OF THIS PROJECT GUTENBERG EBOOK WORKS ***\r\n\r\nLicence text...\r\n"
)


def test_strip_gutenberg_header_old_and_new_styles():
    from python4poets._gutenberg import strip_gutenberg_header

    assert strip_gutenberg_header(OLD_STYLE_BOOK) == "First paragraph of the book.\n\nSecond paragraph.\n"
    new = (
        "*** START OF THE PROJECT GUTENBERG EBOOK 51783 ***\nThe Blazing-World.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK 51783 ***\nLicence"
    )
    assert strip_gutenberg_header(new) == "The Blazing-World.\n"
    assert strip_gutenberg_header("No markers at all.") == "No markers at all.\n"


def test_split_texts_paragraphs_and_parts():
    df = pd.DataFrame({"author": ["a", "b"], "txt": ["one two\r\n\r\nthree four five\r\n\r\nsix", "seven"]})
    paragraphs = p4p.split_texts(df)
    assert paragraphs["txt"].tolist() == ["one two", "three four five", "six", "seven"]
    assert paragraphs["part"].tolist() == [0, 1, 2, 0]
    assert paragraphs.columns.tolist() == ["author", "part", "txt"]
    parts = p4p.split_texts(df, n_words=4)
    assert parts["txt"].tolist() == ["one two\n\nthree four five", "six", "seven"]


@pytest.fixture
def tiny_catalog(tmp_path):
    pd.DataFrame({
        "Text#": [1, 2, 3, 4],
        "Type": ["Text", "Text", "Text", "Sound"],
        "Issued": ["2009-08-30"] * 4,
        "Title": ["The Works of Aphra Behn", "The Blazing World", "Oroonoko", "Oroonoko (audio)"],
        "Language": ["en", "en", "fr; en", "en"],
        "Authors": [
            "Behn, Aphra, 1640-1689; Summers, Montague, 1880-1948 [Editor]",
            "Newcastle, Margaret Cavendish, Duchess of, 1624?-1674",
            "Behn, Aphra, 1640-1689",
            "Behn, Aphra",
        ],
        "Subjects": ["English fiction", "Utopias", "Slavery -- Fiction", ""],
        "LoCC": ["PR"] * 4,
        "Bookshelves": ["", "Science Fiction", "", ""],
    }).to_csv(tmp_path / "pg_catalog.csv", index=False)
    return tmp_path


def test_gutenberg_catalog_and_search(tiny_catalog):
    catalog = p4p.gutenberg_catalog(folder=tiny_catalog)
    assert catalog["id"].tolist() == [1, 2, 3]  # the audio book is left out
    assert catalog["author"].tolist() == ["Behn, Aphra", "Newcastle, Margaret Cavendish, Duchess of", "Behn, Aphra"]
    assert p4p.search_gutenberg(author="behn", folder=tiny_catalog)["id"].tolist() == [1, 3]
    assert p4p.search_gutenberg("science fiction", folder=tiny_catalog)["id"].tolist() == [2]
    assert p4p.search_gutenberg(author="behn", language="fr", folder=tiny_catalog)["id"].tolist() == [3]
    assert p4p.search_gutenberg("summers", language="", folder=tiny_catalog)["id"].tolist() == [1]


def test_gutenberg_catalog_tries_snapshot_then_live(tiny_catalog, tmp_path, monkeypatch):
    import zipfile

    from python4poets import _gutenberg

    csv = tiny_catalog / "pg_catalog.csv"
    snapshot = tmp_path / "snapshot.zip"
    with zipfile.ZipFile(snapshot, "w") as zf:
        zf.write(csv, "pg_catalog.csv")

    # The snapshot is used when it's there...
    monkeypatch.setattr(_gutenberg, "GUTENBERG_CATALOG_SNAPSHOT_URL", snapshot.as_uri())
    monkeypatch.setattr(_gutenberg, "GUTENBERG_CATALOG_URLS", [])
    assert len(p4p.gutenberg_catalog(folder=tmp_path / "a")) == 3

    # ...and if its link is broken, the live catalog is used instead.
    monkeypatch.setattr(_gutenberg, "GUTENBERG_CATALOG_SNAPSHOT_URL", (tmp_path / "missing.zip").as_uri())
    monkeypatch.setattr(_gutenberg, "GUTENBERG_CATALOG_URLS", [csv.as_uri()])
    assert len(p4p.gutenberg_catalog(folder=tmp_path / "b")) == 3


def test_load_gutenberg_uses_downloaded_books(tiny_catalog):
    (tiny_catalog / "2.txt").write_text("The Blazing-World.\n", encoding="utf-8")
    df = p4p.load_gutenberg(2, folder=tiny_catalog)
    assert df[["id", "author", "txt"]].values.tolist() == [[2, "Newcastle, Margaret Cavendish, Duchess of", "The Blazing-World.\n"]]


# --- the quick cards for small AI models, and the course scripts -------------


def _read(path):
    from pathlib import Path

    return (Path(__file__).parent.parent / path).read_text(encoding="utf-8")


# course/ has its own card: that folder comes with Hansard, for use with no internet.
@pytest.mark.parametrize("path", ["setup/API_CARD.txt", "course/API_CARD.txt"])
def test_api_card_matches_the_package(path):
    import ast
    import inspect
    import re

    card = _read(path)
    assert len(card) < 2000  # it shares a small model's context with the student's files

    others = re.search(r"^Other functions \(.*?\): (.*)$", card, re.MULTILINE)
    names = set(re.findall(r"p4p\.(\w+)", card)) | set(re.findall(r"load_\w+", card))
    names |= set(others.group(1).split(", ")) if others else set()
    assert names <= set(p4p.__all__)

    # Signatures may leave options out, but those they give must be right.
    signatures = re.findall(r"^# [A-Z].*?: (\w+\(.*\))$", card, re.MULTILINE)
    assert len(signatures) == 5
    for text in signatures:
        call = ast.parse(text, mode="eval").body
        real = inspect.signature(getattr(p4p, call.func.id)).parameters
        required = [name for name, param in real.items()
                    if param.default is param.empty and param.kind is not param.VAR_KEYWORD]
        assert [arg.id for arg in call.args] == required
        for option in call.keywords:
            assert real[option.arg].default == ast.literal_eval(option.value)


@pytest.mark.parametrize("path", ["setup/API_CARD.txt", "course/API_CARD.txt"])
def test_api_card_examples_run(tmp_path, monkeypatch, path):
    speeches = pd.DataFrame([
        {"id": f"s{i}", "author": "A", "title": "T", "year": 1850 + i, "president": "A A",
         "party": ["Democrat", "Republican"][i % 2],
         "speaker": "Tony Blair", "party_main": ["Conservative", "Labour"][i % 2],
         "txt": ["Liberty and health for families.", "Liberty, war and taxes."][i % 2]}
        for i in range(120)
    ])
    monkeypatch.setattr(p4p, "load_sotu", lambda: speeches)
    monkeypatch.setattr(p4p, "load_hansard", lambda: speeches)
    monkeypatch.chdir(tmp_path)
    card = _read(path)
    exec(card[card.index("import python4poets"):card.index("Filter with pandas")], {})
    assert (tmp_path / "distinctive.png").exists() and (tmp_path / "war.png").exists()


def test_course_scripts_use_real_functions():
    import re
    from pathlib import Path

    scripts = sorted((Path(__file__).parent.parent / "course").glob("*.py"))
    assert scripts
    for script in scripts:
        code = script.read_text(encoding="utf-8")
        compile(code, script.name, "exec")
        assert set(re.findall(r"p4p\.(\w+)\(", code)) <= set(p4p.__all__), script.name


def test_scikit_learn_is_only_imported_for_topics():
    # It takes about 95 MB and a second to load, which matters on a small laptop.
    code = "import sys, python4poets; print('sklearn' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_word_counts_share_one_copy_of_each_word():
    first, second = p4p.count_words("a zyzzyva flew"), p4p.count_words("the zyzzyva slept")
    [a], [b] = [[w for w in counts if w == "zyzzyva"] for counts in (first, second)]
    assert a is b
