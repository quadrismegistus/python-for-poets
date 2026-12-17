# Which words are typical of Democratic presidents' State of the Union speeches,
# and which of Republican ones? (Workbook 3)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import pandas as pd
import python4poets as p4p

pd.set_option("display.width", 160, "display.max_columns", None)

df = p4p.load_sotu()
print(df["party"].value_counts())

# --- Count the words in one speech ---
speech = df[df["id"] == "Lincoln_1863"].iloc[0]["txt"]
print(p4p.count_words(speech, stopwords="english").most_common(20))
# TODO: count the words in another speech

# --- Distinctive words for each party ---
result = p4p.distinctive_words_by_group(df, "party", "Democrat", "Republican")
columns = ["word", "fpm_Democrat", "fpm_Republican", "log_ratio", "g2", "significant"]
print(result[columns].head(20))  # typical of Democrats
print(result[columns].tail(20))  # typical of Republicans (the last row is the strongest)
p4p.plot_distinctive_words(result).save("3_parties.png", verbose=False)
# ∇ What kinds of words are these? Do any tell a story about the two parties?

# --- Party, or period? When was "whilst" used, and by whom? ---
p4p.plot_word_over_time(df, "whilst", color="party").save("3_whilst.png", verbose=False)
uses = p4p.count_word_over_time(df, "whilst").sort_values("count", ascending=False)
print(uses[["president", "year", "party", "count"]].head(10))
# ∇ Is "whilst" really a Democratic word?

# The first Republican speech is Lincoln's in 1861, so only compare since then.
df_since_1861 = df[df["year"] >= 1861]
result_since_1861 = p4p.distinctive_words_by_group(df_since_1861, "party", "Democrat", "Republican")
p4p.plot_distinctive_words(result_since_1861).save("3_parties_since_1861.png", verbose=False)
# ∇ What changed? TODO: try a later year.

# --- Read a word in context ---
hits = p4p.kwic(df, "immigration")
print(hits[["president", "year", "left", "keyword", "right"]].head(20).to_string())
# TODO: read one of the distinctive words in context. Does it confirm your story?
