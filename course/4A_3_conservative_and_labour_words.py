# Which words are typical of Conservative speeches, and which of Labour ones?
# (Workbook 4A, part 2)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import pandas as pd
import python4poets as p4p

pd.set_option("display.width", 160, "display.max_columns", None)

df = p4p.load_hansard()
columns = ["word", "count_Conservative", "count_Labour", "texts_Conservative", "texts_Labour", "log_ratio"]

# --- Every word ---
result = p4p.distinctive_words_by_group(df, "party_main", "Conservative", "Labour")
print(result[columns].tail(20))  # typical of Labour (the last row is the strongest)
p4p.plot_distinctive_words(result).save("4A_parties_all_words.png", verbose=False)

# Who says "Spitalfields"?
hits = p4p.kwic(df, "spitalfields")
print(hits[["speaker", "year", "left", "keyword", "right"]].head(20).to_string())
# ∇ Is it a Labour word, or one MP's word?

# --- Only words used in at least 20 speeches ---
result = p4p.distinctive_words_by_group(df, "party_main", "Conservative", "Labour", min_texts=20)
p4p.plot_distinctive_words(result).save("4A_parties.png", verbose=False)
# ∇ Are there still words that belong to one person, one place, or one moment?
# TODO: try min_texts=100. What might we lose by setting it too high?
