# Which differences are biggest, and which are we surest of? Why "friend"?
# (Workbook 4A, part 2)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import pandas as pd
import python4poets as p4p

pd.set_option("display.width", 160, "display.max_columns", None)

df = p4p.load_hansard()
result = p4p.distinctive_words_by_group(df, "party_main", "Conservative", "Labour", min_texts=20)

# --- Big differences, or sure differences? ---
# log_ratio: how many times more often. g2: how sure we are that the difference is real.
columns = ["word", "fpm_Conservative", "fpm_Labour", "log_ratio", "g2"]
print(result.sort_values("g2", ascending=False)[columns].head(20))
p4p.plot_distinctive_words(result, by="g2").save("4A_parties_by_g2.png", verbose=False)
# ∇ Why is "friend" the most Conservative word? Read some examples:
hits = p4p.kwic(df, "my hon friend").sample(20, random_state=1)
print(hits[["speaker", "party_main", "side", "left", "keyword", "right"]].to_string())
