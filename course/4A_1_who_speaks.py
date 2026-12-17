# Who speaks in the House of Commons? (Workbook 4A, part 1)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import pandas as pd
import python4poets as p4p

pd.set_option("display.width", 160, "display.max_columns", None)

df = p4p.load_hansard()
print(df.drop(columns=["id", "txt"]).head())
print(df["word_count"].describe())
# ∇ Why is the smallest word_count exactly 50, and the largest exactly 1000?

# --- Speeches per party ---
print(df["party_main"].value_counts())
# ∇ Conservative and Labour have exactly the same number of speeches. Why?
#   (Look at how the sample was made, in README.txt.) What can't we use it to find out?
# TODO: count "party", "gender", "side" and "frontbench" in the same way

# --- Who speaks the most? ---
print(df["speaker"].value_counts().head(20))
# ∇ What do these people have in common? Look up any names you don't know.
# TODO: what are the most common debates ("major_heading")?

# --- Gender and party ---
print(pd.crosstab(df["gender"], df["party_main"]))

chi2, p, obs_exp = p4p.crosstab_stats(df, "gender", "party_main")
print(f"Chi-squared statistic: {chi2:.1f}")
print(f"P-value: {p}")
print("Observed / expected (above 1 = more than we'd expect by chance):")
print(obs_exp)
# ∇ Which party's speeches are most often by women, compared to chance? Which least?
# ∇ This counts speeches, not MPs. How could the two give different answers?
# TODO: compare "gender" and "frontbench"
