# Is it a party's word, or just what you say when you're in government?
# (Workbook 4A, part 2)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import python4poets as p4p

df = p4p.load_hansard()

# --- Government vs. opposition, whichever party was in power ---
result_side = p4p.distinctive_words_by_group(df, "side", "government", "opposition", min_texts=20)
p4p.plot_distinctive_words(result_side, by="g2").save("4A_government_opposition.png", verbose=False)
# ∇ How many of the "Conservative" words from the last script are here too?

# --- Conservative vs. Labour, only when in government ---
df_government = df[df["side"] == "government"]
result_government = p4p.distinctive_words_by_group(
    df_government, "party_main", "Conservative", "Labour", min_texts=20
)
p4p.plot_distinctive_words(result_government).save("4A_parties_in_government.png", verbose=False)
# ∇ What are these words about? Hint: when was Labour in government?

# TODO: do the same for the opposition.
# ∇ Which words are typical of Labour in all three comparisons (all speeches,
#   government only, opposition only)? Are those more convincing "party" words?
