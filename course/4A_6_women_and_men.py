# Do women and men in Parliament use different words? Or is it the period?
# (Workbook 4A, part 2)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import python4poets as p4p

df = p4p.load_hansard()

# --- All years ---
# Women made few of the speeches in the 1980s and many more recently,
# so anything that changed over time will look "female".
result = p4p.distinctive_words_by_group(df, "gender", "female", "male", min_texts=20)
p4p.plot_distinctive_words(result, by="g2").save("4A_women_men.png", verbose=False)
# ∇ Which of these words might be about gender, and which about period?

# --- Only since 2010 ---
df_since_2010 = df[df["year"] >= 2010]
result_since_2010 = p4p.distinctive_words_by_group(df_since_2010, "gender", "female", "male", min_texts=20)
p4p.plot_distinctive_words(result_since_2010, by="g2").save("4A_women_men_since_2010.png", verbose=False)
# ∇ What's left? Are the differences in topic, in style (how people argue), or both?

# TODO: women MPs since 2010 are more often Labour than Conservative. Compare
# women and men within one party: df_since_2010[df_since_2010["party_main"] == "Labour"]
