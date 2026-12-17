# What does a minister (or shadow minister) sound like? And a backbencher?
# (Workbook 4A, part 2)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import python4poets as p4p

df = p4p.load_hansard()
df["bench"] = df["frontbench"].map({True: "frontbench", False: "backbench"})

# Only since 1997, when the record of posts is good (see 4A_2_change_over_time.py).
df_since_1997 = df[df["year"] >= 1997]

result = p4p.distinctive_words_by_group(df_since_1997, "bench", "frontbench", "backbench", min_texts=20)
p4p.plot_distinctive_words(result, by="g2").save("4A_frontbench_backbench.png", verbose=False)
# ∇ What are backbenchers asking for, and on whose behalf?

# --- Read a backbench word in context ---
backbench = df_since_1997[df_since_1997["bench"] == "backbench"]
hits = p4p.kwic(backbench, "page").sample(20, random_state=1)
print(hits[["speaker", "year", "left", "keyword", "right"]].to_string())
# ∇ Why would a backbencher say "page"?
# TODO: try another word from the plot
