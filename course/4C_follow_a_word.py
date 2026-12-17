# Pick one word and follow it: who says it, when, on which side, and what do they
# mean by it? (Workbook 4C)
#
# At each step, ask: is this about party, position (government or opposition),
# period, gender, or one MP?

import pandas as pd
import python4poets as p4p

pd.set_option("display.width", 160, "display.max_columns", None)

# TODO: your word, in lower case. Some to try: unemployment, privatisation,
# modernisation, deficit, climate, tory, page
WORD = "families"

df = p4p.load_hansard()

# --- Who uses it? ---
counts = p4p.count_word_over_time(df, WORD)
uses = counts[counts["count"] > 0]
print(f'"{WORD}" is used {uses["count"].sum():,} times, in {len(uses):,} speeches, by {uses["speaker"].nunique():,} MPs.')
print(uses["speaker"].value_counts().head(10))
# ∇ Is this a word of many MPs, or of a few?

# --- When, and on which side? ---
p4p.plot_word_over_time(df, WORD, color="party_main").save("4C_word_by_party.png", verbose=False)
p4p.plot_word_over_time(df, WORD, color="side").save("4C_word_by_side.png", verbose=False)
# ∇ Is there a rise, a fall, or a peak? Does it follow a party, or a side?

# --- Party, or position? (uses per million words) ---
table = counts.groupby(["party_main", "side"])[["count", "total"]].sum()
table["per_million"] = table["count"] / table["total"] * 1_000_000
print(table["per_million"].unstack().round(1))
# ∇ Read across: within one party, does it belong to government or opposition?
#   Read down: within one side, does it belong to a party?
# TODO: try "decade" and "side", or "gender" and "party_main"

# --- Read it ---
hits = p4p.kwic(df, WORD).sample(frac=1, random_state=1).head(15)
print(hits[["speaker", "party_main", "year", "left", "keyword", "right"]].to_string())
# ∇ Does it mean the same to everyone who uses it, on both sides, in every decade?

# Now write three sentences:
#   Claim:    what you'd defend about your word
#   Evidence: which table, plot or passage shows it
#   Doubt:    what else could explain it
