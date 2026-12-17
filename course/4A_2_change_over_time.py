# What share of speeches were made by women, year by year? And can we trust a column?
# (Workbook 4A, part 1)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import plotnine as p9
import python4poets as p4p

df = p4p.load_hansard()

# --- Speeches by women ---
# True for a woman's speech and False otherwise: the average is the share that are True.
df["by_woman"] = df["gender"] == "female"
women_by_year = df.groupby(["year", "party_main"])["by_woman"].mean().reset_index(name="share_by_women")

fig = (
    p9.ggplot(women_by_year, p9.aes(x="year", y="share_by_women", color="party_main"))
    + p9.geom_point()
    + p9.geom_smooth(method="lowess", span=0.3, se=False)
)
fig.save("4A_women_by_year.png", verbose=False)
# ∇ What happens to Labour in 1997? (Look up "all-women shortlists".)
# ∇ Why do the points for the SNP and "Other" jump around so much more?

# --- Speeches by frontbenchers ---
frontbench_by_year = df.groupby(["year", "side"])["frontbench"].mean().reset_index(name="share_frontbench")

fig = (
    p9.ggplot(frontbench_by_year, p9.aes(x="year", y="share_frontbench", color="side"))
    + p9.geom_point()
    + p9.geom_smooth(method="lowess", span=0.3, se=False)
)
fig.save("4A_frontbench_by_year.png", verbose=False)
# ∇ The opposition's share rises from about one speech in eight to more than half.
#   Is that a change in how Parliament works, or in the data?
#   (Parliament's records of shadow posts are much less complete before about 2000.)

# TODO: plot the average "word_count" by year, colored by a column of your choice
