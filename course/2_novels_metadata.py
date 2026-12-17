# What can a spreadsheet about 450 novels tell us, before we read any of them?
# (Workbook 2. Uses only the spreadsheet: you don't need the zip of novels.)
#
# ∇ marks a question to think about. TODO marks something to change and run again.

import pandas as pd
import plotnine as p9
from scipy.stats import chi2_contingency

pd.set_option("display.width", 160, "display.max_columns", None)

df = pd.read_csv("p4p_data/novels_metadata.csv")
print(df.head(10))

# --- How many novels of each kind? ---
print(df["gender"].value_counts())
print(df["language"].value_counts())
# TODO: do the same for "person" (first-person or third-person narration)

# --- Is the gender of the author related to the language? ---
table = pd.crosstab(df["gender"], df["language"])
print(table)

chi2, p, dof, expected = chi2_contingency(table)
print(f"Chi-squared statistic: {chi2:.1f}")
print(f"P-value: {p:.2g}")
print("Observed / expected (above 1 = more than we'd expect by chance):")
print(table / expected)
# TODO: change "language" to "person" above. Is gender related to narration?

# --- Did novels get longer? (length is in words) ---
fig = (
    p9.ggplot(df, p9.aes(x="year", y="length", color="language"))
    + p9.geom_point()
    + p9.geom_smooth(method="lowess", se=False)
)
fig.save("2_length_by_year.png", verbose=False)
# TODO: color by "person" instead. Then add this line inside the brackets:
#     + p9.facet_wrap("gender")

# --- How many novels from each decade? ---
df["decade"] = df["year"] // 10 * 10
by_decade = df.groupby(["decade", "language"]).size().reset_index(name="count")
print(by_decade.sort_values("count", ascending=False).head(10))

fig = p9.ggplot(by_decade, p9.aes(x="decade", y="count", color="language")) + p9.geom_point() + p9.geom_line()
fig.save("2_novels_by_decade.png", verbose=False)
# ∇ Does this plot show how many novels were written, or how many were collected?
