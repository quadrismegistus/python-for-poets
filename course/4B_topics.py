# What does Parliament talk about? (Workbook 4B: a topic model)
#
# ∇ marks a question to think about. TODO marks something to change and run again.
#
# This uses 20,000 of the 96,000 speeches, chosen at random, so that it finishes
# quickly. The workbook on Colab uses all of them, so its topics differ a little.

import pandas as pd
import python4poets as p4p

pd.set_option("display.width", 200, "display.max_columns", None, "display.max_colwidth", 110)

df = p4p.load_hansard().sample(20_000, random_state=1).reset_index(drop=True)

# --- What the model sees: one speech as a "bag of words" ---
speech = df.loc[0, "txt"]
print(speech)
print(p4p.count_words(speech, stopwords="english").most_common(20))
# ∇ What is lost when a speech becomes a bag of words? What survives?

# --- Find 30 topics ---
model = p4p.topic_model(df, n_topics=30)
print(model.topics.to_string())
# ∇ Give each topic a name in a word or two. Which are about a subject? Which are
#   about procedure, or a way of speaking? Are there any you can't name?

# --- One topic: the one that "nhs" belongs to most ---
health = model.find_topic("nhs")
model.name_topic(health, "health")
print(model.top_texts(health, n=3)[["speaker", "year", "txt"]].to_string())
# ∇ Does "health" fit? What would be a better name?
# TODO: find the topic of another word, name it, and read its top speeches

# --- Topics typical of each party ---
result = model.distinctive_topics("party_main", "Conservative", "Labour")
p4p.plot_distinctive_words(result).save("4B_topics_by_party.png", verbose=False)
# ∇ Party, or position? Which of these might be about government and opposition?

# --- A topic over time ---
model.plot_over_time(health, color="party_main").save("4B_health_over_time.png", verbose=False)

# TODO: change n_topics to 10, then 60. Which topics merge, and which split apart?
# ∇ Is there a "right" number of topics?
