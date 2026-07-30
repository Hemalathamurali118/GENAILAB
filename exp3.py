from transformers import pipeline

# Summarization
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

text = """
Artificial Intelligence is transforming many industries by enabling
machines to perform tasks that normally require human intelligence.
It is widely used in healthcare, education, manufacturing, finance,
transportation, and cybersecurity. AI systems can analyze large
amounts of data, identify patterns, make predictions, and support
intelligent decision-making. Generative AI is a branch of Artificial
Intelligence that can create new content such as text, images, audio,
video, and computer programs.
"""

summary = summarizer(
    text,
    max_length=60,
    min_length=20,
    do_sample=False
)

print("Summary")
print(summary[0]["summary_text"])

print("\n-------------------------\n")

# Question Answering
qa = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

context = """
Generative Artificial Intelligence is a type of Artificial Intelligence
that can create new content such as text, images, audio, video,
and computer programs.
"""

question = "What type of content can Generative AI create?"

answer = qa(
    question=question,
    context=context
)

print("Answer:", answer["answer"])
print("Confidence:", round(answer["score"],3))
