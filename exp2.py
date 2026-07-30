from transformers import pipeline

# Sentiment Analysis
sentiment = pipeline("sentiment-analysis")

text = "The Generative AI workshop was extremely informative and useful."

result = sentiment(text)

print("Sentiment Analysis")
print(result)

print("\n-------------------------\n")

# Document Classification
classifier = pipeline("zero-shot-classification")

document = """
Artificial Intelligence and Machine Learning are transforming
industries through automation and intelligent decision-making.
"""

labels = [
    "Technology",
    "Sports",
    "Politics",
    "Entertainment"
]

result = classifier(document, labels)

print("Document Classification")
print(result)