from transformers import pipeline

generator = pipeline(
    task="text2text-generation",
    model="google/flan-t5-base"
)

def generate(prompt):
    result = generator(
        prompt,
        max_new_tokens=200,
        do_sample=False
    )
    return result[0]["generated_text"]

print("PROMPT ENGINEERING APPLICATION")

# Content Generation
content = """
Role: You are an experienced AI teacher.

Task:
Write a simple introduction to Generative AI.

Use simple English.
Give five sentences.
Mention two applications.
"""

print("\nCONTENT GENERATION")
print(generate(content))

# Reasoning
reason = """
A college conducted a workshop for 120 students.
85 completed it.

How many students did not complete it?
Explain.
"""

print("\nREASONING")
print(generate(reason))

# Email
email = """
Write a formal email informing students about
a Generative AI lab on Friday at 10 AM.

Keep it professional.
"""

print("\nEMAIL")
print(generate(email))

# Action Items
meeting = """
Arun will prepare the dataset by Monday.
Priya will test the chatbot by Wednesday.
Rahul will prepare the final presentation.
"""

prompt = f"""
Extract action items.

{meeting}
"""

print("\nACTION ITEMS")
print(generate(prompt))