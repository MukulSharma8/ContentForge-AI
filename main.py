import tkinter as tk
from tkinter import scrolledtext
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load model once
generator = pipeline("text-generation", model="gpt2")

def generate_text(topic):
    prompt = f"Write a short paragraph and a caption about {topic}:\n"

    result = generator(
        prompt,
        max_new_tokens=80,
        temperature=0.7,
        truncation=True,
        pad_token_id=50256
    )

    return result[0]['generated_text']


def similarity_score(text1, text2):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([text1, text2])
    return cosine_similarity(vectors[0], vectors[1])[0][0]


def run_generation():
    topic = topic_entry.get()

    if not topic:
        return

    output1 = generate_text(topic)
    output2 = generate_text(topic)

    text1_box.delete(1.0, tk.END)
    text2_box.delete(1.0, tk.END)

    text1_box.insert(tk.END, output1)
    text2_box.insert(tk.END, output2)

    score = similarity_score(output1, output2)
    score_label.config(text=f"Similarity Score: {score:.4f}")


# GUI setup
root = tk.Tk()
root.title("AI Content Generator")
root.geometry("800x600")

# Topic input
tk.Label(root, text="Enter Topic:", font=("Arial", 12)).pack(pady=5)
topic_entry = tk.Entry(root, width=50)
topic_entry.pack(pady=5)

# Generate button
generate_btn = tk.Button(root, text="Generate Content", command=run_generation)
generate_btn.pack(pady=10)

# Output boxes
tk.Label(root, text="Generated Text 1").pack()
text1_box = scrolledtext.ScrolledText(root, height=8, wrap=tk.WORD)
text1_box.pack(padx=10, pady=5, fill="both")

tk.Label(root, text="Generated Text 2").pack()
text2_box = scrolledtext.ScrolledText(root, height=8, wrap=tk.WORD)
text2_box.pack(padx=10, pady=5, fill="both")

# Similarity score
score_label = tk.Label(root, text="Similarity Score: ", font=("Arial", 12))
score_label.pack(pady=10)

# Run app
root.mainloop()