import pandas as pd

data = [
    ("I feel fantastic today!", "joy"),
    ("This is the worst day of my life.", "sadness"),
    ("I'm furious that this happened!", "anger"),
    ("I am terrified of the dark", "fear"),
    ("Wow, that's amazing news!", "surprise"),
    ("I love this song", "love"),
    ("I don't care either way.", "neutral"),
    ("That broke my heart", "sadness"),
    ("I can't stop smiling", "joy"),
    ("I'm so disappointed", "sadness"),("I feel happy today", "joy")
]

df = pd.DataFrame(data, columns=["text", "emotion"])
df.to_csv("sample_emotion_data.csv", index=False)

print("Saved sample_emotion_data.csv")
