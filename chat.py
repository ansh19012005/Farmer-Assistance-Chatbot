import json
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("farmer_chatbot_model.keras")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
label_map = pickle.load(open("label_map.pkl", "rb"))

with open("intent.json") as file:
    data = json.load(file)

reverse_map = {v: k for k, v in label_map.items()}

print("🌾 Farmer Assistance Chatbot is running!")
print("Type 'quit' to exit")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        print("Bot: Happy farming! 🌱")
        break

    sequence = tokenizer.texts_to_sequences([user_input])
    padded = pad_sequences(sequence, maxlen=20, padding="post")

    prediction = model.predict(padded)
    tag = reverse_map[np.argmax(prediction)]

    for intent in data["intents"]:
        if intent["tag"] == tag:
            print("Bot:", np.random.choice(intent["responses"]))
