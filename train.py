import json
import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Download NLTK data
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

# Load intents file
with open("intent.json", "r") as file:
    data = json.load(file)

sentences = []
labels = []

# Extract patterns and tags
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        words = nltk.word_tokenize(pattern.lower())
        words = [lemmatizer.lemmatize(word) for word in words]
        sentences.append(" ".join(words))
        labels.append(intent["tag"])

# Tokenization
vocab_size = 1000
tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)

# Padding
max_len = 20
x_train = pad_sequences(sequences, maxlen=max_len, padding="post")

# Label Encoding (Stable order)
label_map = {}
for idx, label in enumerate(sorted(set(labels))):
    label_map[label] = idx

y_train = np.array([label_map[label] for label in labels])

# Build Model
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=64, input_length=max_len))
model.add(LSTM(64))
model.add(Dense(len(label_map), activation="softmax"))

# Compile
model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# Train
model.fit(x_train, y_train, epochs=200, verbose=1)

# Save Model & Files
model.save("farmer_chatbot_model.keras")
pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))
pickle.dump(label_map, open("label_map.pkl", "wb"))

print("✅ Training Complete!")
