import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load trained model
model = tf.keras.models.load_model("model/next_word_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Get max sequence length
max_seq_len = model.input_shape[1] + 1

print("🔮 Next Word Prediction Model Ready!")
print("Type 'exit' to quit.\n")

while True:
    text = input("Enter text: ").lower()

    if text == "exit":
        break

    # Convert text to sequence
    token_list = tokenizer.texts_to_sequences([text])[0]

    if len(token_list) == 0:
        print("⚠️ Words not in vocabulary")
        continue

    token_list = pad_sequences(
        [token_list],
        maxlen=max_seq_len - 1,
        padding='pre'
    )

    # Predict next word
    predicted_probs = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(predicted_probs)

    # Convert index to word
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            print("👉 Predicted next word:", word)
            break
