# Import NumPy for numerical operations (arrays, math functions, etc.)
import numpy as np

# Import TensorFlow for building and training neural networks
import tensorflow as tf

# Import Sequential model – a linear stack of layers
from tensorflow.keras.models import Sequential

# Import layers:
# Embedding: to convert words (numbers) into dense vectors
# LSTM: Long Short-Term Memory layer for sequence modeling
# Dense: fully connected layer for output prediction
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Import Tokenizer to convert text into sequences of numbers
from tensorflow.keras.preprocessing.text import Tokenizer

# Import pad_sequences to make all sequences the same length
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Import pickle to save/load Python objects (like the tokenizer)
import pickle


# 1. Load dataset
with open("data/text.txt", "r") as file:
    text = file.read().lower()

# 2. Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1
print("Total words:", total_words)

# 3. Create input sequences
input_sequences = []

for line in text.split("\n"):
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        input_sequences.append(token_list[:i + 1])

# 4. Padding
max_seq_len = max(len(seq) for seq in input_sequences)
input_sequences = pad_sequences(input_sequences, maxlen=max_seq_len, padding='pre')

# 5. Split into X and y
X = input_sequences[:, :-1]
y = input_sequences[:, -1]

y = tf.keras.utils.to_categorical(y, num_classes=total_words)

# 6. Build model
model = Sequential()
model.add(Embedding(total_words, 64, input_length=max_seq_len - 1))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# 7. Train model
model.fit(X, y, epochs=300, verbose=1)

# 8. Save model and tokenizer
model.save("model/next_word_model.h5")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("✅ Training complete. Model & tokenizer saved.")
