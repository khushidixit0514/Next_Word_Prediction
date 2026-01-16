# Import Tokenizer to convert words into numbers
from tensorflow.keras.preprocessing.text import Tokenizer

# Given input sentence
text = "deep learning is a part"

# Create tokenizer object
tokenizer = Tokenizer()

# Learn the vocabulary from the text
tokenizer.fit_on_texts([text])

# Convert text into a list of numbers (tokens)
token_list = tokenizer.texts_to_sequences([text])[0]

# Empty list to store all generated sequences
sequences = []

# Generate input sequences for next word prediction
for i in range(1, len(token_list)):
    # Take words from start till i+1
    sequences.append(token_list[:i+1])

# Print all generated sequences
print("Generated Sequences:")
for seq in sequences:
    print(seq)
