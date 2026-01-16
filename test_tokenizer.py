# Import Tokenizer class to convert words into numbers
from tensorflow.keras.preprocessing.text import Tokenizer

# Sample text that we want to process
text = "deep learning is fun"

# Create a tokenizer object
tokenizer = Tokenizer()

# Learn all the words from the text and assign numbers to them
tokenizer.fit_on_texts([text])

# Print dictionary where each word is mapped to a unique number
print("Word Index:", tokenizer.word_index)