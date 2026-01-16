# Import pad_sequences to make all sequences the same length
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Example sequences with different lengths
sequences = [
    [1, 2],
    [1, 2, 3],
    [1, 2, 3, 4]
]

# Pad sequences so all have equal length
# padding='pre' means add zeros at the beginning
padded = pad_sequences(sequences, padding='pre')

# Print padded sequences
print(padded)
