import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# Loading MNIST dataset- each image is 28x28 pixels (grayscale)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize the pixel values 
x_test = x_test / 255.0

# Display one sample image
plt.imshow(x_train[0], cmap='gray')
plt.title(f"Label: {y_train[0]}")
plt.show()

# Build the model
model = keras.Sequential([
    # Flatten 28x28 images into a 1D vector (784 neurons)
    keras.layers.Flatten(input_shape=(28, 28)),

    # Hidden layer with 128 neurons and ReLU activation
    keras.layers.Dense(128, activation='relu'),

    # Output layer with 10 neurons (digits 0–9)
    # Softmax gives probabilities for each class
    keras.layers.Dense(10, activation='softmax')
])


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(x_train, y_train, epochs=5)

# Evaluate the model on test data
test_loss, test_acc = model.evaluate(x_test, y_test)

print(f"\nTest Accuracy: {test_acc:.4f}")

# Make predictions
predictions = model.predict(x_test)

# Show prediction for first test image
plt.imshow(x_test[0], cmap='gray')
plt.title(f"Predicted: {predictions[0].argmax()}, Actual: {y_test[0]}")
plt.show()
