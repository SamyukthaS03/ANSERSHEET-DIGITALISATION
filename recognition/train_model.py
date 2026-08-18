"""
train_model.py
---------------
OPTIONAL script to train the isolated digit recognizer used by
char_recognizer.py. Not required to run the prototype - the app works
without it (see the heuristic fallback in char_recognizer.py) - but
running this once gives you a real, working MNIST classifier for the
demo.

Requires internet access on the machine you run this on (Keras
downloads the MNIST dataset the first time). Takes ~2-5 minutes on CPU.

Usage:
    python recognition/train_model.py

For a closer match to the project brief (letters, not just digits) you
can swap `tf.keras.datasets.mnist` for the EMNIST "balanced" split via
the `emnist` pip package - the training loop below stays the same,
only the data-loading section changes.
"""
import os

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_model")
MODEL_PATH = os.path.join(MODEL_DIR, "mnist_cnn.h5")


def main():
    import tensorflow as tf
    from tensorflow.keras import layers, models

    print("Loading MNIST dataset (downloads on first run)...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    print("Training (3 epochs - enough for a demo, not a benchmark)...")
    model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print("Restart the backend so char_recognizer.py picks up the new model.")


if __name__ == "__main__":
    main()
