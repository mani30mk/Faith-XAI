
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

def build_model(input_shape):
    model = keras.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")]
    )
    return model

def train_model(model, X_train, y_train, X_test=None, y_test=None, epochs=20, batch_size=64, use_class_weight=True):
    """
    Trains the neural network model with class imbalance handling.
    If X_test and y_test are omitted, performs an 80/20 stratified split.
    """
    if X_test is None or y_test is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
    
    class_weight = None
    if use_class_weight:
        neg_count = float((y_train == 0).sum())
        pos_count = float((y_train == 1).sum())
        if pos_count > 0:
            class_weight = {0: 1.0, 1: neg_count / pos_count}

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    
    return history, X_train, X_test, y_train, y_test

def save_model(model, path="./models/black_box_loan_model.keras"):
    model.save(path)
    print("\n🔥 MODEL TRAINED SUCCESSFULLY")

def load_trained_model(path="./models/black_box_loan_model.keras"):
    return tf.keras.models.load_model(path)
