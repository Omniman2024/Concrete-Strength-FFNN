import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, r2_score


def set_seeds(seed=42):
    """Sets NumPy and TensorFlow random seeds"""
    np.random.seed(seed)
    tf.random.set_seed(seed)

def build_ffnn(input_dim, n_hidden_layers=1, hidden_units=8, l2_reg=5e-4, learning_rate=1e-3):
    """Builds and compiles a tanh feed-forward neural network with L2 regularization and Adam"""
    layers = [tf.keras.Input(shape=(input_dim,))]
    for i in range(1, n_hidden_layers + 1):
        layers.append(tf.keras.layers.Dense(hidden_units,activation="tanh",kernel_regularizer=tf.keras.regularizers.l2(l2_reg),name=f"hidden_{i}"))
    layers.append(tf.keras.layers.Dense(1, activation="linear", name="output"))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),loss="mse",metrics=["mae"])
    return model

def warm_start_model(target_model, source_model):
    """Copies trained hidden-layer weights from a shallower source model into target_model"""
    source_layers = {layer.name: layer for layer in source_model.layers}
    copied = []
    for layer in target_model.layers:
        if layer.name.startswith("hidden_") and layer.name in source_layers:
            src_weights = source_layers[layer.name].get_weights()
            tgt_weights = layer.get_weights()
            if len(src_weights) == len(tgt_weights) and all(sw.shape == tw.shape for sw, tw in zip(src_weights, tgt_weights)):
                layer.set_weights(src_weights)
                copied.append(layer.name)
    return copied

def train_ffnn(model,X_train,y_train,X_test,y_test,epochs=1500,batch_size=64,verbose=0):
    """Trains the FFNN and returns the final train/test metrics"""
    history = model.fit(X_train,y_train,validation_data=(X_test, y_test),epochs=epochs,batch_size=batch_size,verbose=verbose)
    y_train_pred = model.predict(X_train, verbose=0).ravel()
    y_test_pred = model.predict(X_test, verbose=0).ravel()
    metrics = {"train_mae": float(mean_absolute_error(y_train, y_train_pred)),"test_mae": float(mean_absolute_error(y_test, y_test_pred)),"train_r2": float(r2_score(y_train, y_train_pred)),"test_r2": float(r2_score(y_test, y_test_pred))}
    return history.history, metrics

def save_model_fresh(model, filepath):
    """Deletes any existing saved model at filepath and saves the Keras model"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    model.save(filepath)