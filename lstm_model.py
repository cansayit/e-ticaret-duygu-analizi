"""LSTM: sıralı kelime bilgisi + öğrenilebilir embedding."""
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

def fit_lstm(x_train,y_train,x_val,y_val,x_test,epochs,models,results):
    tf.keras.utils.set_random_seed(42)
    # Kelime sözlüğü yalnız eğitim verisine bakarak oluşturulur.
    vectorizer=keras.layers.TextVectorization(max_tokens=15000,
            output_mode="int", output_sequence_length=80, name="text_vectorization")
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(x_train.tolist()).batch(128))
    def encode(text):
        return vectorizer(tf.constant(text.tolist())).numpy()
    X_train,X_val,X_test=map(encode,[x_train,x_val,x_test])
    model=keras.Sequential([
        keras.Input(shape=(80,),dtype="int64"),
        keras.layers.Embedding(vectorizer.vocabulary_size(),64,mask_zero=True),
        keras.layers.LSTM(48),
        keras.layers.Dropout(.25),
        keras.layers.Dense(32,activation="relu"),
        keras.layers.Dense(3,activation="softmax")
    ],name="Duygu_LSTM")
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    classes=np.arange(3)
    weights=dict(zip(classes,compute_class_weight(class_weight="balanced",
                  classes=classes,y=y_train.to_numpy())))
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,
                                             restore_best_weights=True)]
    history=model.fit(X_train,y_train.to_numpy(),validation_data=(X_val,y_val.to_numpy()),
                      epochs=epochs,batch_size=128,class_weight=weights,callbacks=callbacks,verbose=2)
    inference_model = keras.models.clone_model(model)
    inference_model.set_weights(model.get_weights())
    inference_model.save(models/"lstm.keras")
    (models/"lstm_vocab.json").write_text(json.dumps(vectorizer.get_vocabulary(),ensure_ascii=False),encoding="utf-8")
    hist=pd.DataFrame(history.history)
    hist.to_csv(results/"lstm_history.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axes,["loss","accuracy"]):
        ax.plot(hist.index+1,hist[key],label="Eğitim")
        ax.plot(hist.index+1,hist["val_"+key],label="Doğrulama")
        ax.set_title(key); ax.set_xlabel("Epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(results/"lstm_training.png",dpi=180); plt.close(fig)
    return model.predict(X_test,batch_size=256,verbose=0).argmax(axis=1)
