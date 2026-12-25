"""Eğitilmiş modellerle yeni İngilizce müşteri yorumu sınıflandır."""
import argparse, json
import joblib
import numpy as np
from main import MODELS, LABELS, clean
def main():
    p=argparse.ArgumentParser()
    p.add_argument("text",nargs="?",help="İngilizce müşteri yorumu")
    args=p.parse_args()
    text=clean(args.text or input("İngilizce yorum gir: "))
    if not text:
        p.error("Boş yorum girilmez.")
    if not (MODELS/"tfidf.joblib").exists():
        p.error("Önce python main.py ile modelleri eğit.")
    X=joblib.load(MODELS/"tfidf.joblib").transform([text])
    for n in ["naive_bayes","logistic_regression","svm","random_forest"]:
        if (MODELS/(n+".joblib")).exists():
            pred=joblib.load(MODELS/(n+".joblib")).predict(X)[0]
            print(n,":",LABELS[pred])
    if (MODELS/"lstm.keras").exists():
        import tensorflow as tf
        from tensorflow import keras
        vocab=json.loads((MODELS/"lstm_vocab.json").read_text(encoding="utf-8"))
        v=keras.layers.TextVectorization(max_tokens=15000,output_mode="int",output_sequence_length=80)
        v.set_vocabulary(vocab)
        probs=keras.models.load_model(MODELS/"lstm.keras").predict(v(tf.constant([text])),verbose=0)[0]
        print("LSTM:",LABELS[int(np.argmax(probs))])
if __name__=="__main__":
    main()
