"""E-ticaret müşteri yorumları: ortak test setinde beş sınıflandırıcı."""
import argparse
import json
import os
import re
import time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "reviews.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SEED = 42
LABELS = ["Olumsuz", "Nötr", "Olumlu"]
N = [0, 1, 2]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

def clean(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())

def load_data():
    if not DATA.exists():
        raise FileNotFoundError("data/reviews.csv bulunamadı. Kaggle CSV dosyasını bu konuma koy.")
    raw = pd.read_csv(DATA)
    if not {"Review Text", "Rating"}.issubset(raw.columns):
        raise ValueError("CSV dosyasında Review Text ve Rating sütunları bulunmalı.")
    df = raw[["Review Text", "Rating"]].dropna().copy()
    df = df[df["Rating"].isin([1, 2, 3, 4, 5])]
    df["text"] = df["Review Text"].map(clean)
    df = df[df["text"].str.len() > 0]
    df["label"] = df["Rating"].map({1:0, 2:0, 3:1, 4:2, 5:2})
    valid = len(df)
    # Aynı yorum farklı etiketlerle kayıtlıysa belirsiz örnekleri çıkar.
    ambiguous = df.groupby("text")["label"].transform("nunique") > 1
    conflicts = int(ambiguous.sum())
    df = df.loc[~ambiguous].drop_duplicates("text").reset_index(drop=True)
    meta = {"raw_rows":len(raw), "missing_review":int(raw["Review Text"].isna().sum()),
            "valid_rows_before_dedup":valid, "conflicting_rows_removed":conflicts,
            "duplicates_removed":valid-conflicts-len(df), "clean_rows":len(df),
            "class_counts":{LABELS[i]:int((df.label==i).sum()) for i in N}}
    return df, meta

def train(epochs, skip_lstm):
    RESULTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    df, meta = load_data()
    # Ortak, tabakalı bölme: %70 eğitim, %10 doğrulama, %20 test.
    x_train, x_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=.2, random_state=SEED, stratify=df.label)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=.125, random_state=SEED, stratify=y_train)
    meta["split"] = {"train":len(x_train), "validation":len(x_val), "test":len(x_test)}
    meta["seed"] = SEED
    (RESULTS/"data_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    plt.figure(figsize=(7,4))
    plt.bar(LABELS,[meta["class_counts"][n] for n in LABELS],color=["#d46c69","#e8b95e","#489e8d"])
    plt.title("Temizlenmiş veri setinde duygu sınıfları"); plt.ylabel("Yorum sayısı")
    plt.tight_layout(); plt.savefig(RESULTS/"sentiment_distribution.png",dpi=180); plt.close()

    # TF-IDF yalnız eğitim metinlerinden öğrenilir; puanlar model girdisi değildir.
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=20000, sublinear_tf=True)
    X_train = vec.fit_transform(x_train)
    X_test = vec.transform(x_test)
    joblib.dump(vec, MODELS/"tfidf.joblib",compress=3)
    models = {
        "Çoğunluk (referans)":DummyClassifier(strategy="most_frequent"),
        "Naive Bayes":MultinomialNB(alpha=.5, fit_prior=False),
        "Logistic Regression":LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        "SVM":LinearSVC(class_weight="balanced", random_state=SEED, max_iter=5000),
        "Random Forest":RandomForestClassifier(n_estimators=100, max_depth=40,
                  min_samples_leaf=2,class_weight="balanced_subsample",n_jobs=4,random_state=SEED)
    }
    rows, matrices, preds = [], {}, {}
    def record(name, pred, seconds):
        p,r,f,_ = precision_recall_fscore_support(y_test,pred,labels=N,average="macro",zero_division=0)
        _,_,wf,_ = precision_recall_fscore_support(y_test,pred,labels=N,average="weighted",zero_division=0)
        row={"Model":name,"Accuracy":accuracy_score(y_test,pred),"Macro Precision":p,
             "Macro Recall":r,"Macro F1":f,"Weighted F1":wf,"Süre (sn)":seconds}
        rows.append(row); matrices[name]=confusion_matrix(y_test,pred,labels=N)
        preds[name]=pred
        key = name.lower().replace(" ","_").replace("(","").replace(")","").replace("ç","c").replace("ğ","g")
        (RESULTS/f"report_{key}.txt").write_text(classification_report(y_test,pred,labels=N,
            target_names=LABELS,zero_division=0),encoding="utf-8")
        pd.DataFrame(rows).to_csv(RESULTS/"model_results.csv",index=False,encoding="utf-8-sig")
        print(f"{name}: Accuracy={row['Accuracy']:.4f}, Macro F1={f:.4f}",flush=True)
    for name, model in models.items():
        print("Eğitiliyor:",name,flush=True)
        start=time.perf_counter()
        model.fit(X_train,y_train)
        pred=model.predict(X_test)
        record(name,pred,time.perf_counter()-start)
        if not isinstance(model,DummyClassifier):
            joblib.dump(model,MODELS/(name.lower().replace(" ","_")+".joblib"),compress=3)
    if not skip_lstm:
        from lstm_model import fit_lstm
        start=time.perf_counter()
        pred=fit_lstm(x_train, y_train, x_val, y_val, x_test, epochs, MODELS, RESULTS)
        record("LSTM",pred,time.perf_counter()-start)

    table=pd.DataFrame(rows).sort_values("Macro F1",ascending=False)
    table.to_csv(RESULTS/"model_results.csv",index=False,encoding="utf-8-sig")
    plt.figure(figsize=(10,5))
    pos=np.arange(len(table)); width=.35
    plt.bar(pos-width/2,table["Accuracy"],width,label="Accuracy",color="#489e8d")
    plt.bar(pos+width/2,table["Macro F1"],width,label="Macro F1",color="#d88b61")
    plt.xticks(pos,table.Model,rotation=20,ha="right"); plt.ylim(0,1)
    plt.ylabel("Skor (0–1)"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS/"model_comparison.png",dpi=180); plt.close()
    fig, axes=plt.subplots(2,3,figsize=(14,8))
    for ax,(name,matrix) in zip(axes.flat,matrices.items()):
        ConfusionMatrixDisplay(matrix,display_labels=LABELS).plot(ax=ax,colorbar=False,cmap="Blues")
        ax.set_title(name); ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    for ax in list(axes.flat)[len(matrices):]: ax.axis("off")
    fig.tight_layout(); fig.savefig(RESULTS/"confusion_matrices.png",dpi=180); plt.close(fig)
    pred_table=pd.DataFrame({"satir":x_test.index,"gercek":y_test.to_numpy()})
    for name,pred in preds.items(): pred_table[name]=pred
    pred_table.to_csv(RESULTS/"test_predictions.csv",index=False,encoding="utf-8-sig")
    print("\nSonuçlar:\n",table.to_string(index=False),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--skip-lstm",action="store_true",help="Sadece klasik modelleri çalıştır.")
    args=parser.parse_args()
    train(args.epochs,args.skip_lstm)
