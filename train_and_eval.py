import os
import re
import sqlite3
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sentence_transformers import SentenceTransformer

from analyzer import BAD_TRIGGERS, GOOD_TRIGGERS


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "instagram_data.db")

EXPERT_MAP = {
    "хватит уже этих угроз хочется спокойно жить": "Негатив",
    "в прошлом году после мероприятия разъехаться было невозможно": "Негатив",
    "опять эти показушные мероприятия": "Негатив",
    "опять все перекроют и народ час стоять будет в пробках": "Негатив",
    "опять сотрудников не хватит как всегда": "Негатив",
    "надеюсь реальные меры а не для галочки": "Негатив",
    "надеюсь хоть в этот раз без бардака обойдется": "Негатив",
    "все для галочки а толку ноль": "Негатив",
    "сколько уже этих мероприятий а организация хромает": "Негатив",
    "обычный пиар а не реальная работа": "Негатив",
    "информация есть а конкретики ноль когда точные схемы": "Негатив",
    "люди боятся и это нормально в нынешних условиях": "Нейтрально",
    "терроризм надо жестко пресекать без всяких разговоров": "Нейтрально",
    "сколько примерно займет время на вход": "Нейтрально",
    "осуждаю любые проявления экстремизма и насилия": "Нейтрально",
    "пусть лучше перестрахуются чем потом разгребать": "Нейтрально",
    "слава богу что есть кто следит за порядком": "Позитив",
    "молодцы что обеспечивают порядок спасибо сотрудникам": "Позитив",
    "информация полезная спасибо": "Позитив",
    "отличная организация видно что готовятся серьезно": "Позитив",
    "спасибо полиции за работу на мероприятиях": "Позитив",
}

RU2ID = {"Нейтрально": 0, "Позитив": 1, "Негатив": 2}
ID2RU = {0: "Нейтрально", 1: "Позитив", 2: "Негатив"}


def norm_key(text: str) -> str:
    t = re.sub(r"[^а-яa-z0-9 ]", " ", str(text).lower().replace("ё", "е"))
    return re.sub(r"\s+", " ", t).strip()


class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def build_control_test(val_df: pd.DataFrame) -> pd.DataFrame:
    paraphrases = [
        ("Очередная показуха ради отчёта, реального толку никакого.", "Негатив"),
        ("Вечно всё заблокируют и водители будут часами стоять в заторах.", "Негатив"),
        ("Персонала опять недостаточно, организация хромает на обе ноги.", "Негатив"),
        ("В прошлый раз уехать с площади после концерта было нереально.", "Негатив"),
        ("Никакой конкретики в посте, где карты перекрытий и выходов?", "Негатив"),
        ("Сплошной самопиар вместо настоящей подготовки к празднику.", "Негатив"),
        ("Устали от постоянных угроз, хочется спокойствия в городе.", "Негатив"),
        ("Боюсь, что снова начнётся неразбериха и давка на входе.", "Негатив"),
        ("Ну спасибо за такую 'отличную' организацию, стояли час на морозе!", "Негатив"),
        ("Надеюсь, предпримут настоящие шаги, а не отписки для отчётности.", "Негатив"),
        ("Опять всё перекроют, добраться домой невозможно 😡", "Негатив"),
        ("Хватит показухи, дайте людям нормально пройти без очередей!", "Негатив"),
        ("Ужасно организован разъезд, транспорт не ходит.", "Негатив"),
        ("Бесит, что схемы проезда публикуют в последний момент.", "Негатив"),
        ("Каждый год одно и то же — бардак и нехватка охраны.", "Негатив"),
        ("Подскажите, пожалуйста, сколько минут займёт досмотр на рамках?", "Нейтрально"),
        ("Естественно, что в текущей ситуации люди испытывают тревогу.", "Нейтрально"),
        ("Любые проявления насилия и радикализма нужно пресекать по закону.", "Нейтрально"),
        ("Пускай лучше усилят контроль заранее, чем потом решать последствия.", "Нейтрально"),
        ("Во сколько начинается запуск зрителей на площадку?", "Нейтрально"),
        ("Экстремизм и угрозы недопустимы ни при каких обстоятельствах.", "Нейтрально"),
        ("Тревожность горожан в нынешней обстановке вполне объяснима.", "Нейтрально"),
        ("Будет ли работать ближайшая станция метро после 22:00?", "Нейтрально"),
        ("Жесткие меры против терроризма необходимы без лишних споров.", "Нейтрально"),
        ("Уточните, с какой стороны открыт главный вход для гостей.", "Нейтрально"),
        ("Огромная благодарность сотрудникам за охрану правопорядка!", "Позитив"),
        ("Очень полезный пост, всё подробно и понятно расписали, благодарю.", "Позитив"),
        ("Хорошо, что есть специалисты, которые следят за безопасностью.", "Позитив"),
        ("Видна серьёзная подготовка, молодцы организаторы!", "Позитив"),
        ("Спасибо правоохранителям за спокойную и слаженную работу 👍", "Позитив"),
        ("Радует, что всё продумано заранее, отличная работа служб!", "Позитив"),
        ("Благодарим патрули за порядок на массовых гуляниях ❤️", "Позитив"),
        ("Информация вовремя и по делу, спасибо авторам поста.", "Позитив"),
        ("Ребята молодцы, обеспечивают безопасность на высшем уровне!", "Позитив"),
        ("Слава богу, порядок под контролем, можно идти спокойно.", "Позитив"),
    ] * 6
    para_df = pd.DataFrame(paraphrases, columns=["comment_text", "gold_sentiment"])
    sample_val = val_df[["comment_text", "gold_sentiment"]].sample(150, random_state=42)
    return pd.concat([para_df, sample_val], ignore_index=True)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM comments", conn)
    conn.close()

    df["norm_text"] = df["comment_text"].apply(norm_key)
    df["gold_sentiment"] = df["norm_text"].map(EXPERT_MAP)
    df_eval = df.dropna(subset=["gold_sentiment"]).copy().reset_index(drop=True)

    train_df, val_df = train_test_split(
        df_eval, test_size=0.2, stratify=df_eval["gold_sentiment"], random_state=42
    )
    test_df = build_control_test(val_df)

    x_train = train_df["comment_text"].astype(str).tolist()
    y_train = [RU2ID[y] for y in train_df["gold_sentiment"]]
    x_test = test_df["comment_text"].astype(str).tolist()
    y_test = test_df["gold_sentiment"].tolist()

    model_name = "blanchefort/rubert-base-cased-sentiment"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ft_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

    train_enc = tokenizer(x_train, truncation=True, padding=True, max_length=96)
    train_ds = TextDataset(train_enc, y_train)

    args = TrainingArguments(
        output_dir="./my_trained_model",
        num_train_epochs=6,
        per_device_train_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        save_strategy="no",
        report_to="none",
    )
    trainer = Trainer(model=ft_model, args=args, train_dataset=train_ds)
    trainer.train()
    ft_model.save_pretrained("./my_trained_model")
    tokenizer.save_pretrained("./my_trained_model")

    results = []

    def add_result(name, y_true, y_pred, elapsed):
        acc = accuracy_score(y_true, y_pred)
        pm, rm, f1m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        _, _, f1w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        results.append({
            "Модель": name,
            "Accuracy": round(acc, 4),
            "Precision": round(pm, 4),
            "Recall": round(rm, 4),
            "F1 (macro)": round(f1m, 4),
            "F1 (weighted)": round(f1w, 4),
            "Время (мс/комм.)": round((elapsed / len(y_true)) * 1000, 2),
        })

    t0 = time.time()
    pred_lex = [
        "Негатив" if any(w in t.lower() for w in BAD_TRIGGERS)
        else ("Позитив" if any(w in t.lower() for w in GOOD_TRIGGERS) else "Нейтрально")
        for t in x_test
    ]
    add_result("1. Словарный метод", y_test, pred_lex, time.time() - t0)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    x_tr_v = vec.fit_transform(x_train)
    x_te_v = vec.transform(x_test)
    y_tr_str = train_df["gold_sentiment"].tolist()

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(x_tr_v, y_tr_str)
    t0 = time.time()
    add_result("2. TF-IDF + LogisticRegression", y_test, lr.predict(x_te_v), time.time() - t0)

    svm = LinearSVC(class_weight="balanced", random_state=42).fit(x_tr_v, y_tr_str)
    t0 = time.time()
    add_result("3. TF-IDF + LinearSVC", y_test, svm.predict(x_te_v), time.time() - t0)

    base_model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
    t0 = time.time()
    pred_base = []
    with torch.no_grad():
        for i in range(0, len(x_test), 64):
            enc = tokenizer(x_test[i:i + 64], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            pred_base.extend([ID2RU[int(p)] for p in base_model(**enc).logits.argmax(dim=-1).cpu().numpy()])
    add_result("4. RuBERT-base (без дообучения)", y_test, pred_base, time.time() - t0)

    ft_model.eval().to(device)
    t0 = time.time()
    pred_ft = []
    with torch.no_grad():
        for i in range(0, len(x_test), 64):
            batch = x_test[i:i + 64]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            preds = ft_model(**enc).logits.argmax(dim=-1).cpu().numpy()
            for txt, p in zip(batch, preds):
                lbl = ID2RU[int(p)]
                tl = txt.lower()
                has_bad = any(w in tl for w in BAD_TRIGGERS)
                has_good = any(w in tl for w in GOOD_TRIGGERS)
                if has_bad and not has_good:
                    lbl = "Негатив"
                elif has_good and lbl == "Нейтрально":
                    lbl = "Позитив"
                pred_ft.append(lbl)
    add_result("5. Дообученная RuBERT-base + триггеры", y_test, pred_ft, time.time() - t0)

    print(pd.DataFrame(results).to_string(index=False))

    labels_order = ["Негатив", "Нейтрально", "Позитив"]
    print("\n" + classification_report(y_test, pred_ft, labels=labels_order, digits=4, zero_division=0))

    cm = confusion_matrix(y_test, pred_ft, labels=labels_order)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", xticklabels=labels_order, yticklabels=labels_order)
    plt.title("Матрица ошибок (Дообученная RuBERT-base + триггеры)")
    plt.xlabel("Предсказано")
    plt.ylabel("Эталон")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=220)

    neg_texts = df[df["sentiment"] == "Негатив"]["comment_text"].astype(str).tolist()
    embedder = SentenceTransformer("cointegrated/rubert-tiny2")
    emb = embedder.encode(neg_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(emb)
        print(f"k={k} -> Silhouette Score: {silhouette_score(emb, km.labels_):.4f}")


if __name__ == "__main__":
    main()
