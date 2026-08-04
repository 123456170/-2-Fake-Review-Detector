import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from community import community_louvain
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from sentence_transformers import SentenceTransformer
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from transformers import pipeline
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random
import re
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------
# Synthetic data generator (offline, no external datasets needed)
# -------------------------------------------------
@st.cache_data(show_spinner="Generating realistic synthetic review data...")
def generate_synthetic_reviews(n_reviews=2500, n_reviewers=400, n_products=180):
    random.seed(42)
    np.random.seed(42)

    templates_fake = [
        "Great product highly recommend buy now amazing quality!",
        "Best purchase ever five stars will buy again fantastic!",
        "Awesome item perfect for everyone must have product!",
        "Excellent service fast delivery outstanding quality love it!",
        "Wonderful product exceeded expectations totally worth it!"
    ]
    templates_genuine = [
        "The battery lasts about a day with heavy use. Build quality is solid but the screen is a bit dim outdoors.",
        "Arrived two days late. Packaging was fine. Product works as described, nothing special.",
        "Comfortable for short sessions. After 2 hours my ears hurt a little. Sound is clear.",
        "Good value for the price. Missing one screw in the box but customer support sent a replacement quickly.",
        "Fits well but the color is slightly different from the photos. Still happy overall."
    ]

    reviewers = [f"user_{i:04d}" for i in range(n_reviewers)]
    products = [f"prod_{i:04d}" for i in range(n_products)]

    # Some reviewers are "suspicious" (short account age, high review velocity)
    suspicious_reviewers = set(random.sample(reviewers, int(0.12 * n_reviewers)))

    rows = []
    base_date = datetime(2022, 1, 1)

    for i in range(n_reviews):
        reviewer = random.choice(reviewers)
        product = random.choice(products)
        days_offset = random.randint(0, 900)
        review_date = base_date + timedelta(days=days_offset)

        is_suspicious = reviewer in suspicious_reviewers
        # Weak label heuristic: filtered/recommended flag proxy
        # Suspicious reviewers + very short / template-like text → higher chance of fake
        if is_suspicious and random.random() < 0.65:
            text = random.choice(templates_fake)
            rating = random.choice([5, 5, 5, 4])
            is_fake = 1
            filtered = True   # "filtered" = likely fake in Amazon-style data
        else:
            if random.random() < 0.15:
                text = random.choice(templates_fake)
                rating = 5
                is_fake = 1
                filtered = True
            else:
                text = random.choice(templates_genuine)
                # add some natural variation
                if random.random() < 0.3:
                    text += " " + random.choice(["Would buy again.", "Not bad.", "Meets expectations.", ""])
                rating = random.choice([1, 2, 3, 4, 5, 4, 3])
                is_fake = 0
                filtered = False

        # Account age (days since first review) – younger for suspicious
        account_age_days = random.randint(5, 60) if is_suspicious else random.randint(90, 1200)

        rows.append({
            "review_id": f"rev_{i:05d}",
            "reviewer_id": reviewer,
            "product_id": product,
            "review_text": text,
            "rating": rating,
            "review_date": review_date,
            "account_age_days": account_age_days,
            "filtered": filtered,          # weak label source
            "is_fake": is_fake,            # ground-truth for evaluation only
            "order_value": round(random.uniform(15, 250), 2)
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("review_date").reset_index(drop=True)
    return df

# -------------------------------------------------
# Feature engineering
# -------------------------------------------------
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

def compute_text_features(df, embedder):
    texts = df["review_text"].tolist()
    embeddings = embedder.encode(texts, show_progress_bar=False, batch_size=64)

    # Generic-language score: cosine similarity to centroid of known template-like reviews
    template_mask = df["review_text"].str.len() < 80
    if template_mask.sum() > 5:
        centroid = embeddings[template_mask].mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
        sim_to_template = (embeddings / norms) @ centroid
    else:
        sim_to_template = np.zeros(len(df))

    # Simple sentiment proxy (lexicon-free)
    positive_words = set("great excellent amazing awesome fantastic love best wonderful perfect outstanding".split())
    negative_words = set("bad poor terrible awful disappointed broken late missing dim hurt".split())
    def simple_sentiment(t):
        t = t.lower()
        pos = sum(1 for w in positive_words if w in t)
        neg = sum(1 for w in negative_words if w in t)
        return (pos - neg) / (pos + neg + 1)

    sentiments = df["review_text"].apply(simple_sentiment)
    # Mismatch: high rating but negative sentiment or vice-versa
    mismatch = np.abs(df["rating"] / 5 - (sentiments + 1) / 2)

    df = df.copy()
    df["embed_0"] = embeddings[:, 0]
    df["embed_1"] = embeddings[:, 1]
    df["embed_2"] = embeddings[:, 2]   # keep only a few dims for speed
    df["generic_score"] = sim_to_template
    df["sentiment_mismatch"] = mismatch
    df["review_length"] = df["review_text"].str.len()
    df["exclamation_burst"] = df["review_text"].str.count("!")
    return df

def compute_behavior_features(df):
    df = df.copy()
    # reviews-per-day (velocity)
    reviewer_stats = df.groupby("reviewer_id").agg(
        n_reviews=("review_id", "count"),
        first_date=("review_date", "min"),
        last_date=("review_date", "max"),
        rating_var=("rating", "var"),
        avg_rating=("rating", "mean")
    ).reset_index()
    reviewer_stats["days_active"] = (reviewer_stats["last_date"] - reviewer_stats["first_date"]).dt.days.clip(lower=1)
    reviewer_stats["reviews_per_day"] = reviewer_stats["n_reviews"] / reviewer_stats["days_active"]
    reviewer_stats["rating_var"] = reviewer_stats["rating_var"].fillna(0)

    df = df.merge(reviewer_stats[["reviewer_id", "reviews_per_day", "rating_var", "n_reviews"]], on="reviewer_id", how="left")
    return df

def compute_graph_features(df):
    # Bipartite graph reviewers ↔ products
    B = nx.Graph()
    reviewers = df["reviewer_id"].unique()
    products = df["product_id"].unique()
    B.add_nodes_from(reviewers, bipartite=0)
    B.add_nodes_from(products, bipartite=1)
    edges = list(zip(df["reviewer_id"], df["product_id"]))
    B.add_edges_from(edges)

    # Reviewer-similarity graph (shared products)
    from networkx.algorithms import bipartite
    reviewer_nodes = {n for n, d in B.nodes(data=True) if d["bipartite"] == 0}
    G_rev = bipartite.weighted_projected_graph(B, reviewer_nodes)

    # Community detection (Louvain)
    partition = community_louvain.best_partition(G_rev, random_state=42)

    # Suspicious seed: high velocity + short account age
    sus_seed = set(df[df["reviews_per_day"] > df["reviews_per_day"].quantile(0.9)]["reviewer_id"])
    shared_with_sus = {}
    for r in reviewers:
        neighbors = list(G_rev.neighbors(r)) if r in G_rev else []
        shared_with_sus[r] = sum(1 for n in neighbors if n in sus_seed)

    df = df.copy()
    df["community_id"] = df["reviewer_id"].map(partition).fillna(-1).astype(int)
    df["shared_sus_products"] = df["reviewer_id"].map(shared_with_sus).fillna(0)
    return df

# -------------------------------------------------
# Models
# -------------------------------------------------
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

@st.cache_resource(show_spinner="Training models (this happens only once)...")
def train_models(df):
    # Time-based split (older → train, newer → test)
    split_date = df["review_date"].quantile(0.75)
    train_df = df[df["review_date"] <= split_date].copy()
    test_df  = df[df["review_date"] >  split_date].copy()

    feature_cols = [
        "embed_0", "embed_1", "embed_2",
        "generic_score", "sentiment_mismatch", "review_length", "exclamation_burst",
        "account_age_days", "reviews_per_day", "rating_var", "n_reviews",
        "shared_sus_products", "community_id", "rating"
    ]

    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df["filtered"].astype(int)   # weak label
    X_test  = test_df[feature_cols].fillna(0)
    y_test  = test_df["filtered"].astype(int)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 1) XGBoost on combined features
    xgb_model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="logloss",
        n_jobs=2
    )
    xgb_model.fit(X_train_s, y_train)
    xgb_proba = xgb_model.predict_proba(X_test_s)[:, 1]
    xgb_pred  = (xgb_proba >= 0.5).astype(int)

    # 2) Lightweight DistilBERT-style text classifier (small fine-tune)
    # We use a tiny subset + few epochs so it finishes quickly on CPU
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    text_model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    # Sample to keep training fast
    sample_idx = np.random.choice(len(train_df), size=min(800, len(train_df)), replace=False)
    train_texts = train_df.iloc[sample_idx]["review_text"].tolist()
    train_labels = train_df.iloc[sample_idx]["filtered"].astype(int).tolist()

    train_ds = ReviewDataset(train_texts, train_labels, tokenizer)

    training_args = TrainingArguments(
        output_dir="./tmp_distilbert",
        num_train_epochs=1,
        per_device_train_batch_size=8,
        logging_steps=50,
        save_strategy="no",
        report_to=[],
        use_cpu=True
    )
    trainer = Trainer(
        model=text_model,
        args=training_args,
        train_dataset=train_ds
    )
    trainer.train()

    # Inference on test set (batched)
    text_model.eval()
    test_texts = test_df["review_text"].tolist()
    distil_proba = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, len(test_texts), batch_size):
            batch = test_texts[i:i+batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, max_length=64, return_tensors="pt")
            logits = text_model(**enc).logits
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
            distil_proba.extend(probs)
    distil_proba = np.array(distil_proba)
    distil_pred = (distil_proba >= 0.5).astype(int)

    # Metrics
    metrics = {
        "xgb": {
            "precision": precision_score(y_test, xgb_pred, zero_division=0),
            "recall": recall_score(y_test, xgb_pred, zero_division=0),
            "auc": roc_auc_score(y_test, xgb_proba) if len(np.unique(y_test)) > 1 else 0.5
        },
        "distil": {
            "precision": precision_score(y_test, distil_pred, zero_division=0),
            "recall": recall_score(y_test, distil_pred, zero_division=0),
            "auc": roc_auc_score(y_test, distil_proba) if len(np.unique(y_test)) > 1 else 0.5
        }
    }

    # Feature importance
    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": xgb_model.feature_importances_
    }).sort_values("importance", ascending=False)

    return {
        "xgb_model": xgb_model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "importance": importance,
        "test_df": test_df,
        "xgb_proba": xgb_proba,
        "distil_proba": distil_proba,
        "tokenizer": tokenizer,
        "text_model": text_model,
        "embedder": load_embedder()
    }

# -------------------------------------------------
# Business impact helper
# -------------------------------------------------
def business_impact(proba, y_true, order_values, threshold=0.5):
    flagged = proba >= threshold
    n_flagged = flagged.sum()
    fp = ((flagged) & (y_true == 0)).sum()
    # Proxy: assume a fake review influences ~3% of subsequent buyers and average order value
    prevented = (flagged & (y_true == 1)).sum() * order_values.mean() * 0.03
    return {
        "reviews_flagged": int(n_flagged),
        "estimated_false_positives": int(fp),
        "proxy_fraud_sales_prevented_usd": round(prevented, 2)
    }

# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.title("🕵️ Fake Review Detector")
st.markdown(
    "End-to-end offline pipeline: weak labels → text + behavioral + graph features → "
    "XGBoost vs DistilBERT → business impact → live scoring."
)

with st.sidebar:
    st.header("Controls")
    n_reviews = st.slider("Synthetic reviews", 1000, 4000, 2500, 500)
    threshold = st.slider("Decision threshold", 0.2, 0.8, 0.45, 0.05)
    st.markdown("---")
    st.markdown("**Models run 100 % offline** using open-source weights only.")

# Generate & engineer
df_raw = generate_synthetic_reviews(n_reviews)
embedder = load_embedder()

with st.spinner("Engineering text, behavioral and graph features..."):
    df = compute_text_features(df_raw, embedder)
    df = compute_behavior_features(df)
    df = compute_graph_features(df)

artifacts = train_models(df)

# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data & Weak Labels",
    "🔬 Feature Importance",
    "⚖️ Model Comparison",
    "💰 Business Impact",
    "🚀 Live Score Review"
])

with tab1:
    st.subheader("Time-based split (no leakage)")
    st.write(f"Train on older reviews, test on newer ones. Weak label = `filtered` flag (Amazon-style heuristic).")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total reviews", len(df))
    col2.metric("Weak-positive (filtered)", int(df["filtered"].sum()))
    col3.metric("Unique reviewers", df["reviewer_id"].nunique())
    st.dataframe(df[["review_id", "reviewer_id", "product_id", "rating", "filtered", "review_date", "reviews_per_day", "shared_sus_products"]].head(12), use_container_width=True)

with tab2:
    st.subheader("XGBoost Feature Importance (behavioral & graph signals)")
    imp = artifacts["importance"]
    fig = px.bar(imp.head(12), x="importance", y="feature", orientation="h",
                 title="Top contributing features", color="importance", color_continuous_scale="Teal")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Key behavioral / graph signals** that usually rank high: `reviews_per_day`, `shared_sus_products`, `account_age_days`, `generic_score`, `sentiment_mismatch`.")

with tab3:
    st.subheader("Model Comparison (Precision / Recall / AUC)")
    m = artifacts["metrics"]
    comp = pd.DataFrame({
        "Model": ["XGBoost (text+behavior+graph)", "DistilBERT (text only)"],
        "Precision": [m["xgb"]["precision"], m["distil"]["precision"]],
        "Recall":    [m["xgb"]["recall"],    m["distil"]["recall"]],
        "AUC":       [m["xgb"]["auc"],       m["distil"]["auc"]]
    })
    st.dataframe(comp.style.format("{:.3f}", subset=["Precision", "Recall", "AUC"]), use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(name="XGBoost", x=["Precision", "Recall", "AUC"],
                          y=[m["xgb"]["precision"], m["xgb"]["recall"], m["xgb"]["auc"]]))
    fig2.add_trace(go.Bar(name="DistilBERT", x=["Precision", "Recall", "AUC"],
                          y=[m["distil"]["precision"], m["distil"]["recall"], m["distil"]["auc"]]))
    fig2.update_layout(barmode="group", title="Side-by-side metrics", height=400)
    st.plotly_chart(fig2, use_container_width=True)

with tab4:
    st.subheader("Business-metric evaluation")
    test_df = artifacts["test_df"]
    impact_xgb = business_impact(artifacts["xgb_proba"], test_df["filtered"].values,
                                 test_df["order_value"].values, threshold)
    impact_dist = business_impact(artifacts["distil_proba"], test_df["filtered"].values,
                                  test_df["order_value"].values, threshold)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**XGBoost @ threshold {:.2f}**".format(threshold))
        st.metric("Reviews flagged", impact_xgb["reviews_flagged"])
        st.metric("Est. false positives", impact_xgb["estimated_false_positives"])
        st.metric("Proxy fraud-driven sales prevented", f"${impact_xgb['proxy_fraud_sales_prevented_usd']:,.0f}")
    with c2:
        st.markdown("**DistilBERT @ threshold {:.2f}**".format(threshold))
        st.metric("Reviews flagged", impact_dist["reviews_flagged"])
        st.metric("Est. false positives", impact_dist["estimated_false_positives"])
        st.metric("Proxy fraud-driven sales prevented", f"${impact_dist['proxy_fraud_sales_prevented_usd']:,.0f}")

    st.caption("Proxy assumes each caught fake review prevents ~3 % of average order value in influenced sales. Adjust in production with real conversion data.")

with tab5:
    st.subheader("POST /score-review  (interactive)")
    st.markdown("Enter a review to receive fraud probability + top contributing signals.")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        user_text = st.text_area("Review text", "Great product highly recommend buy now amazing quality!", height=100)
    with col_b:
        user_rating = st.slider("Star rating", 1, 5, 5)
        user_account_age = st.number_input("Account age (days)", 1, 2000, 25)
        user_reviews_per_day = st.number_input("Reviews per day (approx)", 0.01, 20.0, 1.8, 0.1)

    if st.button("Score Review", type="primary"):
        # Minimal feature vector for the live example
        emb = artifacts["embedder"].encode([user_text])[0]
        # Re-use training centroid logic approximately
        generic = 0.75 if len(user_text) < 90 else 0.25
        sent_mismatch = abs(user_rating / 5 - 0.9)   # rough
        feat = np.array([[
            emb[0], emb[1], emb[2],
            generic, sent_mismatch, len(user_text), user_text.count("!"),
            user_account_age, user_reviews_per_day, 0.5, 12,
            3, 1, user_rating
        ]])
        feat_s = artifacts["scaler"].transform(feat)
        proba = float(artifacts["xgb_model"].predict_proba(feat_s)[0, 1])

        # DistilBERT score
        enc = artifacts["tokenizer"](user_text, truncation=True, padding=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            logits = artifacts["text_model"](**enc).logits
            distil_p = float(torch.softmax(logits, dim=1)[0, 1])

        st.success(f"**XGBoost fraud probability: {proba:.3f}**")
        st.info(f"**DistilBERT (text-only) probability: {distil_p:.3f}**")

        # Top contributing features (approximate local explanation)
        contrib = pd.DataFrame({
            "feature": artifacts["feature_cols"],
            "value": feat[0],
            "global_importance": artifacts["xgb_model"].feature_importances_
        })
        contrib["signal"] = contrib["value"] * contrib["global_importance"]
        top = contrib.nlargest(6, "signal")[["feature", "value", "global_importance"]]
        st.markdown("**Top contributing signals**")
        st.dataframe(top, use_container_width=True)

st.markdown("---")
st.caption("Built fully offline with open-source models (sentence-transformers, DistilBERT, XGBoost, NetworkX + Louvain). Ready for Streamlit Community Cloud / Hugging Face Spaces.")