import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from community import community_louvain
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import xgboost as xgb
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------
# Synthetic data generator (offline)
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
    suspicious_reviewers = set(random.sample(reviewers, int(0.12 * n_reviewers)))

    rows = []
    base_date = datetime(2022, 1, 1)

    for i in range(n_reviews):
        reviewer = random.choice(reviewers)
        product = random.choice(products)
        days_offset = random.randint(0, 900)
        review_date = base_date + timedelta(days=days_offset)

        is_suspicious = reviewer in suspicious_reviewers
        if is_suspicious and random.random() < 0.65:
            text = random.choice(templates_fake)
            rating = random.choice([5, 5, 5, 4])
            is_fake = 1
            filtered = True
        else:
            if random.random() < 0.15:
                text = random.choice(templates_fake)
                rating = 5
                is_fake = 1
                filtered = True
            else:
                text = random.choice(templates_genuine)
                if random.random() < 0.3:
                    text += " " + random.choice(["Would buy again.", "Not bad.", "Meets expectations.", ""])
                rating = random.choice([1, 2, 3, 4, 5, 4, 3])
                is_fake = 0
                filtered = False

        account_age_days = random.randint(5, 60) if is_suspicious else random.randint(90, 1200)

        rows.append({
            "review_id": f"rev_{i:05d}",
            "reviewer_id": reviewer,
            "product_id": product,
            "review_text": text,
            "rating": rating,
            "review_date": review_date,
            "account_age_days": account_age_days,
            "filtered": filtered,
            "is_fake": is_fake,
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

    template_mask = df["review_text"].str.len() < 80
    if template_mask.sum() > 5:
        centroid = embeddings[template_mask].mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
        sim_to_template = (embeddings / norms) @ centroid
    else:
        sim_to_template = np.zeros(len(df))

    positive_words = set("great excellent amazing awesome fantastic love best wonderful perfect outstanding".split())
    negative_words = set("bad poor terrible awful disappointed broken late missing dim hurt".split())
    def simple_sentiment(t):
        t = t.lower()
        pos = sum(1 for w in positive_words if w in t)
        neg = sum(1 for w in negative_words if w in t)
        return (pos - neg) / (pos + neg + 1)

    sentiments = df["review_text"].apply(simple_sentiment)
    mismatch = np.abs(df["rating"] / 5 - (sentiments + 1) / 2)

    df = df.copy()
    df["embed_0"] = embeddings[:, 0]
    df["embed_1"] = embeddings[:, 1]
    df["embed_2"] = embeddings[:, 2]
    df["generic_score"] = sim_to_template
    df["sentiment_mismatch"] = mismatch
    df["review_length"] = df["review_text"].str.len()
    df["exclamation_burst"] = df["review_text"].str.count("!")
    return df

def compute_behavior_features(df):
    df = df.copy()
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

    df = df.merge(
        reviewer_stats[["reviewer_id", "reviews_per_day", "rating_var", "n_reviews"]],
        on="reviewer_id", how="left"
    )
    return df

def compute_graph_features(df):
    B = nx.Graph()
    reviewers = df["reviewer_id"].unique()
    products = df["product_id"].unique()
    B.add_nodes_from(reviewers, bipartite=0)
    B.add_nodes_from(products, bipartite=1)
    B.add_edges_from(list(zip(df["reviewer_id"], df["product_id"])))

    from networkx.algorithms import bipartite
    reviewer_nodes = {n for n, d in B.nodes(data=True) if d["bipartite"] == 0}
    G_rev = bipartite.weighted_projected_graph(B, reviewer_nodes)

    partition = community_louvain.best_partition(G_rev, random_state=42)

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
# Models (lightweight & Cloud-friendly)
# -------------------------------------------------
@st.cache_resource(show_spinner="Training models (runs only once)...")
def train_models(df):
    # Time-based split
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
    y_train = train_df["filtered"].astype(int)
    X_test  = test_df[feature_cols].fillna(0)
    y_test  = test_df["filtered"].astype(int)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 1) XGBoost on full feature vector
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

    # 2) Pure-text baseline (TF-IDF + Logistic Regression)
    # Acts as a fast, offline proxy for a DistilBERT-style text-only model
    text_clf = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=400, C=1.0, random_state=42, n_jobs=2))
    ])
    text_clf.fit(train_df["review_text"], y_train)
    text_proba = text_clf.predict_proba(test_df["review_text"])[:, 1]
    text_pred  = (text_proba >= 0.5).astype(int)

    metrics = {
        "xgb": {
            "precision": precision_score(y_test, xgb_pred, zero_division=0),
            "recall": recall_score(y_test, xgb_pred, zero_division=0),
            "auc": roc_auc_score(y_test, xgb_proba) if len(np.unique(y_test)) > 1 else 0.5
        },
        "text": {
            "precision": precision_score(y_test, text_pred, zero_division=0),
            "recall": recall_score(y_test, text_pred, zero_division=0),
            "auc": roc_auc_score(y_test, text_proba) if len(np.unique(y_test)) > 1 else 0.5
        }
    }

    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": xgb_model.feature_importances_
    }).sort_values("importance", ascending=False)

    return {
        "xgb_model": xgb_model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "text_clf": text_clf,
        "metrics": metrics,
        "importance": importance,
        "test_df": test_df,
        "xgb_proba": xgb_proba,
        "text_proba": text_proba,
        "embedder": load_embedder()
    }

# -------------------------------------------------
# Business impact
# -------------------------------------------------
def business_impact(proba, y_true, order_values, threshold=0.5):
    flagged = proba >= threshold
    n_flagged = int(flagged.sum())
    fp = int(((flagged) & (y_true == 0)).sum())
    prevented = ((flagged) & (y_true == 1)).sum() * order_values.mean() * 0.03
    return {
        "reviews_flagged": n_flagged,
        "estimated_false_positives": fp,
        "proxy_fraud_sales_prevented_usd": round(float(prevented), 2)
    }

# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.title("🕵️ Fake Review Detector")
st.markdown(
    "End-to-end offline pipeline: weak labels → text + behavioral + graph features → "
    "XGBoost vs pure-text model → business impact → live scoring."
)

with st.sidebar:
    st.header("Controls")
    n_reviews = st.slider("Synthetic reviews", 1000, 4000, 2500, 500)
    threshold = st.slider("Decision threshold", 0.2, 0.8, 0.45, 0.05)
    st.markdown("---")
    st.markdown("**100 % offline** – open-source libraries only.")

df_raw = generate_synthetic_reviews(n_reviews)
embedder = load_embedder()

with st.spinner("Engineering text, behavioral and graph features..."):
    df = compute_text_features(df_raw, embedder)
    df = compute_behavior_features(df)
    df = compute_graph_features(df)

artifacts = train_models(df)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data & Weak Labels",
    "🔬 Feature Importance",
    "⚖️ Model Comparison",
    "💰 Business Impact",
    "🚀 Live Score Review"
])

with tab1:
    st.subheader("Time-based split (no leakage)")
    st.write("Train on older reviews, test on newer ones. Weak label = `filtered` flag.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total reviews", len(df))
    c2.metric("Weak-positive (filtered)", int(df["filtered"].sum()))
    c3.metric("Unique reviewers", df["reviewer_id"].nunique())
    st.dataframe(
        df[["review_id", "reviewer_id", "product_id", "rating", "filtered",
            "review_date", "reviews_per_day", "shared_sus_products"]].head(12),
        use_container_width=True
    )

with tab2:
    st.subheader("XGBoost Feature Importance")
    imp = artifacts["importance"]
    fig = px.bar(
        imp.head(12), x="importance", y="feature", orientation="h",
        title="Top contributing features", color="importance",
        color_continuous_scale="Teal"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=450)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "**Typical strong signals:** `reviews_per_day`, `shared_sus_products`, "
        "`account_age_days`, `generic_score`, `sentiment_mismatch`."
    )

with tab3:
    st.subheader("Model Comparison")
    m = artifacts["metrics"]
    comp = pd.DataFrame({
        "Model": ["XGBoost (text+behavior+graph)", "TF-IDF + LogReg (text only)"],
        "Precision": [m["xgb"]["precision"], m["text"]["precision"]],
        "Recall":    [m["xgb"]["recall"],    m["text"]["recall"]],
        "AUC":       [m["xgb"]["auc"],       m["text"]["auc"]]
    })
    st.dataframe(
        comp.style.format("{:.3f}", subset=["Precision", "Recall", "AUC"]),
        use_container_width=True
    )

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        name="XGBoost", x=["Precision", "Recall", "AUC"],
        y=[m["xgb"]["precision"], m["xgb"]["recall"], m["xgb"]["auc"]]
    ))
    fig2.add_trace(go.Bar(
        name="Text-only", x=["Precision", "Recall", "AUC"],
        y=[m["text"]["precision"], m["text"]["recall"], m["text"]["auc"]]
    ))
    fig2.update_layout(barmode="group", title="Side-by-side metrics", height=400)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Text-only model is a fast offline proxy for a DistilBERT-style classifier.")

with tab4:
    st.subheader("Business-metric evaluation")
    test_df = artifacts["test_df"]
    impact_xgb = business_impact(
        artifacts["xgb_proba"], test_df["filtered"].values,
        test_df["order_value"].values, threshold
    )
    impact_txt = business_impact(
        artifacts["text_proba"], test_df["filtered"].values,
        test_df["order_value"].values, threshold
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**XGBoost @ {threshold:.2f}**")
        st.metric("Reviews flagged", impact_xgb["reviews_flagged"])
        st.metric("Est. false positives", impact_xgb["estimated_false_positives"])
        st.metric("Proxy sales prevented", f"${impact_xgb['proxy_fraud_sales_prevented_usd']:,.0f}")
    with c2:
        st.markdown(f"**Text-only @ {threshold:.2f}**")
        st.metric("Reviews flagged", impact_txt["reviews_flagged"])
        st.metric("Est. false positives", impact_txt["estimated_false_positives"])
        st.metric("Proxy sales prevented", f"${impact_txt['proxy_fraud_sales_prevented_usd']:,.0f}")

    st.caption("Proxy assumes each caught fake review prevents ~3 % of average order value.")

with tab5:
    st.subheader("Live /score-review")
    st.markdown("Enter a review → fraud probability + top signals.")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        user_text = st.text_area(
            "Review text",
            "Great product highly recommend buy now amazing quality!",
            height=100
        )
    with col_b:
        user_rating = st.slider("Star rating", 1, 5, 5)
        user_account_age = st.number_input("Account age (days)", 1, 2000, 25)
        user_reviews_per_day = st.number_input("Reviews per day", 0.01, 20.0, 1.8, 0.1)

    if st.button("Score Review", type="primary"):
        emb = artifacts["embedder"].encode([user_text])[0]
        generic = 0.75 if len(user_text) < 90 else 0.25
        sent_mismatch = abs(user_rating / 5 - 0.9)

        feat = np.array([[
            emb[0], emb[1], emb[2],
            generic, sent_mismatch, len(user_text), user_text.count("!"),
            user_account_age, user_reviews_per_day, 0.5, 12,
            3, 1, user_rating
        ]])
        feat_s = artifacts["scaler"].transform(feat)
        proba = float(artifacts["xgb_model"].predict_proba(feat_s)[0, 1])
        text_p = float(artifacts["text_clf"].predict_proba([user_text])[0, 1])

        st.success(f"**XGBoost fraud probability: {proba:.3f}**")
        st.info(f"**Text-only probability: {text_p:.3f}**")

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
st.caption(
    "Fully offline · sentence-transformers · XGBoost · NetworkX + Louvain · scikit-learn. "
    "Ready for Streamlit Community Cloud / Hugging Face Spaces."
)