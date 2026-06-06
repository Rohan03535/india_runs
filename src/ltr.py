"""
Learning-to-Rank (LTR) using XGBoost LambdaMART.

Instead of hand-tuning scoring weights, we learn them from labeled data.
This is the principled ML approach — let the data tell us what matters.

Architecture:
1. Precompute all features for every candidate
2. Label a stratified sample (200-500 candidates, tiers 0-5)
3. Train XGBoost rank:ndcg on those labels
4. Use learned model to score all 100K

The resulting model is deterministic, reproducible at ranking time
(just loads the saved model), and can be explained with SHAP.

Feature vector (per candidate — all precomputed):
[0]  has_retrieval          bool
[1]  has_ranking            bool
[2]  has_recsys             bool
[3]  has_embeddings         bool
[4]  has_vector_db          bool
[5]  has_eval_fw            bool
[6]  has_prod_deploy        bool
[7]  has_nlp_ir             bool
[8]  domain_count           int 0-5
[9]  pre_llm_ml_months      int
[10] product_company_months int
[11] services_months        int
[12] yoe                    float
[13] is_fundamentally_nontech bool
[14] cv_speech_primary      bool
[15] is_title_chaser        bool
[16] in_india               bool
[17] in_target_city         bool
[18] willing_to_relocate    bool
[19] company_quality_score  float (from company_quality.py)
[20] trajectory_score       float (from trajectory.py)
[21] behavioral_mult        float (from behavioral.py)
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Optional


FEATURE_NAMES = [
    # Domain evidence signals (from career prose, not skills array)
    'has_retrieval', 'has_ranking', 'has_recsys', 'has_embeddings',
    'has_vector_db', 'has_eval_fw', 'has_prod_deploy', 'has_nlp_ir',
    'domain_count',
    # Career quality signals
    'pre_llm_ml_months', 'product_company_months', 'services_months',
    'yoe',
    # Disqualifier flags
    'is_fundamentally_nontech', 'cv_speech_primary', 'is_title_chaser',
    # Location signals
    'in_india', 'in_target_city', 'willing_to_relocate',
    # Supplementary quality scores
    'company_quality_score', 'trajectory_score',
    # NOTE: behavioral_mult is intentionally EXCLUDED from LTR features.
    # It is applied multiplicatively in rank.py as a separate availability gate.
    # This prevents behavioral from being double-counted (once in LTR features,
    # once as a multiplier) and prevents the model from learning that
    # "tier-5 = high behavioral" which is a spurious correlation.
]

N_FEATURES = len(FEATURE_NAMES)


def features_to_vector(feats: dict, behavioral_mult: float = 0.0,
                       company_quality: float = 0.5,
                       trajectory: float = 0.5) -> np.ndarray:
    """Convert a features dict + supplementary scores to a fixed-length vector.

    behavioral_mult parameter kept for API compatibility but NOT used in vector.
    """
    vec = np.array([
        float(feats.get('has_retrieval', False)),
        float(feats.get('has_ranking', False)),
        float(feats.get('has_recsys', False)),
        float(feats.get('has_embeddings', False)),
        float(feats.get('has_vector_db', False)),
        float(feats.get('has_eval_fw', False)),
        float(feats.get('has_prod_deploy', False)),
        float(feats.get('has_nlp_ir', False)),
        float(feats.get('domain_count', 0)),
        float(min(feats.get('pre_llm_ml_months', 0), 60)),   # cap at 5yr
        float(min(feats.get('product_company_months', 0), 120)),  # cap at 10yr
        float(min(feats.get('services_months', 0), 120)),
        float(min(feats.get('yoe', 0), 20)),
        float(feats.get('is_fundamentally_nontech', False)),
        float(feats.get('cv_speech_primary', False)),
        float(feats.get('is_title_chaser', False)),
        float(feats.get('in_india', False)),
        float(feats.get('in_target_city', False)),
        float(feats.get('willing_to_relocate', False)),
        float(company_quality),
        float(trajectory),
    ], dtype=np.float32)
    return vec


def build_feature_matrix(
    all_features: list,
    behavioral_mults: np.ndarray,
    company_scores: Optional[np.ndarray] = None,
    trajectory_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build (N, n_features) matrix for all candidates."""
    n = len(all_features)
    X = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i, feats in enumerate(all_features):
        cq = float(company_scores[i]) if company_scores is not None else 0.5
        tr = float(trajectory_scores[i]) if trajectory_scores is not None else 0.5
        beh = float(behavioral_mults[i])
        X[i] = features_to_vector(feats, beh, cq, tr)
    return X


def train_ltr(
    X: np.ndarray,
    labels: dict,  # {candidate_id: tier (0-5)}
    candidate_ids: list,
    save_path: str = './artifacts/ltr_model.json',
    n_estimators: int = 300,
    max_depth: int = 4,
    learning_rate: float = 0.05,
) -> object:
    """
    Train XGBoost LambdaMART model.

    Args:
        X: (N, n_features) feature matrix for ALL candidates
        labels: {candidate_id: tier} for the LABELED subset only
        candidate_ids: ordered list of all candidate IDs (matches X rows)
        save_path: where to save the trained model
        ...
    Returns:
        Trained XGBoost model
    """
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("Install xgboost: pip install xgboost")

    # Build training data from labeled subset
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled_indices = []
    y_train = []

    for cid, tier in labels.items():
        if cid in id_to_idx:
            labeled_indices.append(id_to_idx[cid])
            y_train.append(int(tier))

    if len(labeled_indices) < 10:
        raise ValueError(f"Need at least 10 labeled samples, got {len(labeled_indices)}")

    X_train = X[labeled_indices]
    y_train = np.array(y_train, dtype=np.float32)

    print(f"Training LTR on {len(y_train)} labeled samples")
    print(f"  Label distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")

    # XGBoost LambdaMART
    # group=[len(y_train)] means all samples belong to one query
    model = xgb.XGBRanker(
        objective='rank:ndcg',
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method='hist',
        n_jobs=-1,
        random_state=42,
    )

    model.fit(
        X_train, y_train,
        group=[len(y_train)],  # one query group with all labeled samples
        eval_set=[(X_train, y_train)],
        eval_group=[[len(y_train)]],
        verbose=50,
    )

    # Save model
    model.save_model(save_path)
    print(f"Model saved to {save_path}")

    return model


def load_ltr_model(path: str = './artifacts/ltr_model.json'):
    """Load saved LTR model."""
    try:
        import xgboost as xgb
    except ImportError:
        return None

    if not Path(path).exists():
        return None

    model = xgb.XGBRanker()
    model.load_model(path)
    return model


def explain_ltr(model, X: np.ndarray, candidate_ids: list,
                top_n: int = 20) -> None:
    """Print SHAP feature importance for top candidates."""
    try:
        import shap
    except ImportError:
        print("Install shap: pip install shap")
        return

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X[:1000])  # sample for speed

    print("\nFeature importance (mean |SHAP|):")
    importance = np.abs(shap_values).mean(axis=0)
    for i, (name, imp) in enumerate(
        sorted(zip(FEATURE_NAMES, importance), key=lambda x: -x[1])[:15]
    ):
        print(f"  {name:<30} {imp:.4f}")
