"""
Learning-to-Rank (LTR) using XGBoost LambdaMART.

Feature vector v2: expanded from 21 → 35 features with depth signals,
education quality, research, scale, LLM+IR, seniority, ML consistency.

Architecture:
1. Precompute all features for every candidate (recompute_features.py)
2. Auto-label a stratified sample (auto_label.py)
3. Train XGBoost rank:ndcg on those labels (train_ltr.py)
4. Use learned model to score all 100K

The resulting model is deterministic, reproducible at ranking time.
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Optional


FEATURE_NAMES = [
    # --- Domain evidence signals (binary, from career prose) ---
    'has_retrieval',        # [0]  information retrieval systems
    'has_ranking',          # [1]  learning-to-rank systems
    'has_recsys',           # [2]  recommendation systems
    'has_embeddings',       # [3]  embedding/semantic search
    'has_vector_db',        # [4]  vector database experience
    'has_eval_fw',          # [5]  NDCG/MRR/MAP evaluation framework
    'has_prod_deploy',      # [6]  production deployment evidence
    'has_nlp_ir',           # [7]  NLP/IR background
    'domain_count',         # [8]  breadth across 5 core areas (0-5)

    # --- NEW: Domain depth signals (continuous, count of pattern matches) ---
    'ranking_depth',        # [9]  # ranking patterns matched (0-7)
    'eval_depth',           # [10] # eval patterns matched (0-10)
    'retrieval_depth',      # [11] # retrieval patterns matched (0-7)
    'embedding_depth',      # [12] # embedding patterns matched (0-5)
    'recsys_depth',         # [13] # recsys patterns matched (0-7)

    # --- Career quality signals ---
    'pre_llm_ml_months',    # [14] months of ML exp before Jan 2022
    'product_company_months',# [15] months at product companies
    'services_months',      # [16] months at IT services firms
    'yoe',                  # [17] total years of experience

    # --- Disqualifier flags ---
    'is_fundamentally_nontech', # [18] HR/Marketing/Accounting career
    'cv_speech_primary',    # [19] CV/speech-primary, no NLP/IR
    'is_title_chaser',      # [20] frequent short stints pattern

    # --- Location signals ---
    'in_india',             # [21] based in India
    'in_target_city',       # [22] Pune/Hyderabad/Bangalore/Delhi/Mumbai
    'willing_to_relocate',  # [23] open to relocation

    # --- Supplementary quality scores ---
    'company_quality_score', # [24] weighted career company ML quality
    'trajectory_score',     # [25] career growth trajectory

    # --- NEW: Education, research, context signals ---
    'edu_quality',          # [26] IIT/NIT/PhD = high, unknown = 0.3
    'has_research',         # [27] publications/Kaggle/open-source
    'llm_plus_ir',          # [28] LLM + retrieval = RAG builder (positive)
    'jd_keyword_count',     # [29] # exact JD keywords in prose (0-20)
    'services_ratio',       # [30] fraction of career at services firms
    'is_senior',            # [31] Staff/Principal/Lead/Head title
    'ml_consistency',       # [32] fraction of career in ML roles
    'scale_depth',          # [33] # scale/impact mentions (0-6)
    'has_prod_scale',       # [34] production scale numbers mentioned

    # NOTE: behavioral_mult intentionally EXCLUDED from LTR features.
    # Applied multiplicatively in rank.py as separate availability gate.

    # --- TF-IDF semantic score (precomputed, fast fallback when no BGE) ---
    'tfidf_score',          # [35] normalized TF-IDF cosine similarity to JD

    # --- v3: High-signal features (directly from JD requirements) ---
    'shipped_domain',       # [36] shipped a ranking/search/recsys to production
    'shipped_domain_depth', # [37] how many shipped-domain patterns matched (0-4)
    'tool_specificity_count',# [38] # specific IR/ML tools mentioned (FAISS, ES, XGB...)
    'eval_ownership',       # [39] built/designed/created the eval framework (ownership)
    'has_candidate_matching',# [40] candidate/talent/resume ranking (Redrob-specific)
    'recent_domain_ratio',  # [41] fraction of domain signals in most recent 2 roles
    'pre_llm_domain_months',# [42] months in ranking/retrieval/recsys before 2022

    # --- v4: JD disqualifier signals (negative — from explicit JD "do NOT want") ---
    'stopped_coding',       # [43] mgmt/architect recent role, no hands-on (JD DQ)
    'research_only',        # [44] academic/research career, no production (JD DQ)
    'closed_no_validation', # [45] 5+yr closed-source, no papers/talks/OSS (JD DQ)

    # --- v4: Population-relative percentile features (ranking is relative!) ---
    'domain_percentile',    # [43] percentile of total domain depth vs all candidates
    'experience_percentile',# [44] percentile of pre-LLM domain months vs population
    'pedigree_percentile',  # [45] percentile of (company+edu+trajectory) vs population
    'keyword_percentile',   # [46] percentile of JD keyword + tool specificity
]

# Number of base features (computed per-candidate, before percentile augmentation)
N_BASE_FEATURES = 46
N_FEATURES = len(FEATURE_NAMES)
N_PERCENTILE_FEATURES = N_FEATURES - N_BASE_FEATURES


def features_to_vector(feats: dict, behavioral_mult: float = 0.0,
                       company_quality: float = 0.5,
                       trajectory: float = 0.5) -> np.ndarray:
    """Convert features dict to BASE feature vector (N_BASE_FEATURES=43).
    Percentile features are appended later by augment_with_percentiles()."""
    vec = np.array([
        # Domain (binary)
        float(feats.get('has_retrieval', False)),
        float(feats.get('has_ranking', False)),
        float(feats.get('has_recsys', False)),
        float(feats.get('has_embeddings', False)),
        float(feats.get('has_vector_db', False)),
        float(feats.get('has_eval_fw', False)),
        float(feats.get('has_prod_deploy', False)),
        float(feats.get('has_nlp_ir', False)),
        float(feats.get('domain_count', 0)),

        # Domain depth (continuous, capped)
        float(min(feats.get('ranking_depth', 0), 7)),
        float(min(feats.get('eval_depth', 0), 10)),
        float(min(feats.get('retrieval_depth', 0), 7)),
        float(min(feats.get('embedding_depth', 0), 5)),
        float(min(feats.get('recsys_depth', 0), 7)),

        # Career quality
        float(min(feats.get('pre_llm_ml_months', 0), 60)),    # cap at 5yr
        float(min(feats.get('product_company_months', 0), 120)),  # cap at 10yr
        float(min(feats.get('services_months', 0), 120)),
        float(min(feats.get('yoe', 0), 20)),

        # Disqualifiers
        float(feats.get('is_fundamentally_nontech', False)),
        float(feats.get('cv_speech_primary', False)),
        float(feats.get('is_title_chaser', False)),

        # Location
        float(feats.get('in_india', False)),
        float(feats.get('in_target_city', False)),
        float(feats.get('willing_to_relocate', False)),

        # Company + trajectory
        float(company_quality),
        float(trajectory),

        # New signals
        float(feats.get('edu_quality', 0.3)),
        float(feats.get('has_research', False)),
        float(feats.get('llm_plus_ir', False)),
        float(min(feats.get('jd_keyword_count', 0), 20)),
        float(feats.get('services_ratio', 0.0)),
        float(feats.get('is_senior', False)),
        float(feats.get('ml_consistency', 0.0)),
        float(min(feats.get('scale_depth', 0), 6)),
        float(feats.get('has_scale_mention', False)),  # has_prod_scale
        float(feats.get('tfidf_score', 0.5)),          # TF-IDF JD similarity
        # v3 features
        float(feats.get('shipped_domain', False)),
        float(min(feats.get('shipped_domain_depth', 0), 4)),
        float(min(feats.get('tool_specificity_count', 0), 8)),
        float(feats.get('eval_ownership', False)),
        float(feats.get('has_candidate_matching', False)),
        float(feats.get('recent_domain_ratio', 0.5)),
        float(min(feats.get('pre_llm_domain_months', 0), 60)),
        # v4 disqualifier signals
        float(feats.get('stopped_coding', False)),
        float(feats.get('research_only', False)),
        float(feats.get('closed_no_validation', False)),
    ], dtype=np.float32)
    return vec


def augment_with_percentiles(X_base: np.ndarray) -> np.ndarray:
    """
    Append population-relative percentile features to the base matrix.

    Ranking is inherently RELATIVE: a candidate's percentile rank within the
    pool is a stronger signal than their raw feature value. This computes 4
    composite percentile features from the base feature columns.

    X_base: (N, N_BASE_FEATURES) base matrix
    Returns: (N, N_FEATURES) augmented matrix
    """
    n = X_base.shape[0]

    def percentile_rank(values):
        """Convert raw values to percentile ranks in [0, 1]."""
        order = np.argsort(np.argsort(values))
        return (order / max(n - 1, 1)).astype(np.float32)

    # Base feature indices (from FEATURE_NAMES order)
    # Domain depth = ranking[9] + eval[10] + retrieval[11] + embedding[12] + recsys[13]
    domain_depth = X_base[:, 9] + X_base[:, 10] + X_base[:, 11] + X_base[:, 12] + X_base[:, 13]
    # Experience = pre_llm_domain_months[42]
    experience = X_base[:, 42]
    # Pedigree = company_quality[24] + edu_quality[26] + trajectory[25]
    pedigree = X_base[:, 24] + X_base[:, 26] + X_base[:, 25]
    # Keyword = jd_keyword_count[29] + tool_specificity[38]
    keyword = X_base[:, 29] + X_base[:, 38]

    domain_pct = percentile_rank(domain_depth)
    exp_pct = percentile_rank(experience)
    pedigree_pct = percentile_rank(pedigree)
    keyword_pct = percentile_rank(keyword)

    percentiles = np.column_stack([domain_pct, exp_pct, pedigree_pct, keyword_pct])
    return np.concatenate([X_base, percentiles.astype(np.float32)], axis=1)


def build_feature_matrix(
    all_features: list,
    behavioral_mults: np.ndarray,
    company_scores: Optional[np.ndarray] = None,
    trajectory_scores: Optional[np.ndarray] = None,
    tfidf_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build (N, N_FEATURES) matrix: base features + percentile augmentation."""
    n = len(all_features)
    X_base = np.zeros((n, N_BASE_FEATURES), dtype=np.float32)
    for i, feats in enumerate(all_features):
        cq = float(company_scores[i]) if company_scores is not None else 0.5
        tr = float(trajectory_scores[i]) if trajectory_scores is not None else 0.5
        beh = float(behavioral_mults[i])
        if tfidf_scores is not None:
            feats = dict(feats)  # shallow copy to avoid mutating cached dict
            feats['tfidf_score'] = float(tfidf_scores[i])
        X_base[i] = features_to_vector(feats, beh, cq, tr)

    # Augment with population-relative percentile features
    X = augment_with_percentiles(X_base)
    return X


def train_ltr(
    X: np.ndarray,
    labels: dict,
    candidate_ids: list,
    save_path: str = './artifacts/ltr_model.json',
    n_estimators: int = 500,
    max_depth: int = 5,
    learning_rate: float = 0.04,
    subsample: float = 0.8,
    colsample_bytree: float = 0.75,
) -> object:
    """Train XGBoost LambdaMART model."""
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("Install xgboost: pip install xgboost")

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

    print(f"Training XGBoost LambdaMART on {len(y_train)} labeled samples")
    print(f"  Features: {N_FEATURES}, Label dist: {dict(zip(*np.unique(y_train, return_counts=True)))}")

    # XGBoost 3.x: sample_weight must have one weight PER GROUP (not per sample)
    # Solution: oversample high-tier candidates before training
    TIER_REPEATS = {5: 10, 4: 5, 3: 2, 2: 1, 1: 1, 0: 1}
    expanded_indices = []
    expanded_y = []
    for idx_in_train, tier in enumerate(y_train):
        n_rep = TIER_REPEATS.get(int(tier), 1)
        expanded_indices.extend([labeled_indices[idx_in_train]] * n_rep)
        expanded_y.extend([int(tier)] * n_rep)

    X_train_exp = X[expanded_indices]
    y_train_exp = np.array(expanded_y, dtype=np.float32)
    print(f"  XGBoost: oversampled {len(y_train)} -> {len(expanded_y)} samples "
          f"(tier-5 x{TIER_REPEATS[5]}, tier-4 x{TIER_REPEATS[4]})")

    model = xgb.XGBRanker(
        objective='rank:ndcg',
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=3,
        gamma=0.1,
        tree_method='hist',
        n_jobs=-1,
        random_state=42,
    )

    model.fit(
        X_train_exp, y_train_exp,
        group=[len(y_train_exp)],  # all in one group
        eval_set=[(X_train_exp, y_train_exp)],
        eval_group=[[len(y_train_exp)]],
        verbose=100,
    )

    model.save_model(save_path)
    print(f"XGBoost model saved to {save_path}")
    return model


def train_lgb(
    X: np.ndarray,
    labels: dict,
    candidate_ids: list,
    save_path: str = './artifacts/lgb_model.txt',
    n_estimators: int = 500,
    max_depth: int = 5,
    learning_rate: float = 0.04,
) -> object:
    """Train LightGBM LambdaMART model (for ensemble)."""
    try:
        import lightgbm as lgb
    except ImportError:
        print("LightGBM not installed — skipping. Install with: pip install lightgbm")
        return None

    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled_indices = []
    y_train = []

    for cid, tier in labels.items():
        if cid in id_to_idx:
            labeled_indices.append(id_to_idx[cid])
            y_train.append(int(tier))

    X_train = X[labeled_indices]
    y_train_arr = np.array(y_train, dtype=np.float32)

    TIER_WEIGHTS = {5: 15.0, 4: 6.0, 3: 2.5, 2: 1.0, 1: 1.0, 0: 0.4}
    sample_weights_lgb = np.array([TIER_WEIGHTS.get(int(t), 1.0) for t in y_train_arr], dtype=np.float32)
    print(f"Training LightGBM LambdaMART on {len(y_train)} samples (with tier weights)")

    model = lgb.LGBMRanker(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_samples=5,
        objective='lambdarank',
        metric='ndcg',
        ndcg_eval_at=[10],
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )

    model.fit(
        X_train, y_train_arr,
        group=[len(y_train)],
        sample_weight=sample_weights_lgb,
    )

    model.booster_.save_model(save_path)
    print(f"LightGBM model saved to {save_path}")
    return model


def load_ltr_model(path: str = './artifacts/ltr_model.json'):
    """Load saved XGBoost LTR model."""
    try:
        import xgboost as xgb
    except ImportError:
        return None

    if not Path(path).exists():
        return None

    model = xgb.XGBRanker()
    model.load_model(path)
    return model


def load_lgb_model(path: str = './artifacts/lgb_model.txt'):
    """Load saved LightGBM model."""
    try:
        import lightgbm as lgb
    except ImportError:
        return None

    if not Path(path).exists():
        return None

    return lgb.Booster(model_file=path)


def ensemble_predict(xgb_model, lgb_model, X: np.ndarray,
                     xgb_weight: float = 0.50, lgb_weight: float = 0.35,
                     neural_model=None, neural_weight: float = 0.15) -> np.ndarray:
    """Ensemble XGBoost + LightGBM predictions."""
    def normalize(scores):
        mn, mx = scores.min(), scores.max()
        if mx > mn:
            return (scores - mn) / (mx - mn)
        return np.full_like(scores, 0.5)

    scores = np.zeros(len(X), dtype=np.float32)
    total_weight = 0.0

    if xgb_model is not None:
        xgb_raw = xgb_model.predict(X).astype(np.float32)
        scores += xgb_weight * normalize(xgb_raw)
        total_weight += xgb_weight

    if lgb_model is not None:
        lgb_raw = lgb_model.predict(X).astype(np.float32)
        scores += lgb_weight * normalize(lgb_raw)
        total_weight += lgb_weight

    if neural_model is not None:
        try:
            from src.neural_ranker import predict_neural
            neural_raw = predict_neural(neural_model, X)
            if neural_raw is not None:
                scores += neural_weight * normalize(neural_raw)
                total_weight += neural_weight
        except Exception:
            pass

    if total_weight > 0:
        scores /= total_weight

    return scores


def ensemble_predict_rrf(xgb_model, lgb_model, X: np.ndarray,
                         neural_model=None, k: int = 60,
                         weights=(0.50, 0.35, 0.15)) -> np.ndarray:
    """
    Reciprocal Rank Fusion (RRF) ensemble.

    Instead of averaging normalized SCORES (sensitive to score distribution),
    RRF fuses RANKS: score(d) = sum_m w_m / (k + rank_m(d)).

    Rank-based fusion is robust to differing score scales across models and is
    a standard winner in IR/ranking competitions. We test it against weighted
    averaging and keep whichever is more robust (see eval/compare_ensembles.py).
    """
    n = len(X)
    model_ranks = []
    model_weights = []

    raw_list = []
    if xgb_model is not None:
        raw_list.append((xgb_model.predict(X).astype(np.float32), weights[0]))
    if lgb_model is not None:
        raw_list.append((lgb_model.predict(X).astype(np.float32), weights[1]))
    if neural_model is not None:
        try:
            from src.neural_ranker import predict_neural
            nr = predict_neural(neural_model, X)
            if nr is not None:
                raw_list.append((nr.astype(np.float32), weights[2]))
        except Exception:
            pass

    fused = np.zeros(n, dtype=np.float64)
    for raw, w in raw_list:
        # rank 1 = best (highest raw score)
        order = np.argsort(raw)[::-1]
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1)
        fused += w / (k + ranks)

    # Normalize to [0,1] for downstream blending/behavioral multiply
    mn, mx = fused.min(), fused.max()
    if mx > mn:
        fused = (fused - mn) / (mx - mn)
    return fused.astype(np.float32)


def explain_ltr(model, X: np.ndarray, candidate_ids: list, top_n: int = 20) -> None:
    """Print SHAP feature importance for top candidates."""
    try:
        import shap
    except ImportError:
        print("Install shap: pip install shap")
        return

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X[:1000])

    print("\nFeature importance (mean |SHAP|):")
    importance = np.abs(shap_values).mean(axis=0)
    for name, imp in sorted(zip(FEATURE_NAMES, importance), key=lambda x: -x[1])[:15]:
        print(f"  {name:<35} {imp:.4f}")
