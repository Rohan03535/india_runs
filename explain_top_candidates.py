"""
explain_top_candidates.py — SHAP feature attribution for top-ranked candidates.

Computes SHAP values for the top 100 candidates and saves a human-readable
explanation report. Useful for the submission deck and debugging.

Usage:
    python explain_top_candidates.py
    python explain_top_candidates.py --top-k 50 --output shap_report.txt
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--output', default='shap_report.txt')
    args = parser.parse_args()

    # Load artifacts
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    X = np.load(ARTIFACTS / 'feature_matrix.npy')
    behavioral = np.load(ARTIFACTS / 'behavioral_mults.npy')
    honeypot = np.load(ARTIFACTS / 'honeypot_flags.npy')

    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict, FEATURE_NAMES
    xgb_m = load_ltr_model(str(ARTIFACTS / 'ltr_model.json'))
    lgb_m = load_lgb_model(str(ARTIFACTS / 'lgb_model.txt'))

    if xgb_m is None:
        print("No LTR model found. Run train_ltr.py first.")
        return

    # Get rankings
    preds = ensemble_predict(xgb_m, lgb_m, X)
    preds = preds * behavioral
    preds[honeypot] = 0.0
    top_indices = np.argsort(preds)[::-1][:args.top_k]

    print(f"Computing SHAP values for top {args.top_k} candidates...")
    X_top = X[top_indices]
    shap_values = None
    try:
        import shap
        explainer = shap.TreeExplainer(xgb_m)
        shap_values = explainer.shap_values(X_top)
    except Exception as e:
        print(f"SHAP failed ({e}), using XGBoost built-in importance...")

    if shap_values is None:
        # Fallback: XGBoost gain importance
        scores = xgb_m.get_booster().get_score(importance_type='gain')
        total = sum(scores.values()) or 1
        print("\nGlobal Feature Importance (gain-based):")
        sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
        for feat_key, score in sorted_scores[:20]:
            idx = int(feat_key.replace('f', ''))
            name = FEATURE_NAMES[idx] if idx < len(FEATURE_NAMES) else feat_key
            bar = '#' * int(score / total * 60)
            print(f"  {name:<35} {score/total*100:5.1f}%  {bar}")
        print(f"\nNote: Run 'pip install shap==0.45.0' for per-candidate explanations")
        return

    # Global feature importance from SHAP
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    sorted_features = sorted(zip(FEATURE_NAMES, mean_abs_shap), key=lambda x: -x[1])

    lines = []
    lines.append("=" * 70)
    lines.append("SHAP Feature Importance — Top Candidates")
    lines.append("=" * 70)
    lines.append(f"\nComputed on top {args.top_k} candidates by LTR ensemble score\n")

    lines.append(f"{'Feature':<35} {'Mean |SHAP|':>12}  Bar")
    lines.append("-" * 70)
    max_shap = sorted_features[0][1] if sorted_features else 1
    for name, imp in sorted_features:
        bar = '#' * int(imp / max_shap * 40)
        lines.append(f"{name:<35} {imp:>12.4f}  {bar}")

    lines.append("\n" + "=" * 70)
    lines.append("Per-candidate SHAP breakdown (top 20)")
    lines.append("=" * 70)

    for i, global_idx in enumerate(top_indices[:20]):
        cid = candidate_ids[global_idx]
        score = float(preds[global_idx])
        lines.append(f"\nRank {i+1}: {cid} (score={score:.4f})")

        # Top 5 contributing features for this candidate
        cand_shap = shap_values[i]
        top5 = sorted(zip(FEATURE_NAMES, cand_shap, X_top[i]),
                      key=lambda x: -abs(x[1]))[:5]
        for feat_name, shap_val, feat_val in top5:
            direction = "↑" if shap_val > 0 else "↓"
            lines.append(f"  {direction} {feat_name:<33} val={feat_val:6.2f}  SHAP={shap_val:+.4f}")

    report = '\n'.join(lines)
    Path(args.output).write_text(report, encoding='utf-8')
    print(report[:2000])
    print(f"\n... full report saved to {args.output}")


if __name__ == '__main__':
    main()
