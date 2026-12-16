"""Offline sensitivity analysis: model blending, feature ablation, regularization, and draw thresholds."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from .paths import FEATURES
from .v1 import LABELS, OUT, split


def _eval_preds(y_true, pred):
    """Compute Accuracy, Macro-F1, and per-class H/D/A Recall."""
    acc = float(accuracy_score(y_true, pred))
    mf1 = float(f1_score(y_true, pred, labels=LABELS, average='macro', zero_division=0))
    rec = recall_score(y_true, pred, labels=LABELS, average=None, zero_division=0)
    return acc, mf1, float(rec[0]), float(rec[1]), float(rec[2])


def _apply_draw_threshold(probs, idx_h, idx_d, idx_a, tau_d):
    """Predict D whenever P(D) >= tau_d; otherwise pick the higher of H and A."""
    out = []
    for row in probs:
        if row[idx_d] >= tau_d:
            out.append('D')
        else:
            out.append('H' if row[idx_h] >= row[idx_a] else 'A')
    return np.array(out)


def _record_row(rows, group, variant, tr_f1, val_m, test_m, pred_d_test):
    rows.append(
        {
            'group': group,
            'variant': variant,
            'train_macro_f1': round(tr_f1, 4) if tr_f1 is not None else None,
            'val_accuracy': round(val_m[0], 4),
            'val_macro_f1': round(val_m[1], 4),
            'val_recall_D': round(val_m[3], 4),
            'test_accuracy': round(test_m[0], 4),
            'test_macro_f1': round(test_m[1], 4),
            'test_recall_H': round(test_m[2], 4),
            'test_recall_D': round(test_m[3], 4),
            'test_recall_A': round(test_m[4], 4),
            'test_pred_D_count': int(pred_d_test),
        }
    )


def main():
    """Run all 4 offline sensitivity experiments on features.csv and write sensitivity_summary.csv."""
    f = pd.read_csv(FEATURES / 'v1.csv', parse_dates=['match_date'])
    train, val, test = split(f)
    cols = [c for c in f if c.startswith(('home_', 'away_')) and c not in ['home_team', 'away_team']]
    X_tr, y_tr = train[cols], train.result
    X_va, y_va = val[cols], val.result
    X_te, y_te = test[cols], test.result

    rows = []

    # 1. Model Comparison & Soft-Voting Blend (DT depth=3 + RF depth=5)
    maj = make_pipeline(SimpleImputer(strategy='median'), DummyClassifier(strategy='most_frequent'))
    dt = make_pipeline(SimpleImputer(strategy='median'), DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=37))
    rf = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=10, random_state=37, n_jobs=1))
    for name, model in [('Majority', maj), ('DT(d=3)', dt), ('RF(d=5)', rf)]:
        model.fit(X_tr, y_tr)
        tr_m = _eval_preds(y_tr, model.predict(X_tr))
        va_m = _eval_preds(y_va, model.predict(X_va))
        te_pred = model.predict(X_te)
        te_m = _eval_preds(y_te, te_pred)
        _record_row(rows, '1_model_blend', name, tr_m[1], va_m, te_m, (te_pred == 'D').sum())

    classes = list(rf.classes_)
    for w_dt, w_rf in [(0.5, 0.5), (0.3, 0.7), (0.7, 0.3)]:
        p_tr = w_dt * dt.predict_proba(X_tr) + w_rf * rf.predict_proba(X_tr)
        p_va = w_dt * dt.predict_proba(X_va) + w_rf * rf.predict_proba(X_va)
        p_te = w_dt * dt.predict_proba(X_te) + w_rf * rf.predict_proba(X_te)
        tr_m = _eval_preds(y_tr, [classes[i] for i in p_tr.argmax(1)])
        va_m = _eval_preds(y_va, [classes[i] for i in p_va.argmax(1)])
        te_pred = np.array([classes[i] for i in p_te.argmax(1)])
        te_m = _eval_preds(y_te, te_pred)
        _record_row(rows, '1_model_blend', f'Blend({w_dt:.1f}DT+{w_rf:.1f}RF)', tr_m[1], va_m, te_m, (te_pred == 'D').sum())

    # 2. Feature Ablation on RF(depth=5, min_samples_leaf=10)
    subsets = [
        ('All 8 features', cols),
        ('6 form (no hist_cnt)', ['home_points', 'away_points', 'home_goals_for', 'home_goals_against', 'away_goals_for', 'away_goals_against']),
        ('Points only (2)', ['home_points', 'away_points']),
        ('Goals only (4)', ['home_goals_for', 'home_goals_against', 'away_goals_for', 'away_goals_against']),
        ('Home only (4)', ['home_history_count', 'home_points', 'home_goals_for', 'home_goals_against']),
        ('Away only (4)', ['away_history_count', 'away_points', 'away_goals_for', 'away_goals_against']),
        ('Top-2 only (DT)', ['home_points', 'away_goals_for']),
        ('Hist_cnt only (2)', ['home_history_count', 'away_history_count']),
    ]
    for sname, scols in subsets:
        m = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=10, random_state=37, n_jobs=1))
        m.fit(train[scols], y_tr)
        tr_m = _eval_preds(y_tr, m.predict(train[scols]))
        va_m = _eval_preds(y_va, m.predict(val[scols]))
        te_pred = m.predict(test[scols])
        te_m = _eval_preds(y_te, te_pred)
        _record_row(rows, '2_feature_ablation', sname, tr_m[1], va_m, te_m, (te_pred == 'D').sum())

    # 3. Regularization Sensitivity: 1 constraint vs both on RF
    reg_grid = [
        ('Unconstrained (None, 1)', None, 1),
        ('Depth only (5, 1)', 5, 1),
        ('Leaf only (None, 10)', None, 10),
        ('Both chosen (5, 10)', 5, 10),
        ('Too shallow (3, 10)', 3, 10),
        ('Too deep (8, 10)', 8, 10),
        ('Too strict (3, 25)', 3, 25),
    ]
    for rname, depth, min_leaf in reg_grid:
        m = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=min_leaf, random_state=37, n_jobs=1))
        m.fit(X_tr, y_tr)
        tr_m = _eval_preds(y_tr, m.predict(X_tr))
        va_m = _eval_preds(y_va, m.predict(X_va))
        te_pred = m.predict(X_te)
        te_m = _eval_preds(y_te, te_pred)
        _record_row(rows, '3_regularization', rname, tr_m[1], va_m, te_m, (te_pred == 'D').sum())

    # 4. Draw Probability Threshold (tau_D) & class_weight='balanced' on RF(5, 10)
    idx_h, idx_d, idx_a = classes.index('H'), classes.index('D'), classes.index('A')
    p_va = rf.predict_proba(X_va)
    p_te = rf.predict_proba(X_te)
    print('Val P(D) quantiles [min, 50%, 75%, 90%, max]:', np.quantile(p_va[:, idx_d], [0, 0.5, 0.75, 0.9, 1.0]).round(4).tolist())
    print('Test P(D) quantiles [min, 50%, 75%, 90%, max]:', np.quantile(p_te[:, idx_d], [0, 0.5, 0.75, 0.9, 1.0]).round(4).tolist())

    for tau in [1.00, 0.32, 0.28, 0.26, 0.25, 0.24, 0.22]:
        va_m = _eval_preds(y_va, _apply_draw_threshold(p_va, idx_h, idx_d, idx_a, tau))
        te_pred = _apply_draw_threshold(p_te, idx_h, idx_d, idx_a, tau)
        te_m = _eval_preds(y_te, te_pred)
        _record_row(rows, '4_threshold_draw', f'tau_D={tau:.2f}', None, va_m, te_m, (te_pred == 'D').sum())

    rf_bal = make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=10, class_weight='balanced', random_state=37, n_jobs=1),
    )
    rf_bal.fit(X_tr, y_tr)
    tr_m = _eval_preds(y_tr, rf_bal.predict(X_tr))
    va_m = _eval_preds(y_va, rf_bal.predict(X_va))
    te_pred = rf_bal.predict(X_te)
    te_m = _eval_preds(y_te, te_pred)
    _record_row(rows, '4_threshold_draw', 'RF(5,10) class_weight=balanced', tr_m[1], va_m, te_m, (te_pred == 'D').sum())

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'sensitivity_summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'PASS: sensitivity analysis written to {OUT / "sensitivity_summary.csv"} ({len(summary)} rows)')


if __name__ == '__main__':
    main()
