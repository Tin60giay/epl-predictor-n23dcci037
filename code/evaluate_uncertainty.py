"""Descriptive uncertainty of frozen-model accuracy; no tuning or new holdout claim."""
import json
import numpy as np
import pandas as pd
from project import ROOT, OUT, LABELS, run


def weekly_bootstrap(correct, weeks, repetitions=5000, seed=37):
    """Resample whole calendar-week clusters, preserving within-week outcomes."""
    correct = np.asarray(correct, dtype=float)
    weeks = np.asarray(weeks)
    if correct.ndim != 2 or len(correct) != len(weeks) or not len(correct):
        raise ValueError('Expected nonempty fixture-by-model matrix and aligned weeks')
    groups = np.unique(weeks)
    totals = np.array([correct[weeks == w].sum(axis=0) for w in groups])
    counts = np.array([(weeks == w).sum() for w in groups])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(repetitions, len(groups)))
    return totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]


def main():
    # One runnable self-check: identical outcomes must have zero paired difference.
    sample = weekly_bootstrap([[1,1],[0,0],[1,1]], ['a','a','b'], 100)
    assert np.array_equal(sample[:,0], sample[:,1])
    assert np.all((sample >= 0) & (sample <= 1))
    result = run()
    test, models, cols = result[4][2], result[9], result[10]
    predictions = test[['season','match_date','home_team','away_team','result']].copy()
    names = list(models)
    for name, model in models.items(): predictions[name] = model.predict(test[cols])
    weeks = predictions.match_date.dt.to_period('W-SUN').astype(str)
    correct = np.column_stack([predictions[n].eq(predictions.result) for n in names])
    boot = weekly_bootstrap(correct, weeks)
    rows = []
    for j, name in enumerate(names):
        low, high = np.quantile(boot[:,j], [.025,.975])
        dl, dh = np.quantile(boot[:,j]-boot[:,0], [.025,.975])
        rows.append({'model':name,'accuracy':float(correct[:,j].mean()),'accuracy_lower_95':float(low),'accuracy_upper_95':float(high),'accuracy_minus_majority':float((correct[:,j].astype(float)-correct[:,0]).mean()),'difference_lower_95':float(dl),'difference_upper_95':float(dh)})
    intervals = pd.DataFrame(rows)
    predictions.to_csv(OUT/'test_predictions.csv',index=False)
    intervals.to_csv(OUT/'accuracy_uncertainty.csv',index=False)
    errors = []
    for name in names:
        for label in LABELS:
            mask=predictions.result.eq(label)
            errors.append({'model':name,'actual_class':label,'support':int(mask.sum()),'predicted_count':int(predictions[name].eq(label).sum()),'correct':int((mask & predictions[name].eq(label)).sum())})
    pd.DataFrame(errors).to_csv(OUT/'class_error_summary.csv',index=False)
    monthly=[]
    for month, group in predictions.groupby(predictions.match_date.dt.to_period('M')):
        monthly.append({'month':str(month),'fixtures':len(group),**{name:float(group[name].eq(group.result).mean()) for name in names}})
    pd.DataFrame(monthly).to_csv(OUT/'monthly_test_accuracy.csv',index=False)
    metadata={'method':'Percentile bootstrap, whole calendar-week clusters W-SUN; paired resamples shared by models','replications':5000,'seed':37,'fixtures':len(test),'week_clusters':int(weeks.nunique()),'limitations':['Post-hoc descriptive analysis of an already observed test season, not a new confirmatory test','Assumes week clusters are approximately exchangeable; serial dependence across weeks and repeated teams remain','Conditions on frozen fitted models and this season; excludes retraining variability, source error and future-season shift','Intervals cover accuracy only, not macro-F1 or class recall; no formal significance or future-performance guarantee']}
    (OUT/'uncertainty_method.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    lines=['# Độ bất định và lỗi của mô hình cố định','','## Phương pháp và phạm vi','',f"Giữ nguyên mô hình đã chọn bằng validation. Phân tích hậu nghiệm trên {len(test)} trận test, {weeks.nunique()} cụm tuần lịch kết thúc Chủ nhật. Bootstrap 5.000 lần, seed 37: lấy mẫu lại nguyên tuần có hoàn lại, cùng mẫu cho tất cả mô hình; tính accuracy có trọng số theo số trận được lấy. Khoảng percentile 2,5%–97,5%. Không chọn lại mô hình hoặc tham số.",'','| Mô hình | Accuracy | Khoảng bootstrap 95% | Chênh baseline | Khoảng chênh 95% |','|---|---:|---|---:|---|']
    for r in intervals.itertuples(index=False):
        lines.append(f'| {r.model} | {r.accuracy:.2%} | [{r.accuracy_lower_95:.2%}; {r.accuracy_upper_95:.2%}] | {r.accuracy_minus_majority*100:.2f} điểm % | [{r.difference_lower_95*100:.2f}; {r.difference_upper_95*100:.2f}] điểm % |')
    lines += ['','## Không suy diễn quá mức','','Khoảng chênh chứa 0 nghĩa là phương pháp này chưa phân biệt rõ cải thiện accuracy với biến động lấy mẫu. Nếu không chứa 0, vẫn không được khẳng định mô hình chắc chắn tốt hơn ở mùa tương lai: đây là phân tích hậu nghiệm, giả định trao đổi được giữa các tuần, chưa giải quyết phụ thuộc qua tuần hoặc đội lặp. Không kiểm định nhiều giả thuyết và không tính bất định do huấn luyện lại. Không phải khoảng dự đoán kết quả từng trận.','','Macro-F1 và recall vẫn báo riêng; khoảng accuracy không che việc cả ba mô hình bỏ lỡ toàn bộ lớp hòa. `class_error_summary.csv` có support, số lần dự đoán mỗi lớp, số đúng; `monthly_test_accuracy.csv` chia lỗi theo tháng nhưng không dùng để điều chỉnh mô hình.','','## Bằng chứng tái lập','','`test_predictions.csv`: mọi dự đoán, không chỉ trận sai. `accuracy_uncertainty.csv`: kết quả số đầy đủ. `uncertainty_method.json`: seed, cụm, số lần và giả định. `python evaluate_uncertainty.py` tái tạo offline; assertion kiểm tra hai mô hình dự đoán giống nhau có chênh bootstrap bằng 0.']
    (ROOT/'DO_BAT_DINH_VA_PHAN_TICH_LOI.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(intervals.to_string(index=False))
    print('PASS: paired week-cluster bootstrap self-check; frozen predictions, class and monthly errors saved')


if __name__ == '__main__': main()
