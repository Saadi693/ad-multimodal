import os, glob, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import label_binarize
os.makedirs('figures/cv5', exist_ok=True)
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
models_order = ['densenet_full', 'resnet18_full', 'densenet_none', 'resnet18_none', 'tabular_full']
labels_pretty = [
    'DenseNet-121 (Multimodal)', 'ResNet-18 (Multimodal)',
    'DenseNet-121 (3D MRI)', 'ResNet-18 (3D MRI)', 'Tabular (Full + APOE4)'
]
# Pool out-of-fold predictions across folds 0..4
pooled_preds = {}
fold_logs = {}
for m in models_order:
    pred_files = sorted(glob.glob(f'runs_cv5/{m}_fold*/test_predictions.csv'))
    if not pred_files:
        pred_files = sorted(glob.glob(f'runs_cv5/**/{m}_fold*/test_predictions.csv', recursive=True))
    pooled_preds[m] = pd.concat([pd.read_csv(f) for f in pred_files], ignore_index=True)
    log_files = sorted(glob.glob(f'runs_cv5/{m}_fold*/log.csv'))
    if not log_files:
        log_files = sorted(glob.glob(f'runs_cv5/**/{m}_fold*/log.csv', recursive=True))
    fold_logs[m] = [pd.read_csv(f) for f in log_files]
# --- FIGURE 1: Pooled cv5 Performance & Paired Gain Over Tabular ---
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
y_pos = np.arange(len(models_order))
h = 0.26
f1_vals, bal_vals, auc_vals = [], [], []
c_f1_vals, nc_f1_vals = [], []
for m in models_order:
    df = pooled_preds[m]
    y_t, y_p = df['label'].values, df['pred'].values
    y_pr = df[['p_CN', 'p_MCI', 'p_AD']].values
    f1_vals.append(f1_score(y_t, y_p, average='macro'))
    bal_vals.append(balanced_accuracy_score(y_t, y_p))
    auc_vals.append(roc_auc_score(y_t, y_pr, multi_class='ovr', average='macro'))
    df_c = df[df['apoe4_carrier'] == 1]
    df_nc = df[df['apoe4_carrier'] == 0]
    c_f1_vals.append(f1_score(df_c['label'], df_c['pred'], average='macro'))
    nc_f1_vals.append(f1_score(df_nc['label'], df_nc['pred'], average='macro'))
axes[0].barh(y_pos - h, f1_vals, h, label='Macro-F1', color='#1f77b4')
axes[0].barh(y_pos, bal_vals, h, label='Balanced Accuracy', color='#2ca02c')
axes[0].barh(y_pos + h, auc_vals, h, label='Macro ROC-AUC', color='#ff7f0e')
axes[0].set_yticks(y_pos); axes[0].set_yticklabels(labels_pretty, fontsize=9.5); axes[0].invert_yaxis()
axes[0].set_xlim(0, 0.80); axes[0].set_xlabel('Score (Pooled 5-Fold CV, n=546)')
axes[0].set_title('Overall Pooled Performance (cv5)', fontweight='bold')
axes[0].axvline(f1_vals[-1], color='#1f77b4', linestyle='--', alpha=0.5, lw=1)
axes[0].legend(loc='lower right', fontsize=8); axes[0].grid(axis='x', linestyle=':', alpha=0.5)
for i, (f1, auc_v) in enumerate(zip(f1_vals, auc_vals)):
    axes[0].text(f1 + 0.008, i - h, f'{f1:.3f}', va='center', fontsize=8, color='#1f77b4', fontweight='bold')
    axes[0].text(auc_v + 0.008, i + h, f'{auc_v:.3f}', va='center', fontsize=8, color='#d95f02')
# Panel B: Paired bootstrap diff vs tabular_full (from summarize.py output)
diff_models = ['densenet_full', 'resnet18_full', 'densenet_none', 'resnet18_none']
diff_labels = ['DenseNet-121\n(Multimodal)', 'ResNet-18\n(Multimodal)', 'DenseNet-121\n(3D MRI)', 'ResNet-18\n(3D MRI)']
diffs = [0.071, 0.061, 0.056, 0.017]
ci_low = [0.071 - 0.028, 0.061 - 0.018, 0.056 - (-0.006), 0.017 - (-0.043)]
ci_high = [0.114 - 0.071, 0.108 - 0.061, 0.114 - 0.056, 0.075 - 0.017]
colors_d = ['#1b9e77', '#1b9e77', '#7570b3', '#7570b3']
y_d = np.arange(len(diff_models))
axes[1].axvline(0, color='#d62728', linestyle='--', lw=1.2, label='Tabular Baseline (0.000)')
for i in range(len(diff_models)):
    axes[1].errorbar(diffs[i], y_d[i], xerr=[[ci_low[i]], [ci_high[i]]], fmt='o', color=colors_d[i],
                     ecolor=colors_d[i], elinewidth=2.2, capsize=4, markersize=7)
    sig = ' *' if (diffs[i] - ci_low[i]) > 0 else ''
    axes[1].text(diffs[i], y_d[i] - 0.18, f'+{diffs[i]:.3f}{sig}', ha='center', fontsize=8.5, fontweight='bold', color=colors_d[i])
axes[1].set_yticks(y_d); axes[1].set_yticklabels(diff_labels, fontsize=9); axes[1].invert_yaxis()
axes[1].set_xlim(-0.06, 0.14); axes[1].set_xlabel('Paired ? Macro-F1 (95% Bootstrap CI)')
axes[1].set_title('Paired Gain vs. Tabular Baseline (*p < 0.05)', fontweight='bold')
axes[1].grid(True, linestyle=':', alpha=0.5)
# Panel C: APOE4 Carrier vs Non-Carrier
axes[2].barh(y_pos - 0.17, c_f1_vals, 0.34, label='APOE e4 Carrier (n=249)', color='#d62728')
axes[2].barh(y_pos + 0.17, nc_f1_vals, 0.34, label='APOE e4 Non-Carrier (n=297)', color='#4c78a8')
axes[2].set_yticks(y_pos); axes[2].set_yticklabels(['']*len(models_order)); axes[2].invert_yaxis()
axes[2].set_xlim(0, 0.60); axes[2].set_xlabel('Pooled Macro-F1 Score')
axes[2].set_title('APOE e4 Carrier Stratification (cv5)', fontweight='bold')
axes[2].legend(loc='lower right', fontsize=8); axes[2].grid(axis='x', linestyle=':', alpha=0.5)
for i, (cf, ncf) in enumerate(zip(c_f1_vals, nc_f1_vals)):
    axes[2].text(cf + 0.008, i - 0.17, f'{cf:.3f}', va='center', fontsize=8, color='#d62728')
    axes[2].text(ncf + 0.008, i + 0.17, f'{ncf:.3f}', va='center', fontsize=8, color='#4c78a8')
plt.tight_layout()
plt.savefig('figures/cv5/fig1_model_comparison_cv5.png')
plt.close()
# --- FIGURE 2: Pooled ROC Curves & Confusion Matrices ---
key_models = ['tabular_full', 'densenet_none', 'densenet_full', 'resnet18_full']
key_titles = ['Tabular Baseline\n(Full + APOE4)', 'DenseNet-121\n(3D MRI Only)', 'DenseNet-121\n(Multimodal)', 'ResNet-18\n(Multimodal)']
fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
class_names = ['CN', 'MCI', 'AD']
colors_cls = ['#1b9e77', '#d95f02', '#7570b3']
for idx, (m, title) in enumerate(zip(key_models, key_titles)):
    df_p = pooled_preds[m]
    y_t, y_p = df_p['label'].values, df_p['pred'].values
    y_pr = df_p[['p_CN', 'p_MCI', 'p_AD']].values
    y_bin = label_binarize(y_t, classes=[0, 1, 2])
    ax_r = axes[0, idx]
    for c_i, (cname, col) in enumerate(zip(class_names, colors_cls)):
        fpr, tpr, _ = roc_curve(y_bin[:, c_i], y_pr[:, c_i])
        ax_r.plot(fpr, tpr, color=col, lw=1.7, label=f'{cname} (AUC={auc(fpr, tpr):.2f})')
    ax_r.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
    m_auc = roc_auc_score(y_t, y_pr, multi_class='ovr', average='macro')
    ax_r.set_title(f'{title}\nMacro-AUC = {m_auc:.3f}', fontsize=9.5, fontweight='bold')
    ax_r.set_xlabel('False Positive Rate', fontsize=8.5)
    if idx == 0: ax_r.set_ylabel('True Positive Rate', fontsize=8.5)
    ax_r.legend(loc='lower right', fontsize=7.5); ax_r.grid(True, linestyle=':', alpha=0.4)
    ax_c = axes[1, idx]
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    ax_c.imshow(cm_norm, cmap='Blues', vmin=0, vmax=0.75)
    ax_c.set_xticks([0, 1, 2]); ax_c.set_yticks([0, 1, 2])
    ax_c.set_xticklabels(class_names, fontsize=8.5); ax_c.set_yticklabels(class_names, fontsize=8.5)
    ax_c.set_xlabel('Predicted Stage', fontsize=8.5)
    if idx == 0: ax_c.set_ylabel('True Stage', fontsize=8.5)
    m_f1 = f1_score(y_t, y_p, average='macro')
    ax_c.set_title(f'Pooled Confusion (F1={m_f1:.3f})', fontsize=9)
    for r in range(3):
        for c_i in range(3):
            ax_c.text(c_i, r, f'{cm[r, c_i]}\n({cm_norm[r, c_i]*100:.0f}%)', ha='center', va='center',
                      color='white' if cm_norm[r, c_i] > 0.42 else 'black', fontsize=8.5, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/cv5/fig2_roc_and_confusion_cv5.png')
plt.close()
# --- FIGURE 3: Mean +/- SD Learning Curves Across 5 Folds ---
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
curve_models = ['densenet_full', 'resnet18_full', 'densenet_none', 'resnet18_none', 'tabular_full']
curve_labels = ['DenseNet-121 (Multimodal)', 'ResNet-18 (Multimodal)', 'DenseNet-121 (3D MRI)', 'ResNet-18 (3D MRI)', 'Tabular (Full)']
curve_colors = ['#ff7f0e', '#d62728', '#1f77b4', '#2ca02c', '#7f7f7f']
for m, lbl, col in zip(curve_models, curve_labels, curve_colors):
    df_cat = pd.concat(fold_logs[m], ignore_index=True)
    grp = df_cat.groupby('epoch').agg(
        loss_mean=('train_loss', 'mean'), loss_sd=('train_loss', 'std'),
        f1_mean=('val_macro_f1', 'mean'), f1_sd=('val_macro_f1', 'std'),
        cnt=('train_loss', 'count')
    )
    grp = grp[grp['cnt'] >= 3]
    ep = grp.index.values
    axes[0].plot(ep, grp['loss_mean'], label=lbl, color=col, lw=1.7)
    axes[0].fill_between(ep, grp['loss_mean'] - grp['loss_sd'], grp['loss_mean'] + grp['loss_sd'], color=col, alpha=0.12)
    axes[1].plot(ep, grp['f1_mean'], label=lbl, color=col, lw=1.7)
    axes[1].fill_between(ep, grp['f1_mean'] - grp['f1_sd'], grp['f1_mean'] + grp['f1_sd'], color=col, alpha=0.12)
axes[0].set_title('5-Fold Training Loss (Mean +/- SD)', fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].legend(fontsize=8.5); axes[0].grid(True, linestyle=':', alpha=0.5)
axes[1].set_title('5-Fold Validation Macro-F1 (Mean +/- SD)', fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Validation Macro-F1')
axes[1].legend(fontsize=8.5, loc='lower right'); axes[1].grid(True, linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig('figures/cv5/fig3_learning_curves_cv5.png')
plt.close()
print('Saved all 3 pooled cv5 thesis figures in figures/cv5/')
