import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize
plt.rcParams['savefig.dpi'] = 300
models_order = [
    'densenet_none', 'resnet18_none', 'densenet_demographics',
    'resnet18_full', 'densenet_full', 'tabular_demographics',
    'resnet18_demographics', 'tabular_full'
]
labels_pretty = [
    'DenseNet-121 (MRI)', 'ResNet-18 (MRI)', 'DenseNet-121 (+Demo)',
    'ResNet-18 (Multimodal)', 'DenseNet-121 (Multimodal)', 'Tabular (Demo)',
    'ResNet-18 (+Demo)', 'Tabular (Full + APOE4)'
]
metrics_map = {m: json.load(open(f'runs_dev0/{m}_dev0/metrics.json')) for m in models_order}
preds_map = {m: pd.read_csv(f'runs_dev0/{m}_dev0/test_predictions.csv') for m in models_order}
logs_map = {m: pd.read_csv(f'runs_dev0/{m}_dev0/log.csv') for m in models_order}
# Fig 1
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
y_pos, h = np.arange(len(models_order)), 0.26
axes[0].barh(y_pos - h, [metrics_map[m]['test']['macro_f1'] for m in models_order], h, label='Macro-F1', color='#1f77b4')
axes[0].barh(y_pos, [metrics_map[m]['test']['balanced_accuracy'] for m in models_order], h, label='Balanced Accuracy', color='#2ca02c')
axes[0].barh(y_pos + h, [metrics_map[m]['test']['auc_ovr_macro'] for m in models_order], h, label='Macro ROC-AUC', color='#ff7f0e')
axes[0].set_yticks(y_pos); axes[0].set_yticklabels(labels_pretty, fontsize=9); axes[0].invert_yaxis()
axes[0].set_xlim(0, 0.82); axes[0].set_xlabel('Score (Test Set, n=83)')
axes[0].set_title('Overall Model Performance Comparison (dev0)', fontweight='bold')
axes[0].legend(loc='lower right', fontsize=8.5); axes[0].grid(axis='x', linestyle=':', alpha=0.5)
axes[1].barh(y_pos - 0.17, [metrics_map[m]['test_by_apoe4_carrier']['carrier']['macro_f1'] for m in models_order], 0.34, label='APOE e4 Carrier (n=38)', color='#d62728')
axes[1].barh(y_pos + 0.17, [metrics_map[m]['test_by_apoe4_carrier']['non_carrier']['macro_f1'] for m in models_order], 0.34, label='APOE e4 Non-Carrier (n=45)', color='#4c78a8')
axes[1].set_yticks(y_pos); axes[1].set_yticklabels(['']*len(models_order)); axes[1].invert_yaxis()
axes[1].set_xlim(0, 0.65); axes[1].set_xlabel('Macro-F1 Score')
axes[1].set_title('Subgroup Stratification by APOE e4 Carrier Status', fontweight='bold')
axes[1].legend(loc='lower right', fontsize=8.5); axes[1].grid(axis='x', linestyle=':', alpha=0.5)
plt.tight_layout(); plt.savefig('figures/dev0/fig1_model_comparison_dev0.png'); plt.close()
# Fig 2
key_models = ['tabular_full', 'densenet_none', 'densenet_full', 'resnet18_full']
key_titles = ['Tabular Baseline (Full + APOE4)', 'DenseNet-121 (MRI Only)', 'DenseNet-121 (Multimodal)', 'ResNet-18 (Multimodal)']
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for idx, (m, title) in enumerate(zip(key_models, key_titles)):
    df_p = preds_map[m]
    y_bin = label_binarize(df_p['label'].values, classes=[0, 1, 2])
    y_prob = df_p[['p_CN', 'p_MCI', 'p_AD']].values
    for c_i, (cname, col) in enumerate(zip(['CN', 'MCI', 'AD'], ['#1b9e77', '#d95f02', '#7570b3'])):
        fpr, tpr, _ = roc_curve(y_bin[:, c_i], y_prob[:, c_i])
        axes[0, idx].plot(fpr, tpr, color=col, lw=1.6, label=f'{cname} (AUC={auc(fpr, tpr):.2f})')
    axes[0, idx].plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
    axes[0, idx].set_title(f"{title}\nMacro-AUC = {metrics_map[m]['test']['auc_ovr_macro']:.3f}", fontsize=9.5, fontweight='bold')
    axes[0, idx].legend(loc='lower right', fontsize=7.5); axes[0, idx].grid(True, linestyle=':', alpha=0.4)
    cm = confusion_matrix(df_p['label'].values, df_p['pred'].values, labels=[0, 1, 2])
    axes[1, idx].imshow(cm, cmap='Blues', vmin=0, vmax=22)
    axes[1, idx].set_xticks([0, 1, 2]); axes[1, idx].set_yticks([0, 1, 2])
    axes[1, idx].set_xticklabels(['CN', 'MCI', 'AD']); axes[1, idx].set_yticklabels(['CN', 'MCI', 'AD'])
    axes[1, idx].set_title(f"Confusion Matrix (F1={metrics_map[m]['test']['macro_f1']:.3f})", fontsize=9)
    for r in range(3):
        for c_i in range(3):
            axes[1, idx].text(c_i, r, str(cm[r, c_i]), ha='center', va='center', color='white' if cm[r, c_i] > 12 else 'black', fontweight='bold')
plt.tight_layout(); plt.savefig('figures/dev0/fig2_roc_and_confusion_dev0.png'); plt.close()
# Fig 3
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for m, lbl, col in zip(['densenet_none', 'densenet_full', 'resnet18_none', 'resnet18_full', 'tabular_full'],
                       ['DenseNet-121 (MRI)', 'DenseNet-121 (Multimodal)', 'ResNet-18 (MRI)', 'ResNet-18 (Multimodal)', 'Tabular (Full)'],
                       ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#7f7f7f']):
    axes[0].plot(logs_map[m]['epoch'], logs_map[m]['train_loss'], label=lbl, color=col, lw=1.6)
    axes[1].plot(logs_map[m]['epoch'], logs_map[m]['val_macro_f1'], label=lbl, color=col, lw=1.6)
axes[0].set_title('Training Loss Trajectory'); axes[0].legend(fontsize=8.5); axes[0].grid(True, linestyle=':', alpha=0.5)
axes[1].set_title('Validation Macro-F1 Trajectory'); axes[1].legend(fontsize=8.5, loc='lower right'); axes[1].grid(True, linestyle=':', alpha=0.5)
plt.tight_layout(); plt.savefig('figures/dev0/fig3_learning_curves_dev0.png'); plt.close()
print('Generated all 3 figures in figures/dev0/')
