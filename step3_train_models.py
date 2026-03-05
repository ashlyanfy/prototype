import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, f1_score,
                             accuracy_score, precision_score, recall_score)
import warnings
import os

warnings.filterwarnings('ignore')
os.makedirs('figures', exist_ok=True)
os.makedirs('models', exist_ok=True)

plt.rcParams['figure.dpi'] = 150
sns.set_style("whitegrid")



print("  ОБУЧЕНИЕ ML МОДЕЛЕЙ")


df = pd.read_csv('data/network_physical_dataset.csv')

feature_cols = ['snr_db', 'ber', 'latency_ms', 'jitter_ms', 'packet_loss_pct',
                'crc_errors', 'temperature_c', 'cpu_load_pct',
                'bandwidth_usage_pct', 'signal_attenuation_db']

X = df[feature_cols].values
y_text = df['label'].values

le = LabelEncoder()
le.fit(['normal', 'warning', 'critical'])
y = le.transform(y_text)


y_binary = (y > 0).astype(int)


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
y_test_binary = (y_test > 0).astype(int)
y_train_binary = (y_train > 0).astype(int)

print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"Признаки: {feature_cols}")

results = {}



print("МОДЕЛЬ 1: Isolation Forest")


iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.2,  
    max_samples='auto',
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train)

y_pred_iso = iso_forest.predict(X_test)
y_pred_iso_binary = (y_pred_iso == -1).astype(int)  


y_scores_iso = -iso_forest.score_samples(X_test)  

acc_iso = accuracy_score(y_test_binary, y_pred_iso_binary)
f1_iso = f1_score(y_test_binary, y_pred_iso_binary)
prec_iso = precision_score(y_test_binary, y_pred_iso_binary)
rec_iso = recall_score(y_test_binary, y_pred_iso_binary)
auc_iso = roc_auc_score(y_test_binary, y_scores_iso)

results['Isolation Forest'] = {
    'accuracy': acc_iso, 'precision': prec_iso,
    'recall': rec_iso, 'f1': f1_iso, 'auc': auc_iso
}

print(f"  Accuracy:  {acc_iso:.4f}")
print(f"  Precision: {prec_iso:.4f}")
print(f"  Recall:    {rec_iso:.4f}")
print(f"  F1-Score:  {f1_iso:.4f}")
print(f"  ROC-AUC:   {auc_iso:.4f}")


print("МОДЕЛЬ 2: Random Forest (3 класса)")


rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_proba_rf = rf_model.predict_proba(X_test)

y_pred_rf_binary = (y_pred_rf > 0).astype(int)
y_scores_rf = 1 - y_proba_rf[:, 0]  

acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')
prec_rf = precision_score(y_test, y_pred_rf, average='weighted')
rec_rf = recall_score(y_test, y_pred_rf, average='weighted')
auc_rf = roc_auc_score(y_test_binary, y_scores_rf)

results['Random Forest'] = {
    'accuracy': acc_rf, 'precision': prec_rf,
    'recall': rec_rf, 'f1': f1_rf, 'auc': auc_rf
}

print(f"  Accuracy:  {acc_rf:.4f}")
print(f"  Precision: {prec_rf:.4f}")
print(f"  Recall:    {rec_rf:.4f}")
print(f"  F1-Score:  {f1_rf:.4f}")
print(f"  ROC-AUC:   {auc_rf:.4f}")

print("\n  Classification Report (3 класса):")
print(classification_report(y_test, y_pred_rf, target_names=['normal', 'warning', 'critical']))


importances = rf_model.feature_importances_
feat_imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': importances
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(feat_imp['feature'], feat_imp['importance'], color='#3498db', edgecolor='black', linewidth=0.5)
ax.set_title('Важность физических параметров (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Важность признака')
plt.tight_layout()
plt.savefig('figures/07_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/07_feature_importance.png")

print("\n" + "-" * 60)
print("МОДЕЛЬ 3: Autoencoder")
print("-" * 60)

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping


    X_train_normal = X_train[y_train == 0]
    print(f"  Обучение на {X_train_normal.shape[0]} нормальных записях")


    input_dim = X_train.shape[1]
    input_layer = Input(shape=(input_dim,))

    encoded = Dense(32, activation='relu')(input_layer)
    encoded = Dropout(0.2)(encoded)
    encoded = Dense(16, activation='relu')(encoded)
    encoded = Dense(8, activation='relu')(encoded)

    decoded = Dense(16, activation='relu')(encoded)
    decoded = Dropout(0.2)(decoded)
    decoded = Dense(32, activation='relu')(decoded)
    decoded = Dense(input_dim, activation='linear')(decoded)

    autoencoder = Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = autoencoder.fit(
        X_train_normal, X_train_normal,
        epochs=50,
        batch_size=64,
        validation_split=0.15,
        callbacks=[early_stop],
        verbose=0
    )
    print(f"  Обучение завершено за {len(history.history['loss'])} эпох")

    X_test_reconstructed = autoencoder.predict(X_test, verbose=0)
    reconstruction_error = np.mean(np.power(X_test - X_test_reconstructed, 2), axis=1)

    X_train_normal_reconstructed = autoencoder.predict(X_train_normal, verbose=0)
    train_error = np.mean(np.power(X_train_normal - X_train_normal_reconstructed, 2), axis=1)
    threshold = np.percentile(train_error, 95)
    print(f"  Порог reconstruction error: {threshold:.4f}")

    y_pred_ae_binary = (reconstruction_error > threshold).astype(int)

    acc_ae = accuracy_score(y_test_binary, y_pred_ae_binary)
    f1_ae = f1_score(y_test_binary, y_pred_ae_binary)
    prec_ae = precision_score(y_test_binary, y_pred_ae_binary)
    rec_ae = recall_score(y_test_binary, y_pred_ae_binary)
    auc_ae = roc_auc_score(y_test_binary, reconstruction_error)

    results['Autoencoder'] = {
        'accuracy': acc_ae, 'precision': prec_ae,
        'recall': rec_ae, 'f1': f1_ae, 'auc': auc_ae
    }

    print(f"  Accuracy:  {acc_ae:.4f}")
    print(f"  Precision: {prec_ae:.4f}")
    print(f"  Recall:    {rec_ae:.4f}")
    print(f"  F1-Score:  {f1_ae:.4f}")
    print(f"  ROC-AUC:   {auc_ae:.4f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    for cls, color, lbl in [(0, '#2ecc71', 'Normal'), (1, '#e74c3c', 'Anomaly')]:
        mask = y_test_binary == cls
        ax.hist(reconstruction_error[mask], bins=50, alpha=0.6, label=lbl, color=color, density=True)
    ax.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Порог = {threshold:.3f}')
    ax.set_title('Распределение Reconstruction Error (Autoencoder)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Reconstruction Error (MSE)')
    ax.set_ylabel('Плотность')
    ax.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig('figures/08_autoencoder_error.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [✓] figures/08_autoencoder_error.png")


    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax.set_title('Кривая обучения Autoencoder', fontsize=14, fontweight='bold')
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('MSE Loss')
    ax.legend()
    plt.tight_layout()
    plt.savefig('figures/09_autoencoder_training.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [✓] figures/09_autoencoder_training.png")

    ae_scores = reconstruction_error

except ImportError:
    print("  ⚠ TensorFlow не установлен. Пропускаем Autoencoder.")
    print("  Установите: pip install tensorflow")
    ae_scores = None


print("  СРАВНЕНИЕ МОДЕЛЕЙ")


results_df = pd.DataFrame(results).T
results_df = results_df.round(4)
print(results_df.to_string())
results_df.to_csv('data/model_comparison.csv')
print("\n  [✓] data/model_comparison.csv")



fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Warning', 'Critical'],
            yticklabels=['Normal', 'Warning', 'Critical'], ax=ax)
ax.set_title('Confusion Matrix — Random Forest', fontsize=14, fontweight='bold')
ax.set_ylabel('Истинный класс')
ax.set_xlabel('Предсказанный класс')
plt.tight_layout()
plt.savefig('figures/10_confusion_matrix_rf.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/10_confusion_matrix_rf.png")

fig, ax = plt.subplots(figsize=(9, 7))


fpr_iso, tpr_iso, _ = roc_curve(y_test_binary, y_scores_iso)
ax.plot(fpr_iso, tpr_iso, label=f'Isolation Forest (AUC={auc_iso:.3f})',
        linewidth=2, color='#e74c3c')

# Random Forest ROC
fpr_rf, tpr_rf, _ = roc_curve(y_test_binary, y_scores_rf)
ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={auc_rf:.3f})',
        linewidth=2, color='#3498db')


if ae_scores is not None:
    fpr_ae, tpr_ae, _ = roc_curve(y_test_binary, ae_scores)
    ax.plot(fpr_ae, tpr_ae, label=f'Autoencoder (AUC={auc_ae:.3f})',
            linewidth=2, color='#2ecc71')

ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)
ax.set_title('ROC-кривые — Сравнение моделей', fontsize=16, fontweight='bold')
ax.set_xlabel('False Positive Rate', fontsize=13)
ax.set_ylabel('True Positive Rate', fontsize=13)
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig('figures/11_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/11_roc_curves.png")


fig, ax = plt.subplots(figsize=(12, 6))
metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
x = np.arange(len(metrics))
width = 0.25
model_names = list(results.keys())
colors_bar = ['#e74c3c', '#3498db', '#2ecc71']

for i, model_name in enumerate(model_names):
    values = [results[model_name][m] for m in metrics]
    bars = ax.bar(x + i * width, values, width, label=model_name,
                  color=colors_bar[i], edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')

ax.set_xticks(x + width)
ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'])
ax.set_ylim(0, 1.15)
ax.set_title('Сравнение метрик моделей', fontsize=16, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig('figures/12_metrics_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/12_metrics_comparison.png")

print("\n✅ Обучение завершено! Все результаты в папках data/ и figures/")
