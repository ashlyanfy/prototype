import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150
sns.set_style("whitegrid")
os.makedirs('figures', exist_ok=True)

df = pd.read_csv('data/network_physical_dataset.csv')
print(f"Датасет загружен: {df.shape}")

physical_features = ['snr_db', 'ber', 'latency_ms', 'jitter_ms', 'packet_loss_pct',
                     'crc_errors', 'temperature_c', 'cpu_load_pct',
                     'bandwidth_usage_pct', 'signal_attenuation_db']

fig, ax = plt.subplots(figsize=(8, 5))
colors = {'normal': '#2ecc71', 'warning': '#f39c12', 'critical': '#e74c3c'}
counts = df['label'].value_counts()
bars = ax.bar(counts.index, counts.values, color=[colors[x] for x in counts.index],
              edgecolor='black', linewidth=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            str(val), ha='center', fontweight='bold', fontsize=14)
ax.set_title('Распределение классов в датасете', fontsize=16, fontweight='bold')
ax.set_ylabel('Количество записей')
plt.tight_layout()
plt.savefig('figures/01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/01_class_distribution.png")

fig, ax = plt.subplots(figsize=(12, 10))
corr = df[physical_features].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={'label': 'Коэффициент корреляции'})
ax.set_title('Корреляционная матрица физических параметров', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/02_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/02_correlation_matrix.png")

key_params = ['snr_db', 'latency_ms', 'packet_loss_pct', 'temperature_c', 'cpu_load_pct']
param_labels = ['SNR (дБ)', 'Латентность (мс)', 'Потеря пакетов (%)',
                'Температура (°C)', 'Загрузка CPU (%)']

fig, axes = plt.subplots(1, 5, figsize=(22, 5))
for i, (param, label) in enumerate(zip(key_params, param_labels)):
    order = ['normal', 'warning', 'critical']
    palette = [colors[x] for x in order]
    sns.boxplot(data=df, x='label', y=param, order=order,
                palette=palette, ax=axes[i])
    axes[i].set_title(label, fontsize=13, fontweight='bold')
    axes[i].set_xlabel('')
    axes[i].set_ylabel('')

fig.suptitle('Физические параметры по классам аномалий', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/03_boxplot_parameters.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/03_boxplot_parameters.png")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
plot_params = ['snr_db', 'latency_ms', 'packet_loss_pct',
               'temperature_c', 'cpu_load_pct', 'signal_attenuation_db']
plot_labels = ['SNR (дБ)', 'Латентность (мс)', 'Потеря пакетов (%)',
               'Температура (°C)', 'Загрузка CPU (%)', 'Затухание сигнала (дБ)']

for i, (param, label) in enumerate(zip(plot_params, plot_labels)):
    ax = axes[i // 3][i % 3]
    for cls in ['normal', 'warning', 'critical']:
        subset = df[df['label'] == cls][param]
        ax.hist(subset, bins=40, alpha=0.5, label=cls, color=colors[cls], density=True)
    ax.set_title(label, fontsize=13, fontweight='bold')
    ax.legend()

fig.suptitle('Распределение физических параметров по классам', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/04_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/04_distributions.png")

fig, ax = plt.subplots(figsize=(14, 6))
device_anomaly = df[df['label'] != 'normal'].groupby(['device_name', 'label']).size().unstack(fill_value=0)
device_anomaly.plot(kind='bar', stacked=True, color=['#f39c12', '#e74c3c'], ax=ax, edgecolor='black', linewidth=0.5)
ax.set_title('Количество аномалий по устройствам сети', fontsize=16, fontweight='bold')
ax.set_ylabel('Количество аномалий')
ax.set_xlabel('Устройство')
plt.xticks(rotation=45, ha='right')
ax.legend(title='Класс')
plt.tight_layout()
plt.savefig('figures/05_anomalies_by_device.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/05_anomalies_by_device.png")


fig, ax = plt.subplots(figsize=(10, 7))
for cls in ['normal', 'warning', 'critical']:
    subset = df[df['label'] == cls]
    ax.scatter(subset['snr_db'], subset['latency_ms'], alpha=0.3,
               label=cls, color=colors[cls], s=15)
ax.set_xlabel('SNR (дБ)', fontsize=13)
ax.set_ylabel('Латентность (мс)', fontsize=13)
ax.set_title('Зависимость латентности от SNR', fontsize=16, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig('figures/06_snr_vs_latency.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/06_snr_vs_latency.png")

print("\n✅ Все графики сохранены в папку figures/")
print("   Используйте их в статье (Раздел: Результаты)")
