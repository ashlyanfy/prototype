#это симуляция деградации физического канала связи (SNR) и её влияние на предсказания модели для критической  системы (Server1)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
import os

warnings.filterwarnings('ignore')
os.makedirs('figures', exist_ok=True)

plt.rcParams['figure.dpi'] = 150
sns.set_style("whitegrid")

df = pd.read_csv('data/network_physical_dataset.csv')

feature_cols = ['snr_db', 'ber', 'latency_ms', 'jitter_ms', 'packet_loss_pct',
                'crc_errors', 'temperature_c', 'cpu_load_pct',
                'bandwidth_usage_pct', 'signal_attenuation_db']

X = df[feature_cols].values
le = LabelEncoder()
le.fit(['normal', 'warning', 'critical'])
y = le.transform(df['label'].values)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_scaled, y)



print("  СИМУЛЯЦИЯ ДЕГРАДАЦИИ ФИЗИЧЕСКОГО КАНАЛА")


base_record = {
    'snr_db': 35,
    'ber': 1e-9,
    'latency_ms': 10,
    'jitter_ms': 1,
    'packet_loss_pct': 0.1,
    'crc_errors': 0,
    'temperature_c': 40,
    'cpu_load_pct': 30,
    'bandwidth_usage_pct': 40,
    'signal_attenuation_db': 5,
}

snr_levels = np.arange(40, 0, -1)  # от 40 дБ до 1 дБ
predictions = []
probabilities = {'normal': [], 'warning': [], 'critical': []}

for snr in snr_levels:
    record = base_record.copy()
    record['snr_db'] = snr

    degradation = max(0, (35 - snr) / 35) 
    record['ber'] = 1e-9 * (10 ** (degradation * 6))        
    record['latency_ms'] = 10 + degradation * 190          
    record['jitter_ms'] = 1 + degradation * 29            
    record['packet_loss_pct'] = 0.1 + degradation * 60    
    record['crc_errors'] = int(degradation * 50)              
    record['temperature_c'] = 40 + degradation * 45          
    record['signal_attenuation_db'] = 5 + degradation * 25   

    X_single = np.array([[record[f] for f in feature_cols]])
    X_single_scaled = scaler.transform(X_single)
    pred = rf.predict(X_single_scaled)[0]
    proba = rf.predict_proba(X_single_scaled)[0]

    predictions.append(le.inverse_transform([pred])[0])
    probabilities['normal'].append(proba[0])
    probabilities['warning'].append(proba[1])
    probabilities['critical'].append(proba[2])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)


ax1.fill_between(snr_levels, probabilities['normal'], alpha=0.3, color='#2ecc71')
ax1.fill_between(snr_levels, probabilities['warning'], alpha=0.3, color='#f39c12')
ax1.fill_between(snr_levels, probabilities['critical'], alpha=0.3, color='#e74c3c')
ax1.plot(snr_levels, probabilities['normal'], label='Normal', color='#2ecc71', linewidth=2)
ax1.plot(snr_levels, probabilities['warning'], label='Warning', color='#f39c12', linewidth=2)
ax1.plot(snr_levels, probabilities['critical'], label='Critical', color='#e74c3c', linewidth=2)
ax1.set_ylabel('Вероятность класса', fontsize=13)
ax1.set_title('Реакция модели на деградацию SNR (Server1 — медицинская система)',
              fontsize=14, fontweight='bold')
ax1.legend(fontsize=12)
ax1.set_ylim(-0.05, 1.05)
ax1.invert_xaxis()


ax1.axvspan(40, 28, alpha=0.1, color='green', label='_nolegend_')
ax1.axvspan(28, 15, alpha=0.1, color='yellow', label='_nolegend_')
ax1.axvspan(15, 0, alpha=0.1, color='red', label='_nolegend_')

color_map = {'normal': '#2ecc71', 'warning': '#f39c12', 'critical': '#e74c3c'}
pred_colors = [color_map[p] for p in predictions]
ax2.scatter(snr_levels, predictions, c=pred_colors, s=50, edgecolors='black', linewidth=0.5)
ax2.set_xlabel('SNR (дБ) — направление деградации →', fontsize=13)
ax2.set_ylabel('Предсказанный класс', fontsize=13)
ax2.set_title('Классификация состояния при деградации сигнала', fontsize=14, fontweight='bold')
ax2.invert_xaxis()

plt.tight_layout()
plt.savefig('figures/13_degradation_simulation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  [✓] figures/13_degradation_simulation.png")


print("\n  Симуляция 24-часового мониторинга...")

np.random.seed(42)
hours = np.arange(0, 24, 0.25)  
timeline_predictions = []
timeline_snr = []
timeline_temp = []

for h in hours:
    record = base_record.copy()

    
    if h < 8:
       
        record['snr_db'] = 35 + np.random.normal(0, 2)
        record['temperature_c'] = 40 + np.random.normal(0, 3)
        record['latency_ms'] = 10 + np.random.normal(0, 2)
        record['packet_loss_pct'] = np.random.exponential(0.1)
    elif h < 16:
        
        progress = (h - 8) / 8
        record['snr_db'] = 35 - progress * 20 + np.random.normal(0, 2)
        record['temperature_c'] = 40 + progress * 35 + np.random.normal(0, 3)
        record['latency_ms'] = 10 + progress * 100 + np.random.normal(0, 5)
        record['packet_loss_pct'] = 0.1 + progress * 30 + np.random.normal(0, 2)
        record['ber'] = 1e-9 * (10 ** (progress * 5))
        record['crc_errors'] = int(progress * 30)
        record['signal_attenuation_db'] = 5 + progress * 20
    elif h < 20:
        
        record['snr_db'] = 8 + np.random.normal(0, 3)
        record['temperature_c'] = 85 + np.random.normal(0, 5)
        record['latency_ms'] = 200 + np.random.normal(0, 30)
        record['packet_loss_pct'] = 70 + np.random.normal(0, 15)
        record['ber'] = 1e-3
        record['crc_errors'] = 50
        record['signal_attenuation_db'] = 30
    else:
        
        progress = (h - 20) / 4
        record['snr_db'] = 8 + progress * 27 + np.random.normal(0, 2)
        record['temperature_c'] = 85 - progress * 45 + np.random.normal(0, 3)
        record['latency_ms'] = 200 - progress * 190 + np.random.normal(0, 5)
        record['packet_loss_pct'] = max(0, 70 - progress * 70) + np.random.normal(0, 2)


    for key in record:
        if isinstance(record[key], float):
            record[key] = max(0, record[key])

    X_single = np.array([[record[f] for f in feature_cols]])
    X_single_scaled = scaler.transform(X_single)
    pred = rf.predict(X_single_scaled)[0]
    timeline_predictions.append(le.inverse_transform([pred])[0])
    timeline_snr.append(record['snr_db'])
    timeline_temp.append(record['temperature_c'])


fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12), sharex=True)


ax1.plot(hours, timeline_snr, color='#3498db', linewidth=1.5)
ax1.axhline(y=25, color='orange', linestyle='--', alpha=0.5, label='Порог предупреждения')
ax1.axhline(y=15, color='red', linestyle='--', alpha=0.5, label='Критический порог')
ax1.set_ylabel('SNR (дБ)', fontsize=12)
ax1.set_title('24-часовой мониторинг Server1 (медицинская система)', fontsize=14, fontweight='bold')
ax1.legend()
ax1.fill_between(hours, 0, timeline_snr, alpha=0.1, color='#3498db')

ax2.plot(hours, timeline_temp, color='#e74c3c', linewidth=1.5)
ax2.axhline(y=60, color='orange', linestyle='--', alpha=0.5)
ax2.axhline(y=80, color='red', linestyle='--', alpha=0.5)
ax2.set_ylabel('Температура (°C)', fontsize=12)
ax2.fill_between(hours, 0, timeline_temp, alpha=0.1, color='#e74c3c')


color_map = {'normal': '#2ecc71', 'warning': '#f39c12', 'critical': '#e74c3c'}
pred_colors = [color_map[p] for p in timeline_predictions]
ax3.scatter(hours, timeline_predictions, c=pred_colors, s=30, edgecolors='black', linewidth=0.3)
ax3.set_ylabel('Статус', fontsize=12)
ax3.set_xlabel('Время (часы)', fontsize=12)


for ax in [ax1, ax2, ax3]:
    ax.axvspan(0, 8, alpha=0.05, color='green')
    ax.axvspan(8, 16, alpha=0.05, color='yellow')
    ax.axvspan(16, 20, alpha=0.05, color='red')
    ax.axvspan(20, 24, alpha=0.05, color='green')

plt.tight_layout()
plt.savefig('figures/14_24h_monitoring.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [✓] figures/14_24h_monitoring.png")

print("\n✅ Симуляция деградации завершена!")
print("   Эти графики — ключевые для раздела 'Результаты' в статье")
