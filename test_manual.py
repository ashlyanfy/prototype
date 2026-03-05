#ручное тестирования для понятия как работает модель и какие параметры влияют на результат.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier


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

print("  ТЕСТИРОВАНИЕ ПРОТОТИПА")
print("  Модель обучена и готова к предсказаниям")

test_normal = {
    'snr_db': 35, 'ber': 1e-9, 'latency_ms': 10,
    'jitter_ms': 1, 'packet_loss_pct': 0,
    'crc_errors': 0, 'temperature_c': 40,
    'cpu_load_pct': 30, 'bandwidth_usage_pct': 40,
    'signal_attenuation_db': 5
}

test_warning = {
    'snr_db': 22, 'ber': 1e-6, 'latency_ms': 44,
    'jitter_ms': 8, 'packet_loss_pct': 5,
    'crc_errors': 5, 'temperature_c': 60,
    'cpu_load_pct': 70, 'bandwidth_usage_pct': 75,
    'signal_attenuation_db': 15
}


test_critical = {
    'snr_db': 8, 'ber': 1e-3, 'latency_ms': 500,
    'jitter_ms': 30, 'packet_loss_pct': 100,
    'crc_errors': 50, 'temperature_c': 90,
    'cpu_load_pct': 98, 'bandwidth_usage_pct': 99,
    'signal_attenuation_db': 35
}


test_overheat = {
    'snr_db': 30, 'ber': 1e-8, 'latency_ms': 15,
    'jitter_ms': 2, 'packet_loss_pct': 1,
    'crc_errors': 2, 'temperature_c': 85,
    'cpu_load_pct': 90, 'bandwidth_usage_pct': 50,
    'signal_attenuation_db': 8
}


test_cable = {
    'snr_db': 15, 'ber': 1e-5, 'latency_ms': 30,
    'jitter_ms': 10, 'packet_loss_pct': 8,
    'crc_errors': 15, 'temperature_c': 45,
    'cpu_load_pct': 35, 'bandwidth_usage_pct': 45,
    'signal_attenuation_db': 25
}


def predict(test_data, test_name):
    X_input = np.array([[test_data[f] for f in feature_cols]])
    X_input_scaled = scaler.transform(X_input)
    pred = le.inverse_transform(rf.predict(X_input_scaled))[0]
    proba = rf.predict_proba(X_input_scaled)[0]

    # Цвет статуса
    status_icon = {'normal': '🟢', 'warning': '🟡', 'critical': '🔴'}

    print(f"\n{'─' * 60}")
    print(f"  {test_name}")
    print(f"{'─' * 60}")
    print(f"  Параметры:")
    print(f"    SNR: {test_data['snr_db']} дБ | Латентность: {test_data['latency_ms']} мс")
    print(f"    Потеря пакетов: {test_data['packet_loss_pct']}% | CRC ошибки: {test_data['crc_errors']}")
    print(f"    Температура: {test_data['temperature_c']}°C | CPU: {test_data['cpu_load_pct']}%")
    print(f"    Затухание: {test_data['signal_attenuation_db']} дБ | BER: {test_data['ber']}")
    print(f"\n  {status_icon.get(pred, '⚪')} Результат: {pred.upper()}")
    print(f"    Normal:   {proba[0]*100:.1f}%")
    print(f"    Warning:  {proba[1]*100:.1f}%")
    print(f"    Critical: {proba[2]*100:.1f}%")

predict(test_normal,   "ТЕСТ 1: Нормальная работа (пинг 10ms, 0% loss)")
predict(test_warning,  "ТЕСТ 2: Деградация сети (пинг 44ms, 5% loss)")
predict(test_critical, "ТЕСТ 3: Полный отказ (100% packet loss)")
predict(test_overheat, "ТЕСТ 4: Перегрев оборудования (85°C)")
predict(test_cable,    "ТЕСТ 5: Деградация кабеля (SNR=15, затухание=25дБ)")

print("  ИНТЕРАКТИВНЫЙ РЕЖИМ")
print("  Введите свои параметры (или 'exit' для выхода)")

while True:
    print()
    user_input = input("Начать ввод параметров? (yes/exit): ").strip().lower()
    if user_input in ['exit', 'quit', 'q', 'нет', 'выход']:
        print("Выход из тестирования.")
        break

    try:
        snr = float(input("  SNR (дБ) [норма ~35]:        "))
        latency = float(input("  Латентность (мс) [норма ~10]: "))
        packet_loss = float(input("  Потеря пакетов (%) [норма ~0]: "))
        temperature = float(input("  Температура (°C) [норма ~40]:  "))
        cpu = float(input("  CPU загрузка (%) [норма ~30]:  "))

        custom = {
            'snr_db': snr, 'ber': 1e-9 if snr > 25 else (1e-6 if snr > 15 else 1e-3),
            'latency_ms': latency, 'jitter_ms': latency * 0.1,
            'packet_loss_pct': packet_loss, 'crc_errors': int(packet_loss * 0.5),
            'temperature_c': temperature, 'cpu_load_pct': cpu,
            'bandwidth_usage_pct': cpu * 0.9,
            'signal_attenuation_db': max(5, 40 - snr)
        }
        predict(custom, "ВАШ ТЕСТ")

    except ValueError:
        print("  Ошибка ввода. Используйте числа.")
    except KeyboardInterrupt:
        print("\nВыход.")
        break