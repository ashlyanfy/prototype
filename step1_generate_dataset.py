import numpy as np
import pandas as pd
import os

np.random.seed(42)

devices = [
    {'name': 'Router1',  'type': 'router', 'subnet': '10', 'ip': '192.168.10.1'},
    {'name': 'Router2',  'type': 'router', 'subnet': '20', 'ip': '192.168.20.1'},
    {'name': 'Switch0',  'type': 'switch', 'subnet': '10', 'ip': '192.168.10.2'},
    {'name': 'Switch1',  'type': 'switch', 'subnet': '20', 'ip': '192.168.20.2'},
    {'name': 'Server0',  'type': 'server', 'subnet': '10', 'ip': '192.168.10.10'},
    {'name': 'Server1',  'type': 'server', 'subnet': '20', 'ip': '192.168.20.10'},
    {'name': 'Server2',  'type': 'server', 'subnet': '20', 'ip': '192.168.20.11'},
    {'name': 'PC0',      'type': 'pc',     'subnet': '10', 'ip': '192.168.10.100'},
    {'name': 'PC1',      'type': 'pc',     'subnet': '10', 'ip': '192.168.10.101'},
    {'name': 'PC2',      'type': 'pc',     'subnet': '10', 'ip': '192.168.10.102'},
    {'name': 'PC3',      'type': 'pc',     'subnet': '10', 'ip': '192.168.10.103'},
    {'name': 'PC4',      'type': 'pc',     'subnet': '20', 'ip': '192.168.20.100'},
    {'name': 'PC5',      'type': 'pc',     'subnet': '20', 'ip': '192.168.20.101'},
    {'name': 'PC7',      'type': 'pc',     'subnet': '20', 'ip': '192.168.20.103'},
]


scenarios = ['healthcare', 'transport', 'energy']

N_NORMAL = 8000      
N_WARNING = 1500     
N_CRITICAL = 500     
N_TOTAL = N_NORMAL + N_WARNING + N_CRITICAL

print(f"Генерация {N_TOTAL} записей...")
print(f"  Normal:   {N_NORMAL}")
print(f"  Warning:  {N_WARNING}")
print(f"  Critical: {N_CRITICAL}")

def generate_records(n, label):
    records = []
    for _ in range(n):
        dev = np.random.choice(devices)
        scenario = np.random.choice(scenarios)

        if label == 'normal':
            snr = np.random.normal(35, 3)         
            ber = np.random.exponential(1e-9)     
            latency = np.random.normal(10, 3) 
            jitter = np.random.normal(1, 0.5)     
            packet_loss = np.random.exponential(0.1) 
            crc_errors = np.random.poisson(0)        
            temperature = np.random.normal(40, 5)  
            cpu_load = np.random.normal(30, 10)    
            bandwidth_usage = np.random.normal(40, 15)
            signal_attenuation = np.random.normal(5, 2)

        elif label == 'warning':
            snr = np.random.normal(22, 4)
            ber = np.random.exponential(1e-6)
            latency = np.random.normal(45, 15)      
            jitter = np.random.normal(8, 3)
            packet_loss = np.random.normal(5, 3)
            crc_errors = np.random.poisson(5)
            temperature = np.random.normal(60, 8)
            cpu_load = np.random.normal(70, 12)
            bandwidth_usage = np.random.normal(75, 10)
            signal_attenuation = np.random.normal(15, 4)

        else:  
            snr = np.random.normal(10, 5)
            ber = np.random.exponential(1e-3)
            latency = np.random.normal(200, 80)
            jitter = np.random.normal(30, 10)
            packet_loss = np.random.normal(60, 25)   
            crc_errors = np.random.poisson(50)
            temperature = np.random.normal(85, 10)
            cpu_load = np.random.normal(95, 5)
            bandwidth_usage = np.random.normal(95, 5)
            signal_attenuation = np.random.normal(30, 8)

        records.append({
            'timestamp': pd.Timestamp('2026-03-01') + pd.Timedelta(seconds=np.random.randint(0, 86400)),
            'device_name': dev['name'],
            'device_type': dev['type'],
            'subnet': dev['subnet'],
            'ip_address': dev['ip'],
            'scenario': scenario,
            'snr_db': max(0, snr),
            'ber': max(0, ber),
            'latency_ms': max(0, latency),
            'jitter_ms': max(0, jitter),
            'packet_loss_pct': np.clip(packet_loss, 0, 100),
            'crc_errors': max(0, int(crc_errors)),
            'temperature_c': max(15, temperature),
            'cpu_load_pct': np.clip(cpu_load, 0, 100),
            'bandwidth_usage_pct': np.clip(bandwidth_usage, 0, 100),
            'signal_attenuation_db': max(0, signal_attenuation),
            'label': label
        })
    return records

all_records = []
all_records.extend(generate_records(N_NORMAL, 'normal'))
all_records.extend(generate_records(N_WARNING, 'warning'))
all_records.extend(generate_records(N_CRITICAL, 'critical'))

df = pd.DataFrame(all_records)
df = df.sample(frac=1, random_state=42).reset_index(drop=True) 

os.makedirs('data', exist_ok=True)
df.to_csv('data/network_physical_dataset.csv', index=False)

print(f"\nДатасет сохранён: data/network_physical_dataset.csv")
print(f"Размер: {df.shape[0]} строк x {df.shape[1]} столбцов")
print(f"\nРаспределение классов:")
print(df['label'].value_counts())
print(f"\nПервые 5 строк:")
print(df.head())
print(f"\nСтатистика физических параметров:")
print(df[['snr_db', 'latency_ms', 'packet_loss_pct', 'temperature_c', 'cpu_load_pct']].describe().round(2))
