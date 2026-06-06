import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
estaciones = ['Centro', 'Terminal', 'Universidad', 'Hospital', 'Estación Tren', 'Parque', 'La Paz', 'Mercado']

# GENERACIÓN DE DATOS
n_muestras = 200
data_estaciones = np.random.choice(estaciones, n_muestras)
afluencia = np.random.randint(20, 500, n_muestras)
tiempo_espera = np.random.randint(2, 25, n_muestras)
congestion = np.random.randint(10, 95, n_muestras)

# K-MEANS 
for i in range(n_muestras):
    if data_estaciones[i] in ['Centro', 'Terminal', 'Mercado']:
        afluencia[i] += 200
        congestion[i] += 20
        tiempo_espera[i] += 5
    elif data_estaciones[i] in ['La Paz', 'Parque']:
        afluencia[i] -= 100
        congestion[i] -= 20
        tiempo_espera[i] -= 3

congestion = np.clip(congestion, 10, 100)
tiempo_espera = np.clip(tiempo_espera, 2, 30)
afluencia = np.clip(afluencia, 10, 700)

# Crear el DataFrame
df = pd.DataFrame({
    'Estacion': data_estaciones,
    'Afluencia_Pasajeros': afluencia,
    'Tiempo_Espera_Min': tiempo_espera,
    'Indice_Congestion': congestion
})

X = df[['Afluencia_Pasajeros', 'Tiempo_Espera_Min', 'Indice_Congestion']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# MODELO K-MEANS
num_clusters = 3
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_transform(X_scaled).argmin(axis=1) # Asignación de grupos

# 5. IMPRESIÓN TERMINAL 
print("="*60)
print("     RESULTADOS DEL AGRUPAMIENTO (K-MEANS) - ZIPAQUIRÁ")
print("="*60)
print(f"Total registros analizados: {len(df)}")
print("\nCentroides de los clusters (Valores promedio por grupo):")
print(df.groupby('Cluster')[['Afluencia_Pasajeros', 'Tiempo_Espera_Min', 'Indice_Congestion']].mean())

print("\nCantidad de registros por Cluster:")
print(df['Cluster'].value_counts())

# GRAFICO
plt.figure(figsize=(10, 6))
colores = ['#FF5733', '#33FF57', '#3357FF']
for i in range(num_clusters):
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(cluster_data['Afluencia_Pasajeros'], cluster_data['Indice_Congestion'], 
                c=colores[i], label=f'Cluster {i}', s=60, alpha=0.7, edgecolors='black')

plt.title('Actividad 3: Agrupamiento No Supervisado - Zipaquirá', fontsize=12, fontweight='bold')
plt.xlabel('Afluencia de Pasajeros (Por Hora)', fontsize=10)
plt.ylabel('Índice de Congestión Vial (0 - 100)', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title="Grupos Identificados")

# GUARDAR
df.to_csv('dataset_zipaquira_clustering.csv', index=False)
print("\nGUARDADO")

# GRAFICO
plt.savefig('agrupamiento_clusters_kmeans.png', dpi=300)
print("GUARDADO")
plt.show()