import numpy as np
import time
import random
import math

PUNTOS = np.array([
    (0, 0), (1, 5), (4, 2), (6, 6), (8, 3), (3, 7), (7, 1)
])
N = len(PUNTOS)
INDICES_A_VISITAR = list(range(1, N))

def distancia_euclidiana(p1_idx, p2_idx):
    p1 = PUNTOS[p1_idx]
    p2 = PUNTOS[p2_idx]
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def coste_ruta(ruta):
    ruta_completa = [0] + ruta + [0]
    distancia = 0
    for i in range(len(ruta_completa) - 1):
        distancia += distancia_euclidiana(ruta_completa[i], ruta_completa[i+1])
    return distancia

DISTANCIA_MATRIZ = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        DISTANCIA_MATRIZ[i, j] = distancia_euclidiana(i, j)

def recocido_simulado(puntos_a_visitar, temp_inicial=1000, factor_enfriamiento=0.999, iteraciones_max=50000):
    N_visitar = len(puntos_a_visitar)
    ruta_actual = puntos_a_visitar[:]
    random.shuffle(ruta_actual)
    coste_actual = coste_ruta(ruta_actual)
    mejor_ruta = ruta_actual[:]
    mejor_coste = coste_actual
    temperatura = temp_inicial

    for i in range(iteraciones_max):
        idx1, idx2 = random.sample(range(N_visitar), 2)
        ruta_vecino = ruta_actual[:]
        ruta_vecino[idx1], ruta_vecino[idx2] = ruta_vecino[idx2], ruta_vecino[idx1]
        coste_vecino = coste_ruta(ruta_vecino)

        delta_coste = coste_vecino - coste_actual

        if delta_coste < 0:
            ruta_actual = ruta_vecino
            coste_actual = coste_vecino
            if coste_actual < mejor_coste:
                mejor_coste = coste_actual
                mejor_ruta = ruta_actual
        elif temperatura > 0:
            probabilidad = math.exp(-delta_coste / temperatura)
            if random.random() < probabilidad:
                ruta_actual = ruta_vecino
                coste_actual = coste_vecino

        temperatura *= factor_enfriamiento

    return mejor_ruta, mejor_coste

def busqueda_tabu(puntos_a_visitar, tamano_lista_tabu=7, iteraciones_max=5000):
    N_visitar = len(puntos_a_visitar)
    ruta_actual = puntos_a_visitar[:]
    random.shuffle(ruta_actual)
    coste_actual = coste_ruta(ruta_actual)
    mejor_ruta = ruta_actual[:]
    mejor_coste = coste_actual
    
    lista_tabu = [] 

    for i in range(iteraciones_max):
        mejor_movimiento_local = None
        mejor_coste_vecino = float('inf')

        for idx1 in range(N_visitar):
            for idx2 in range(idx1 + 1, N_visitar):
                movimiento = tuple(sorted((ruta_actual[idx1], ruta_actual[idx2])))

                ruta_vecino = ruta_actual[:]
                ruta_vecino[idx1], ruta_vecino[idx2] = ruta_vecino[idx2], ruta_vecino[idx1]
                coste_vecino = coste_ruta(ruta_vecino)

                es_aspiracion = (coste_vecino < mejor_coste)
                es_tabu = (movimiento in lista_tabu)

                if (not es_tabu) or es_aspiracion:
                    if coste_vecino < mejor_coste_vecino:
                        mejor_coste_vecino = coste_vecino
                        mejor_movimiento_local = (idx1, idx2, movimiento)

        if mejor_movimiento_local:
            idx1, idx2, movimiento = mejor_movimiento_local
            ruta_actual[idx1], ruta_actual[idx2] = ruta_actual[idx2], ruta_actual[idx1]
            coste_actual = mejor_coste_vecino
            
            lista_tabu.append(movimiento)
            if len(lista_tabu) > tamano_lista_tabu:
                lista_tabu.pop(0)

            if coste_actual < mejor_coste:
                mejor_coste = coste_actual
                mejor_ruta = ruta_actual[:]

    return mejor_ruta, mejor_coste

def colonia_hormigas(n_hormigas=10, n_iteraciones=500, alpha=1, beta=5, tasa_evaporacion=0.5, Q=100):
    feromonas = np.ones((N, N)) * 0.1
    visibilidad = 1 / (DISTANCIA_MATRIZ + 1e-10) 
    np.fill_diagonal(visibilidad, 0) 

    mejor_ruta_global = None
    mejor_coste_global = float('inf')

    for iteracion in range(n_iteraciones):
        todas_las_rutas = []
        costes_rutas = []
        
        for h in range(n_hormigas):
            ruta = [0]
            puntos_visitados = {0}
            
            for _ in range(N - 1):
                nodo_actual = ruta[-1]
                posibles_nodos = [i for i in range(N) if i not in puntos_visitados]
                
                if not posibles_nodos: break
                
                numeradores = []
                for nodo_siguiente in posibles_nodos:
                    num = (feromonas[nodo_actual, nodo_siguiente]**alpha) * (visibilidad[nodo_actual, nodo_siguiente]**beta)
                    numeradores.append(num)
                
                denominador = sum(numeradores)
                
                if denominador == 0:
                    probabilidades = [1.0 / len(posibles_nodos)] * len(posibles_nodos)
                else:
                    probabilidades = [num / denominador for num in numeradores]

                siguiente_nodo = random.choices(posibles_nodos, weights=probabilidades, k=1)[0]
                ruta.append(siguiente_nodo)
                puntos_visitados.add(siguiente_nodo)

            ruta.append(0)
            
            ruta_intermedia = ruta[1:-1]
            coste = coste_ruta(ruta_intermedia)
            
            todas_las_rutas.append(ruta)
            costes_rutas.append(coste)

            if coste < mejor_coste_global:
                mejor_coste_global = coste
                mejor_ruta_global = ruta_intermedia[:] 

        feromonas *= (1 - tasa_evaporacion)

        for ruta_completa, coste in zip(todas_las_rutas, costes_rutas):
            if coste > 0:
                delta_feromona = Q / coste 
                for i in range(len(ruta_completa) - 1):
                    feromonas[ruta_completa[i], ruta_completa[i+1]] += delta_feromona
                    feromonas[ruta_completa[i+1], ruta_completa[i]] += delta_feromona 

    return mejor_ruta_global, mejor_coste_global

def ejecutar_y_comparar():
    resultados = {}
    puntos_visitar_indices = INDICES_A_VISITAR
    
    start_time = time.time()
    ruta_sa, coste_sa = recocido_simulado(puntos_visitar_indices)
    tiempo_sa = time.time() - start_time
    resultados['SA'] = {'ruta': [0] + ruta_sa + [0], 'distancia': coste_sa, 'tiempo': tiempo_sa}

    start_time = time.time()
    ruta_ts, coste_ts = busqueda_tabu(puntos_visitar_indices)
    tiempo_ts = time.time() - start_time
    resultados['TS'] = {'ruta': [0] + ruta_ts + [0], 'distancia': coste_ts, 'tiempo': tiempo_ts}

    start_time = time.time()
    ruta_aco, coste_aco = colonia_hormigas()
    tiempo_aco = time.time() - start_time
    resultados['ACO'] = {'ruta': [0] + ruta_aco + [0], 'distancia': coste_aco, 'tiempo': tiempo_aco}

    mejor_coste_encontrado = min(r['distancia'] for r in resultados.values())

    print("\n RESULTADOS DE LA COMPARACIÓN DE METAHEURÍSTICAS ")
    print(f"Puntos a visitar (P1 a P6): {PUNTOS[INDICES_A_VISITAR].tolist()}")
    print(f"Mejor Coste Encontrado: {mejor_coste_encontrado:.4f}\n")

    print("| Algoritmo | Distancia Total | Ruta (Índices) | Tiempo (s) | Calidad (vs Mejor) | Ventaja/Desventaja |")
    print("| :--- | :---: | :--- | :---: | :---: | :--- |")

    for nombre, res in resultados.items():
        distancia = res['distancia']
        tiempo = res['tiempo']
        calidad = (distancia / mejor_coste_encontrado - 1) * 100 
        
        if nombre == 'SA':
            comentario = "Ventaja: Buen escape de óptimos locales. Desventaja: Sensible a parámetros de enfriamiento."
        elif nombre == 'TS':
            comentario = "Ventaja: Búsqueda local intensiva, evita ciclos. Desventaja: Lento si el vecindario es muy grande."
        else:
            comentario = "Ventaja: Búsqueda distribuida y robusta. Desventaja: Lento por la simulación de agentes."
            
        print(f"| {nombre} | {distancia:.4f} | {res['ruta']} | {tiempo:.4f} | +{calidad:.2f}% | {comentario} |")
        
    print("\n Reflexión Final")
    print("Las tres metaheurísticas obtuvieron soluciones competitivas. TS y SA suelen ser más rápidos en problemas pequeños. ACO ofrece gran robustez. La variabilidad se debe al componente estocástico de cada técnica.")

if __name__ == "__main__":
    ejecutar_y_comparar()