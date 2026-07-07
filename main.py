"""
Главный модуль для запуска PSO и ACO алгоритмов с визуализацией.
"""

import numpy as np
from config import PSO_CONFIG, ACO_CONFIG, RANDOM_SEED
from pso import PSO
from aco import ACO
from visualization import PSOVisualization, ACOVisualization


def run_pso():
    """Запуск PSO с визуализацией."""
    print("Запуск PSO...")
    np.random.seed(RANDOM_SEED)

    pso = PSO(PSO_CONFIG)
    print(f"Целевая функция: {PSO_CONFIG['function']}")
    print(f"Размер роя: {pso.swarm_size}")
    print(f"Макс. итераций: {pso.max_iter}")

    # Запускаем алгоритм
    pso.run()

    print(f"Глобальный минимум найден в: ({pso.gbest_position[0]:.6f}, {pso.gbest_position[1]:.6f})")
    print(f"Значение функции: {pso.gbest_value:.6f}")

    # Визуализация
    viz = PSOVisualization(pso)
    viz.animate()


def run_aco():
    """Запуск ACO с визуализацией."""
    print("\nЗапуск ACO...")
    np.random.seed(RANDOM_SEED)

    aco = ACO(ACO_CONFIG)
    print(f"Число городов: {aco.num_cities}")
    print(f"Число муравьёв: {aco.num_ants}")
    print(f"Макс. итераций: {aco.max_iter}")

    # Запускаем алгоритм
    aco.run()

    print(f"Лучшая длина маршрута: {aco.best_length:.2f}")
    print(f"Лучший маршрут: {aco.best_route}")

    # Визуализация
    viz = ACOVisualization(aco)
    viz.animate()


if __name__ == "__main__":
    # Выбор режима
    print("Выберите алгоритм для запуска:")
    print("1 - PSO (оптимизация роя частиц)")
    print("2 - ACO (муравьиный алгоритм)")
    choice = input("Введите 1 или 2: ").strip()

    if choice == "1":
        run_pso()
    elif choice == "2":
        run_aco()
    else:
        print("Неверный выбор. Запускаем PSO по умолчанию.")
        run_pso()