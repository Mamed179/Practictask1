"""
Модуль реализации муравьиного алгоритма (ACO) для задачи коммивояжёра (TSP).
Следует пошаговому плану из документации.
"""

import numpy as np
from config import ACO_CONFIG


# ==================== КЛАСС ACO ====================

class ACO:
    """
    Муравьиный алгоритм для решения задачи коммивояжёра.
    """

    def __init__(self, config=None):
        """
        Инициализация алгоритма ACO.
        Шаг 1: размещение городов, инициализация феромонов.
        """
        if config is None:
            config = ACO_CONFIG

        self.num_ants = config['num_ants']
        self.alpha = config['alpha']
        self.beta = config['beta']
        self.rho = config['rho']
        self.tau0 = config['tau0']
        self.Q = config['Q']
        self.max_iter = config['max_iterations']
        self.num_cities = config['num_cities']
        self.city_range = config['city_range']

        # Генерация случайных городов
        np.random.seed(42)  # для воспроизводимости
        self.cities = np.random.uniform(-self.city_range, self.city_range,
                                        (self.num_cities, 2))

        # Вычисление матрицы расстояний
        self.distances = self._compute_distance_matrix()

        # Инициализация феромонов (шаг 1)
        self.pheromone = np.ones((self.num_cities, self.num_cities)) * self.tau0
        # На диагонали 0 (нет петель)
        np.fill_diagonal(self.pheromone, 0)

        # Лучший маршрут
        self.best_route = None
        self.best_length = np.inf

        # История для визуализации
        self.history = {
            'best_lengths': [],
            'best_routes': [],
            'pheromone_history': [],
        }

    def _compute_distance_matrix(self):
        """Вычисляет евклидовы расстояния между всеми парами городов."""
        n = self.num_cities
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist[i, j] = np.linalg.norm(self.cities[i] - self.cities[j])
        return dist

    def _heuristic(self, i, j):
        """
        Эвристическая информация (обратное расстояние).
        Используется для предотвращения деления на ноль.
        """
        d = self.distances[i, j]
        return 1.0 / (d + 1e-10)

    def _transition_probability(self, current, unvisited):
        """
        Вычисляет вероятности перехода из текущего города в непосещённые.
        P(i,j) = [tau(i,j)]^alpha * [eta(i,j)]^beta / sum(...)
        """
        if len(unvisited) == 0:
            return np.array([])

        tau = self.pheromone[current, unvisited]
        eta = np.array([self._heuristic(current, j) for j in unvisited])

        # Числитель
        numerator = (tau ** self.alpha) * (eta ** self.beta)
        denominator = np.sum(numerator)

        if denominator == 0:
            return np.ones(len(unvisited)) / len(unvisited)

        return numerator / denominator

    def _construct_solution(self, start_city):
        """
        Шаг 2: конструирование решения одним муравьём.
        Последовательно выбирает следующий город по вероятностному правилу.
        Возвращает маршрут и его длину.
        """
        n = self.num_cities
        route = [start_city]
        unvisited = set(range(n))
        unvisited.remove(start_city)

        current = start_city

        while unvisited:
            # Вычисляем вероятности
            unvisited_list = list(unvisited)
            probs = self._transition_probability(current, unvisited_list)

            # Выбираем следующий город (рулетка)
            if len(probs) > 0:
                next_city = np.random.choice(unvisited_list, p=probs)
            else:
                next_city = unvisited_list[0]

            route.append(next_city)
            unvisited.remove(next_city)
            current = next_city

        # Возврат в начальный город
        route.append(start_city)

        # Вычисление длины маршрута
        length = sum(self.distances[route[i], route[i+1]]
                     for i in range(len(route) - 1))

        return route, length

    def _local_update(self, route, length):
        """
        Шаг 3: локальное обновление феромона (опционально).
        Уменьшаем феромон на пройденных рёбрах для разнообразия.
        """
        # В классическом ACO локальное обновление часто опускается
        # или делается для каждой итерации. Здесь реализуем упрощённый вариант.
        pass  # оставляем опционально

    def _global_update(self, route, length):
        """
        Шаг 5: глобальное обновление феромона.
        Увеличиваем феромон на рёбрах лучшего маршрута.
        """
        delta = self.Q / (length + 1e-10)
        for i in range(len(route) - 1):
            a, b = route[i], route[i+1]
            self.pheromone[a, b] += delta
            self.pheromone[b, a] += delta  # симметрично

    def _evaporate(self):
        """
        Шаг 6: испарение феромона.
        tau(i,j) = (1 - rho) * tau(i,j)
        """
        self.pheromone *= (1 - self.rho)

    def step(self):
        """
        Один шаг алгоритма (итерация).
        Шаги 2-6 объединены.
        """
        # Шаг 2: каждый муравей строит маршрут
        routes = []
        lengths = []

        for ant in range(self.num_ants):
            start = np.random.randint(self.num_cities)
            route, length = self._construct_solution(start)
            routes.append(route)
            lengths.append(length)

            # Шаг 3: локальное обновление (опционально)
            self._local_update(route, length)

        # Шаг 4: оценка - находим лучший маршрут в этой итерации
        best_idx = np.argmin(lengths)
        best_route_iter = routes[best_idx]
        best_length_iter = lengths[best_idx]

        # Шаг 6: испарение
        self._evaporate()

        # Шаг 5: глобальное обновление на лучшем маршруте
        self._global_update(best_route_iter, best_length_iter)

        # Обновляем глобальный лучший маршрут
        if best_length_iter < self.best_length:
            self.best_length = best_length_iter
            self.best_route = best_route_iter.copy()

        # Сохраняем историю
        self.history['best_lengths'].append(self.best_length)
        self.history['best_routes'].append(self.best_route.copy() if self.best_route else None)
        self.history['pheromone_history'].append(self.pheromone.copy())

    def run(self):
        """
        Шаг 7: повтор шагов 2-6 заданное число итераций.
        """
        for _ in range(self.max_iter):
            self.step()
        return self.best_route, self.best_length