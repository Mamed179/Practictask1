"""
Модуль реализации алгоритма PSO (Particle Swarm Optimization).
Следует пошаговому плану из документации.
"""

import numpy as np
from config import PSO_CONFIG


# ==================== ЦЕЛЕВЫЕ ФУНКЦИИ ====================

def rastrigin(x, y):
    """Функция Растригина: f(x,y) = 20 + x² + y² - 10(cos(2πx) + cos(2πy))"""
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))


def himmelblau(x, y):
    """Функция Химмельблау: f(x,y) = (x² + y - 11)² + (x + y² - 7)²"""
    return (x**2 + y - 11)**2 + (x + y**2 - 7)**2


def get_function(name):
    """Возвращает функцию по имени"""
    functions = {
        'rastrigin': rastrigin,
        'himmelblau': himmelblau
    }
    return functions.get(name, rastrigin)


# ==================== КЛАСС PSO ====================

class PSO:
    """
    Алгоритм оптимизации роя частиц.
    """

    def __init__(self, config=None):
        """
        Инициализация алгоритма PSO.
        Шаг 1: создание популяции частиц со случайными позициями и скоростями.
        """
        if config is None:
            config = PSO_CONFIG

        self.swarm_size = config['swarm_size']
        self.inertia = config['inertia']
        self.c1 = config['cognitive_coef']
        self.c2 = config['social_coef']
        self.max_iter = config['max_iterations']
        self.bounds = config['bounds']
        self.func_name = config['function']
        self.func = get_function(self.func_name)

        # Границы
        self.lb, self.ub = self.bounds
        self.dim = 2  # двумерное пространство

        # Инициализация частиц (шаг 1)
        # позиции: случайные в области поиска
        self.positions = np.random.uniform(self.lb, self.ub, (self.swarm_size, self.dim))
        # скорости: случайные в половине диапазона
        self.velocities = np.random.uniform(-(self.ub - self.lb) / 2,
                                            (self.ub - self.lb) / 2,
                                            (self.swarm_size, self.dim))

        # Лучшие позиции частиц (pbest) - изначально равны текущим
        self.pbest_positions = self.positions.copy()
        # Значения pbest
        self.pbest_values = np.array([self.func(x, y) for x, y in self.positions])

        # Глобальный лучший (gbest)
        best_idx = np.argmin(self.pbest_values)
        self.gbest_position = self.pbest_positions[best_idx].copy()
        self.gbest_value = self.pbest_values[best_idx]

        # История для визуализации
        self.history = {
            'positions': [self.positions.copy()],
            'pbest_positions': [self.pbest_positions.copy()],
            'gbest_position': [self.gbest_position.copy()],
            'gbest_value': [self.gbest_value],
            'all_values': [[self.func(x, y) for x, y in self.positions]],
        }

    def evaluate(self):
        """
        Шаг 2: оценка - вычисление значения целевой функции для каждой частицы.
        """
        values = np.array([self.func(x, y) for x, y in self.positions])
        return values

    def update_pbest(self, values):
        """
        Шаг 3: обновление pbest.
        Если текущая позиция лучше предыдущей лучшей, обновляем.
        """
        improved = values < self.pbest_values
        self.pbest_positions[improved] = self.positions[improved]
        self.pbest_values[improved] = values[improved]

    def update_gbest(self):
        """
        Шаг 4: обновление gbest.
        Если найдено лучшее решение, обновляем глобальный оптимум.
        """
        best_idx = np.argmin(self.pbest_values)
        if self.pbest_values[best_idx] < self.gbest_value:
            self.gbest_position = self.pbest_positions[best_idx].copy()
            self.gbest_value = self.pbest_values[best_idx]

    def update_velocity(self):
        """
        Шаг 5: обновление скорости.
        v(t+1) = w*v(t) + c1*r1*(pbest - x(t)) + c2*r2*(gbest - x(t))
        """
        r1 = np.random.random((self.swarm_size, self.dim))
        r2 = np.random.random((self.swarm_size, self.dim))

        cognitive = self.c1 * r1 * (self.pbest_positions - self.positions)
        social = self.c2 * r2 * (self.gbest_position - self.positions)

        self.velocities = (self.inertia * self.velocities +
                           cognitive + social)

    def update_position(self):
        """
        Шаг 6: обновление позиции.
        x(t+1) = x(t) + v(t+1)
        """
        self.positions = self.positions + self.velocities

    def clamp_positions(self):
        """
        Шаг 7: проверка ограничений.
        Убедиться, что частицы остаются в допустимой области.
        """
        self.positions = np.clip(self.positions, self.lb, self.ub)

    def step(self):
        """
        Один шаг алгоритма (итерация).
        Шаги 2-7 объединены.
        """
        # Шаг 2: оценка
        values = self.evaluate()

        # Шаг 3: обновление pbest
        self.update_pbest(values)

        # Шаг 4: обновление gbest
        self.update_gbest()

        # Шаг 5: обновление скорости
        self.update_velocity()

        # Шаг 6: обновление позиции
        self.update_position()

        # Шаг 7: проверка ограничений
        self.clamp_positions()

        # Сохраняем историю для визуализации
        self.history['positions'].append(self.positions.copy())
        self.history['pbest_positions'].append(self.pbest_positions.copy())
        self.history['gbest_position'].append(self.gbest_position.copy())
        self.history['gbest_value'].append(self.gbest_value)
        self.history['all_values'].append([self.func(x, y) for x, y in self.positions])

    def run(self):
        """
        Шаг 8: повтор шагов 2-7 до достижения максимального числа итераций.
        """
        for _ in range(self.max_iter):
            self.step()
        return self.gbest_position, self.gbest_value
