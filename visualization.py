"""
Модуль визуализации для PSO и ACO алгоритмов.
Использует matplotlib для анимации и интерактивности.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from pso import get_function
from config import PSO_CONFIG, ACO_CONFIG


# ==================== ВИЗУАЛИЗАЦИЯ PSO ====================

class PSOVisualization:
    """
    Визуализация работы алгоритма PSO.
    """

    def __init__(self, pso_instance):
        self.pso = pso_instance
        self.func = pso_instance.func
        self.bounds = pso_instance.bounds
        self.lb, self.ub = self.bounds

        # Создаём сетку для контурного графика
        self.resolution = 200
        x = np.linspace(self.lb, self.ub, self.resolution)
        y = np.linspace(self.lb, self.ub, self.resolution)
        X, Y = np.meshgrid(x, y)
        Z = np.array([[self.func(xi, yi) for xi, yi in zip(row_x, row_y)]
                      for row_x, row_y in zip(X, Y)])
        self.X, self.Y, self.Z = X, Y, Z

        # Настройка фигуры
        self.fig, (self.ax_main, self.ax_conv) = plt.subplots(
            1, 2, figsize=(14, 6)
        )
        self.fig.subplots_adjust(bottom=0.15)

        # Состояние анимации
        self.anim = None
        self.paused = False
        self.iteration = 0

        # Элементы на графике
        self.scatter = None
        self.pbest_scatter = None
        self.gbest_point = None
        self.conv_line = None
        self.text_info = None

        self._setup_plot()
        self._setup_controls()

    def _setup_plot(self):
        """Настройка основного графика и графика сходимости."""
        # Основной график: контур + частицы
        self.ax_main.set_title('PSO: Поиск глобального минимума')
        self.ax_main.set_xlabel('x')
        self.ax_main.set_ylabel('y')
        self.ax_main.set_xlim(self.lb, self.ub)
        self.ax_main.set_ylim(self.lb, self.ub)

        # Контурный график
        levels = np.linspace(np.min(self.Z), np.max(self.Z), 50)
        self.contour = self.ax_main.contourf(
            self.X, self.Y, self.Z, levels=levels, cmap='viridis', alpha=0.7
        )
        self.fig.colorbar(self.contour, ax=self.ax_main, label='f(x,y)')

        # Частицы
        self.scatter = self.ax_main.scatter(
            [], [], c='red', s=50, marker='o', label='Частицы'
        )
        self.pbest_scatter = self.ax_main.scatter(
            [], [], c='blue', s=80, marker='s', label='pbest', alpha=0.7
        )
        self.gbest_point = self.ax_main.scatter(
            [], [], c='yellow', s=200, marker='*', edgecolors='black',
            label='gbest', zorder=10
        )
        self.ax_main.legend(loc='upper right')

        # График сходимости
        self.ax_conv.set_title('Сходимость (лучшее значение)')
        self.ax_conv.set_xlabel('Итерация')
        self.ax_conv.set_ylabel('f(x,y)')
        self.ax_conv.grid(True, alpha=0.3)

        # Информация о текущем состоянии
        self.text_info = self.fig.text(
            0.5, 0.02, '', ha='center', fontsize=12
        )

    def _setup_controls(self):
        """Кнопки управления паузой."""
        ax_pause = plt.axes([0.45, 0.06, 0.1, 0.04])
        self.btn_pause = Button(ax_pause, 'Пауза')
        self.btn_pause.on_clicked(self.toggle_pause)

    def toggle_pause(self, event):
        """Переключение паузы."""
        self.paused = not self.paused
        self.btn_pause.label.set_text('Продолжить' if self.paused else 'Пауза')

    def update(self, frame):
        """Обновление кадра анимации."""
        if self.paused:
            return self.scatter, self.pbest_scatter, self.gbest_point, self.conv_line, self.text_info

        if frame >= len(self.pso.history['positions']):
            return self.scatter, self.pbest_scatter, self.gbest_point, self.conv_line, self.text_info

        positions = self.pso.history['positions'][frame]
        pbest_positions = self.pso.history['pbest_positions'][frame]
        gbest_position = self.pso.history['gbest_position'][frame]
        gbest_value = self.pso.history['gbest_value'][frame]

        # Обновление частиц
        self.scatter.set_offsets(positions)

        # Обновление pbest
        self.pbest_scatter.set_offsets(pbest_positions)

        # Обновление gbest
        self.gbest_point.set_offsets([gbest_position])

        # График сходимости
        conv_vals = self.pso.history['gbest_value'][:frame+1]
        if self.conv_line is None:
            self.conv_line, = self.ax_conv.plot(
                range(len(conv_vals)), conv_vals, 'b-', linewidth=2
            )
        else:
            self.conv_line.set_data(range(len(conv_vals)), conv_vals)
            self.ax_conv.relim()
            self.ax_conv.autoscale_view()

        # Информация
        self.text_info.set_text(
            f'Итерация: {frame}/{self.pso.max_iter} | '
            f'Лучшее значение: {gbest_value:.6f}'
        )

        return self.scatter, self.pbest_scatter, self.gbest_point, self.conv_line, self.text_info

    def animate(self):
        """Запуск анимации."""
        self.anim = FuncAnimation(
            self.fig, self.update,
            frames=len(self.pso.history['positions']),
            interval=100, blit=False, repeat=True
        )
        plt.show()


# ==================== ВИЗУАЛИЗАЦИЯ ACO ====================

class ACOVisualization:
    """
    Визуализация работы муравьиного алгоритма ACO.
    """

    def __init__(self, aco_instance):
        self.aco = aco_instance
        self.cities = aco_instance.cities
        self.num_cities = aco_instance.num_cities

        # Настройка фигуры
        self.fig, (self.ax_main, self.ax_conv) = plt.subplots(
            1, 2, figsize=(14, 6)
        )
        self.fig.subplots_adjust(bottom=0.15)

        self.anim = None
        self.paused = False
        self.iteration = 0

        # Элементы
        self.cities_scatter = None
        self.route_lines = None
        self.pheromone_lines = None
        self.conv_line = None
        self.text_info = None

        self._setup_plot()
        self._setup_controls()

    def _setup_plot(self):
        """Настройка основного графика и графика сходимости."""
        # Основной график: города и маршруты
        self.ax_main.set_title('ACO: Задача коммивояжёра')
        self.ax_main.set_xlabel('x')
        self.ax_main.set_ylabel('y')
        self.ax_main.grid(True, alpha=0.3)

        # Города
        self.cities_scatter = self.ax_main.scatter(
            self.cities[:, 0], self.cities[:, 1],
            c='red', s=100, marker='o', zorder=5
        )

        # Подписи городов
        for i, (x, y) in enumerate(self.cities):
            self.ax_main.annotate(str(i), (x, y), xytext=(5, 5),
                                  textcoords='offset points', fontsize=8)

        # Линии маршрута (будут обновляться)
        self.route_lines = self.ax_main.plot([], [], 'b-', linewidth=2,
                                             alpha=0.8, label='Лучший маршрут')[0]

        # Феромон (линии с толщиной)
        self.pheromone_lines = []
        for i in range(self.num_cities):
            for j in range(i+1, self.num_cities):
                line, = self.ax_main.plot([], [], 'gray', linewidth=0.5,
                                          alpha=0.3, zorder=1)
                self.pheromone_lines.append((i, j, line))

        self.ax_main.legend(loc='upper right')

        # График сходимости
        self.ax_conv.set_title('Улучшение длины маршрута')
        self.ax_conv.set_xlabel('Итерация')
        self.ax_conv.set_ylabel('Длина маршрута')
        self.ax_conv.grid(True, alpha=0.3)

        # Информация
        self.text_info = self.fig.text(
            0.5, 0.02, '', ha='center', fontsize=12
        )

    def _setup_controls(self):
        """Кнопки управления паузой."""
        ax_pause = plt.axes([0.45, 0.06, 0.1, 0.04])
        self.btn_pause = Button(ax_pause, 'Пауза')
        self.btn_pause.on_clicked(self.toggle_pause)

    def toggle_pause(self, event):
        """Переключение паузы."""
        self.paused = not self.paused
        self.btn_pause.label.set_text('Продолжить' if self.paused else 'Пауза')

    def update(self, frame):
        """Обновление кадра анимации."""
        if self.paused:
            return self.cities_scatter, self.route_lines, self.text_info

        if frame >= len(self.aco.history['best_routes']):
            return self.cities_scatter, self.route_lines, self.text_info

        # Обновление феромона
        pheromone = self.aco.history['pheromone_history'][frame]
        max_ph = np.max(pheromone) + 1e-10

        for i, j, line in self.pheromone_lines:
            ph = pheromone[i, j]
            width = 0.5 + 4 * (ph / max_ph)  # толщина от 0.5 до 4.5
            alpha = 0.1 + 0.7 * (ph / max_ph)
            line.set_data([self.cities[i, 0], self.cities[j, 0]],
                          [self.cities[i, 1], self.cities[j, 1]])
            line.set_linewidth(width)
            line.set_alpha(alpha)

        # Обновление лучшего маршрута
        best_route = self.aco.history['best_routes'][frame]
        if best_route is not None:
            # Маршрут замкнутый: добавляем первый город в конец
            route_coords = self.cities[best_route]
            self.route_lines.set_data(route_coords[:, 0], route_coords[:, 1])
            # Делаем маршрут видимым
            self.route_lines.set_visible(True)
        else:
            self.route_lines.set_visible(False)

        # График сходимости
        lengths = self.aco.history['best_lengths'][:frame+1]
        if self.conv_line is None:
            self.conv_line, = self.ax_conv.plot(
                range(len(lengths)), lengths, 'r-', linewidth=2
            )
        else:
            self.conv_line.set_data(range(len(lengths)), lengths)
            self.ax_conv.relim()
            self.ax_conv.autoscale_view()

        # Информация
        best_len = lengths[-1] if lengths else 0
        self.text_info.set_text(
            f'Итерация: {frame}/{self.aco.max_iter} | '
            f'Лучшая длина: {best_len:.2f}'
        )

        return self.cities_scatter, self.route_lines, self.text_info

    def animate(self):
        """Запуск анимации."""
        self.anim = FuncAnimation(
            self.fig, self.update,
            frames=len(self.aco.history['best_routes']),
            interval=150, blit=False, repeat=True
        )
        plt.show()