# -*- coding: utf-8 -*-
# module_interface.py — Базовый интерфейс модулей Thalia v1.0
#
# Каждый модуль Thalia наследует ModuleInterface, который гарантирует:
#   1. NaN-безопасную передачу данных между модулями
#   2. Стандартизированный API для чтения состояния
#   3. Gradient scaling на стыках (предотвращает взрыв)
#   4. Чёткую инкапсуляцию — модули независимы, но сотрудничают
#
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)


# ===================================================================
# GRADIENT SCALER — безопасное масштабирование градиентов на стыках
# ===================================================================
class InterModuleGradientScaler(torch.autograd.Function):
    """
    Масштабирует градиенты при backward через стык модулей.

    Использование:
        safe_output = InterModuleGradientScaler.apply(tensor, scale=0.5)

    При forward: пропускает тензор как есть
    При backward: grad_output * scale — предотвращает взрыв градиентов
    """
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


# ===================================================================
# MODULE INTERFACE — базовый класс для всех модулей Thalia
# ===================================================================
class ModuleInterface(nn.Module):
    """
    🧩 Базовый интерфейс модуля Thalia

    Гарантии:
      1. Все выходные данные NaN-безопасны (safe_output)
      2. Входные данные проверяются перед обработкой (safe_input)
      3. Gradient scaling при передаче между модулями
      4. Стандартный API: get_state() / receive_signal()

    Принцип: каждый модуль самостоятелен, но может взаимодействовать
    с другими через публичные API без нарушения инкапсуляции.
    """

    # Имя модуля для логирования
    MODULE_NAME: str = "UnnamedModule"

    def __init__(self):
        super().__init__()
        self.register_buffer("_module_step", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_nan_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_inf_count", torch.tensor(0, dtype=torch.long))

    # ================================================================
    # NaN-БЕЗОПАСНЫЕ МЕТОДЫ КОММУНИКАЦИИ
    # ================================================================

    @staticmethod
    def safe_input(
        tensor: torch.Tensor,
        name: str = "input",
        nan_replace: float = 0.0,
        clamp_min: float = -10.0,
        clamp_max: float = 10.0,
    ) -> torch.Tensor:
        """
        Очищает входной тензор от NaN/Inf и ограничивает диапазон.

        Вызывается В НАЧАЛЕ каждого метода, принимающего данные
        от другого модуля.

        Args:
            tensor: входной тензор
            name: имя для логирования
            nan_replace: значение для замены NaN
            clamp_min/max: ограничения диапазона

        Returns:
            Очищенный тензор (in-place не меняет оригинал)
        """
        if not torch.is_tensor(tensor):
            return tensor

        had_nan = torch.isnan(tensor).any()
        had_inf = torch.isinf(tensor).any()

        if had_nan or had_inf:
            tensor = torch.nan_to_num(
                tensor, nan=nan_replace, posinf=clamp_max, neginf=clamp_min
            )
            if had_nan:
                logger.debug(f"⚠ [{name}] NaN очищен на входе модуля")
            if had_inf:
                logger.debug(f"⚠ [{name}] Inf очищен на входе модуля")

        return torch.clamp(tensor, min=clamp_min, max=clamp_max)

    @staticmethod
    def safe_output(
        tensor: torch.Tensor,
        name: str = "output",
        nan_replace: float = 0.0,
        clamp_min: float = -10.0,
        clamp_max: float = 10.0,
    ) -> torch.Tensor:
        """
        Гарантирует, что выходной тензор не содержит NaN/Inf.

        Вызывается В КОНЦЕ каждого метода, передающего данные
        другому модулю.

        Args:
            tensor: выходной тензор
            name: имя для логирования

        Returns:
            Очищенный тензор
        """
        if not torch.is_tensor(tensor):
            return tensor

        had_nan = torch.isnan(tensor).any()
        had_inf = torch.isinf(tensor).any()

        if had_nan or had_inf:
            tensor = torch.nan_to_num(
                tensor, nan=nan_replace, posinf=clamp_max, neginf=clamp_min
            )
            if had_nan:
                logger.debug(f"⚠ [{name}] NaN очищен на выходе модуля")
            if had_inf:
                logger.debug(f"⚠ [{name}] Inf очищен на выходе модуля")

        return torch.clamp(tensor, min=clamp_min, max=clamp_max)

    @staticmethod
    def scale_gradient(tensor: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
        """
        Масштабирует градиенты при передаче между модулями.

        Используется когда один модуль передаёт тензор другому
        и нужно предотвратить взрыв градиентов на стыке.

        Args:
            tensor: тензор для передачи
            scale: коэффициент масштабирования (0.1 — слабый, 1.0 — без изменения)

        Returns:
            Тот же тензор, но с масштабированными градиентами
        """
        if not torch.is_tensor(tensor) or not tensor.requires_grad:
            return tensor
        return InterModuleGradientScaler.apply(tensor, scale)

    @staticmethod
    def safe_float(value: Any, name: str = "value", default: float = 0.0) -> float:
        """
        Безопасное извлечение float из тензора или числа.

        NaN/Inf заменяются на default.
        """
        if isinstance(value, torch.Tensor):
            value = value.item()
        if not isinstance(value, (int, float)):
            return default
        if math.isnan(value) or math.isinf(value):
            logger.debug(f"⚠ [{name}] NaN/Inf заменён на {default}")
            return default
        return float(value)

    # ================================================================
    # СТАНДАРТНЫЙ API ВЗАИМОДЕЙСТВИЯ МОДУЛЕЙ
    # ================================================================

    def get_state(self) -> Dict[str, Any]:
        """
        Возвращает публичное состояние модуля.

        Другие модули читают это состояние через get_state(),
        не нарушая инкапсуляцию.
        """
        return {
            "module_name": self.MODULE_NAME,
            "step": self.safe_float(self._module_step, "step", 0),
        }

    def receive_signal(self, signal_type: str, data: Dict[str, Any]) -> None:
        """
        Принимает сигнал от другого модуля.

        Каждый модуль определяет свои типы сигналов.
        Если сигнал неизвестен — игнорируется (не крашится).

        Args:
            signal_type: тип сигнала (строка)
            data: данные сигнала
        """
        # Базовая реализация — просто логируем неизвестные сигналы
        pass  # Переопределяется в дочерних классах

    def _increment_step(self):
        """Увеличивает счётчик шагов модуля"""
        self._module_step.add_(1)


# ===================================================================
# INTER-MODULE BUS — шина обмена сигналами между модулями
# ===================================================================
class InterModuleBus:
    """
    🚌 Шина обмена сигналами между модулями Thalia

    Централизованная система доставки сигналов:
      - Модули не знают друг о друге напрямую
      - Сигналы доставляются через шину
      - NaN-безопасная передача
      - Логирование всех обменов

    Использование:
        bus = InterModuleBus()
        bus.register("mood", mood_system)
        bus.register("curiosity", curiosity_system)
        bus.emit("mood", "mood_update", {"mood_value": 0.5})
    """

    def __init__(self):
        self._modules: Dict[str, ModuleInterface] = {}
        self._signal_log: list = []
        self._max_log_size = 1000

    def register(self, name: str, module: ModuleInterface) -> None:
        """Регистрирует модуль в шине"""
        self._modules[name] = module
        logger.info(f"🚌 Модуль '{name}' зарегистрирован в шине")

    def emit(self, source: str, signal_type: str, data: Dict[str, Any]) -> None:
        """
        Отправляет сигнал от одного модуля всем остальным.

        Args:
            source: имя модуля-источника
            signal_type: тип сигнала
            data: данные (NaN-очищенные)
        """
        # Очищаем данные от NaN
        clean_data = self._sanitize_data(data)

        # Логируем
        self._signal_log.append({
            "source": source,
            "signal_type": signal_type,
            "data_keys": list(clean_data.keys()),
        })
        if len(self._signal_log) > self._max_log_size:
            self._signal_log = self._signal_log[-self._max_log_size:]

        # Доставляем всем, кроме источника
        for name, module in self._modules.items():
            if name != source:
                try:
                    module.receive_signal(signal_type, clean_data)
                except Exception as e:
                    logger.debug(f"🚌 Ошибка доставки сигнала '{signal_type}' "
                                 f"от '{source}' к '{name}': {e}")

    def _sanitize_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Очищает данные сигнала от NaN/Inf"""
        clean = {}
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                value = ModuleInterface.safe_output(value, name=key)
            elif isinstance(value, float):
                if math.isnan(value) or math.isinf(value):
                    value = 0.0
            clean[key] = value
        return clean

    def get_signal_stats(self) -> Dict:
        """Статистика обмена сигналами"""
        from collections import Counter
        type_counts = Counter(log["signal_type"] for log in self._signal_log)
        return {
            "total_signals": len(self._signal_log),
            "signal_types": dict(type_counts),
            "registered_modules": list(self._modules.keys()),
        }
