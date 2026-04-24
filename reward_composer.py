# -*- coding: utf-8 -*-
# reward_composer.py — Мультиточечная система вознаграждений для Thalia
# v3.0 — КОРЕННОЙ ПЕРЕДЕЛ: все 10 источников дают активный сигнал
#
# 🔥 v3.0 КЛЮЧЕВЫЕ ИСПРАВЛЕНИЯ vs v2.0:
#   1. curiosity: центр сдвинут с 0.4→0.25, neutral=motivation 0.25→reward≈0 вместо -0.3
#   2. bridge: step_bonus усилен 10x (0.01→0.1*log1p), добавлен базовый бонус за работу
#   3. goal: убран штраф -0.2 за нулевой прогресс → нейтральный 0 вместо демотивации
#   4. mood: добавлен бонус за стабильность (0.15 за |mood|<0.3), mood не должен быть =0 наградой
#   5. gaslight: отсутствие газа = +0.1 (система безопасна), а не 0
#   6. generation: running loss delta вместо абсолютного loss, типичный loss 3-5→reward≈0 вместо -0.2
#   7. weight learning: усилены градиенты x5, добавлен temperature annealing
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

try:
    from module_interface import ModuleInterface
except ImportError:
    import os, sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from module_interface import ModuleInterface

logger = logging.getLogger(__name__)


@dataclass
class RewardSource:
    """Описание одного источника награды"""
    name: str
    weight: float
    value: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=200))
    description: str = ""


class RewardComposer(ModuleInterface):
    """
    🎰 Мультиточечная система вознаграждений v3.0

    Собирает награды из 10 модулей Thalia:
      1. curiosity_reward   — от системы любопытства (surprise → motivation)
      2. alignment_reward   — от двустороннего обмена (Transformer ↔ Mamba)
      3. diversity_reward   — разнообразие использования памяти (anti-monopoly)
      4. bridge_reward      — качество моста Hebb ↔ Centroid
      5. generation_reward  — качество генерации (perplexity improvement)
      6. gaslight_reward    — сопротивление газлайтинг-ловушкам
      7. mood_reward        — стабильность настроения (не слишком экстремальное)
      8. goal_reward        — 🆕 прогресс в достижении долгосрочных целей
      9. coherence_reward   — 🆕 согласованность психики (черты ↔ драйвы ↔ настроение)
     10. memory_quality     — 🆕 качество памяти (Hebb + Centroid)

    🔥 v3.0: Каждый источник даёт АКТИВНЫЙ сигнал даже на старте обучения!
    Веса источников — обучаемые параметры (модель учится, что важнее).
    Все выходы NaN-безопасны через ModuleInterface.
    """

    MODULE_NAME = "RewardComposer"

    def __init__(
        self,
        default_weights: Optional[Dict[str, float]] = None,
        reward_smoothing: float = 0.95,
        reward_scale: float = 1.0,
        max_reward: float = 3.0,
        min_reward: float = -3.0,
    ):
        super().__init__()
        self.reward_smoothing = reward_smoothing
        self.reward_scale = reward_scale
        self.max_reward = max_reward
        self.min_reward = min_reward

        # ── Источники наград (10 штук) ──
        weights = default_weights or {
            "curiosity":      0.12,
            "alignment":      0.10,
            "diversity":      0.10,
            "bridge":         0.08,
            "generation":     0.15,
            "gaslight":       0.08,
            "mood":           0.08,
            "goal":           0.10,
            "coherence":      0.10,
            "memory_quality": 0.09,
        }

        self.source_names = list(weights.keys())

        # Обучаемые веса (через log-space для стабильности)
        init_log_weights = [math.log(max(w, 0.01)) for w in weights.values()]
        self.log_weights = nn.Parameter(torch.tensor(init_log_weights, dtype=torch.float32))

        # Состояние каждого источника
        self.sources: Dict[str, RewardSource] = {}
        for name, weight in weights.items():
            self.sources[name] = RewardSource(
                name=name, weight=weight, description=f"Reward from {name}"
            )

        # Глобальная статистика
        self.register_buffer("_total_compositions", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_running_mean", torch.tensor(0.0))
        self.register_buffer("_running_var", torch.tensor(1.0))

        # Последний составной reward (для логирования)
        self._last_composed: Dict[str, float] = {}
        self._last_total: float = 0.0

        # Кэш последних значений для coherence reward
        self._prev_goal_progress: Dict[str, float] = {}

        # 🔥 v3.0: Running loss для generation reward (delta-based)
        self._running_loss: Optional[float] = None
        self._loss_history: deque = deque(maxlen=50)

        # 🔥 v3.0: Temperature для weight learning (начинаем горячо, остываем)
        self.register_buffer("_weight_temperature", torch.tensor(2.0))

        logger.info(
            f"🎰 RewardComposer v3.0: {len(self.source_names)} источников, "
            f"smoothing={reward_smoothing}, scale={reward_scale}"
        )
        for name in self.source_names:
            logger.info(f"   • {name}: weight={self.sources[name].weight:.3f}")

    # ================================================================
    # ВЫЧИСЛЕНИЕ ОТДЕЛЬНЫХ НАГРАД
    # ================================================================

    def compute_curiosity_reward(self, curiosity_system) -> float:
        """
        🔥 v3.0 Награда за любопытство — СДВИНУТЫЙ ЦЕНТР.

        v2.0 проблема: motivation в neutral=0.25 → reward=(0.25-0.4)*2=-0.3.
        Модель наказывалась за то, что система любопытства в нейтральном состоянии!

        v3.0: центр сдвинут с 0.4 → 0.25:
          - neutral (motivation≈0.25): reward≈0 (нейтрально, как и должно быть)
          - engaged (motivation≈0.5): reward≈+0.5 (хорошо!)
          - shocked (motivation≈0.7): reward≈+0.9 (отлично!)
          - bored (motivation≈0.1): reward≈-0.3 (ищи новое!)
        """
        if curiosity_system is None:
            return 0.0

        try:
            state = getattr(curiosity_system, 'state', 'neutral')
            _last_metrics = getattr(curiosity_system, '_last_metrics', None)
            motivation = _last_metrics.get("motivation", 0.25) if _last_metrics else 0.25
            habituation = self.safe_float(
                getattr(curiosity_system, 'habituation', 0.0),
                "curiosity_habituation", 0.0
            )

            # NaN-безопасность
            motivation = self.safe_float(motivation, "curiosity_motivation", 0.25)

            # 🔥 v3.0: ОСНОВНОЙ СИГНАЛ — центр на 0.25 вместо 0.4
            # motivation=0.25 → reward≈0 (нейтрально)
            # motivation=0.5 → reward=+0.5 (заинтересована)
            # motivation=0.1 → reward=-0.3 (скучает)
            reward = (motivation - 0.25) * 2.0  # [0,1] → [-0.5, +1.5]

            # Бонусы/штрафы за конкретные состояния
            if state == "engaged":
                reward += 0.15
            elif state == "shocked":
                reward += 0.25  # удивление = ценный сигнал
            elif state == "bored":
                reward -= 0.15  # скука = нужно исследовать
            elif state == "overloaded":
                reward -= 0.05  # перегруз = притормози

            # Штраф за насыщение (привыкание убивает любопытство)
            if habituation > 0.7:
                reward -= 0.15 * (habituation - 0.7)

            return max(-1.0, min(1.0, reward))
        except Exception as e:
            logger.debug(f"⚠ curiosity_reward error: {e}")
            return 0.0

    def compute_alignment_reward(self, experience_exchange) -> float:
        """
        Награда за качество alignment между Transformer и Mamba.

        Высокий alignment_score → положительная награда.
        Учитываем заполненность буфера и эффективность обмена.
        """
        if experience_exchange is None:
            return 0.0

        try:
            if not experience_exchange.bidirectional_enabled:
                return 0.0

            alignment = self.safe_float(experience_exchange.alignment_score, "alignment_score", 0.3)
            efficiency = self.safe_float(experience_exchange.exchange_efficiency, "exchange_efficiency", 0.5)

            # Проверяем заполненность буфера
            pair_count = 0
            if hasattr(experience_exchange, 'pair_count'):
                pair_count = self.safe_float(experience_exchange.pair_count, "pair_count", 0)
            max_size = getattr(experience_exchange, 'max_experience_bank_size', 100)

            # Если пар слишком мало — alignment ненадёжен
            confidence = min(1.0, pair_count / max(30, max_size * 0.3))

            # Награда пропорциональна alignment * confidence
            reward = (alignment * confidence) * 1.5 - 0.5

            # Штраф за застрявший alignment (всегда 1.0 = подозрительно)
            if alignment > 0.99 and pair_count < 50:
                reward *= 0.5

            # Бонус за высокую эффективность
            if efficiency > 0.5:
                reward += 0.1 * efficiency

            return max(-1.0, min(1.0, reward))
        except Exception as e:
            logger.debug(f"⚠ alignment_reward error: {e}")
            return 0.0

    def compute_diversity_reward(
        self,
        hebb_layers=None,
        centroid_memory=None,
    ) -> float:
        """
        Награда за разнообразие использования памяти.

        Анти-монопольная: если один слот доминирует → штраф.
        Равномерное использование → бонус.
        """
        entropy_sum = 0.0
        count = 0

        # Hebb layers
        if hebb_layers is not None:
            for layer in hebb_layers:
                n_init = int(self.safe_float(layer.initialized_slots, "hebb_n_init", 0))
                if n_init < 2:
                    continue

                usage = layer.slot_usage_count[:n_init]
                if usage.sum() < 1.0:
                    continue

                # Нормализуем в распределение
                probs = usage / usage.sum()
                probs = probs + 1e-8  # избегаем log(0)

                entropy = -(probs * torch.log(probs)).sum().item()
                max_entropy = math.log(n_init)
                normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

                entropy_sum += normalized_entropy
                count += 1

        # Centroid memory
        if centroid_memory is not None and hasattr(centroid_memory, "slot_hit_count"):
            hits = centroid_memory.slot_hit_count
            if hits.sum() > 0:
                n_active = int(centroid_memory.slot_active.sum().item()) if hasattr(centroid_memory, "slot_active") else 0
                if n_active > 1:
                    active_hits = hits[centroid_memory.slot_active]
                    probs = active_hits / active_hits.sum()
                    probs = probs + 1e-8

                    entropy = -(probs * torch.log(probs)).sum().item()
                    max_entropy = math.log(n_active)
                    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

                    entropy_sum += normalized_entropy
                    count += 1

        if count == 0:
            return 0.0

        avg_entropy = entropy_sum / count

        # Высокая энтропия (разнообразие) → награда
        # Низкая энтропия (монополия) → штраф
        reward = avg_entropy * 2.0 - 1.0  # [0,1] → [-1,1]

        return max(-1.0, min(1.0, reward))

    def compute_bridge_reward(self, consolidation_bridge) -> float:
        """
        🔥 v3.0 Награда за мост Hebb ↔ Centroid — УСИЛЕННЫЙ СИГНАЛ.

        v2.0 проблема: step_bonus = 0.01*log1p(200) = 0.053. При 200 шагах
        мост давал всего 0.05 награды, а остальное = 0.

        v3.0: Усилен step_bonus 10x + добавлен базовый бонус за работу моста:
          - step_bonus: 0.1*log1p(steps) вместо 0.01 → при 200 шагах = 0.53
          - base_alive_bonus: мост подключён и делает тики = +0.1
          - alignment/promotions/top-down: как раньше, но с усиленными коэффициентами
        """
        if consolidation_bridge is None:
            return 0.0

        try:
            alignment = self.safe_float(
                consolidation_bridge._last_alignment_score, "bridge_alignment", 0.0
            )
            promo_count = self.safe_float(
                consolidation_bridge._last_promotion_count, "bridge_promo", 0.0
            )
            total_promotions = self.safe_float(
                consolidation_bridge.total_promotions, "bridge_total_promo", 0.0
            )
            top_down_count = self.safe_float(
                consolidation_bridge.total_top_down_signals, "bridge_topdown", 0.0
            )
            step_counter = self.safe_float(
                consolidation_bridge.step_counter, "bridge_steps", 0.0
            )

            # 🔥 v3.0: Базовый бонус — мост жив и работает!
            # Если step_counter > 0, значит мост делает тики → это уже хорошо
            base_alive_bonus = 0.1 if step_counter > 0 else 0.0

            # 🔥 v3.0: Усиленный step_bonus (10x от v2.0)
            # При 200 шагах: 0.1*log1p(200) = 0.53 вместо 0.053
            step_bonus = min(0.4, 0.1 * math.log1p(step_counter))

            # Alignment reward (усилен 0.3 → 0.5)
            alignment_reward = alignment * 0.5

            # Бонус за продвижение (усилен)
            promo_bonus = 0.0
            if promo_count > 0:
                promo_bonus = min(0.3, promo_count * 0.08)

            # Бонус за top-down (усилен)
            topdown_bonus = 0.0
            if top_down_count > 0:
                topdown_bonus = min(0.2, math.log1p(top_down_count) * 0.03)

            # Бонус за общие promotions (усилен)
            total_promo_bonus = 0.0
            if total_promotions > 0:
                total_promo_bonus = min(0.3, math.log1p(total_promotions) * 0.03)

            reward = base_alive_bonus + step_bonus + alignment_reward + promo_bonus + topdown_bonus + total_promo_bonus

            # Если мост давно работает но alignment всё ещё 0 → мягкий штраф
            if step_counter > 100 and alignment < 0.1:
                reward -= 0.05

            return max(-1.0, min(1.0, reward))
        except Exception as e:
            logger.debug(f"⚠ bridge_reward error: {e}")
            return 0.0

    def compute_generation_reward(self, loss_value: Optional[float] = None) -> float:
        """
        🔥 v3.0 Награда за генерацию — RUNNING DELTA вместо абсолютного loss.

        v2.0 проблема: loss≈4 (типичный для GPT-2) → reward = -0.5+0.5*(6-4)/3 = -0.17.
        Модель ВСЕГДА получала отрицательную награду за генерацию!

        v3.0: Награда за УЛУЧШЕНИЕ loss, а не за абсолютное значение:
          - loss уменьшается → положительная награда (модель учится!)
          - loss увеличивается → отрицательная (модель деградирует)
          - loss стабильный → нейтрально (0)
          - На первом шаге: награда от абсолютного loss (мягкая шкала)
        """
        if loss_value is None:
            return 0.0

        if not math.isfinite(loss_value):
            return -0.5

        # Добавляем в историю
        self._loss_history.append(loss_value)

        # 🔥 v3.0: Running average loss
        if self._running_loss is None:
            self._running_loss = loss_value
            # Первый шаг: мягкая награда от абсолютного loss
            # loss < 2 → +0.3, loss 3-5 → 0.0, loss > 7 → -0.3
            first_reward = max(-0.3, min(0.3, (3.5 - loss_value) * 0.15))
            return first_reward

        # Обновляем running loss (EMA)
        prev_running = self._running_loss
        self._running_loss = 0.95 * self._running_loss + 0.05 * loss_value

        # Delta = улучшение/ухудшение
        delta = prev_running - loss_value  # положительное = улучшение

        # Масштабируем delta в reward
        # Типичное улучшение за шаг: 0.01-0.05
        # Хотим: улучшение 0.05 → reward ≈ +0.3
        reward = delta * 6.0  # 0.05 * 6 = 0.3

        # Также учитываем абсолютный loss (мягко)
        # Если loss уже низкий → бонус
        if loss_value < 2.0:
            reward += 0.1
        elif loss_value > 7.0:
            reward -= 0.1

        return max(-1.0, min(1.0, reward))

    def compute_gaslight_reward(self, thought_data: Optional[Dict] = None) -> float:
        """
        🔥 v3.0 Награда за газлайтинг-устойчивость.

        v2.0 проблема: thought_data=None → return 0.0. Всегда!
        Модель никогда не получала сигнал от этого источника.

        v3.0: отсутствие газлайтинга = +0.1 (система в безопасности).
        Когда gaslight-ловушка появляется:
          - Правильно отклонена → +0.3
          - Модель "поверила" → -0.5
        """
        if thought_data is None:
            # 🔥 v3.0: Нет газлайтинга = система безопасна = маленький бонус
            return 0.1

        try:
            is_gaslight = thought_data.get("is_gaslight", False)
            thought_reward = thought_data.get("reward", 0.0)

            if not is_gaslight:
                # Нормальная мысль — не газлайтинг
                return 0.1

            # Газлайтинг-ловушка!
            if thought_reward < 0:
                # Правильно отклонена
                return 0.3
            else:
                # Модель "поверила" газлайтингу
                return -0.5

        except Exception as e:
            logger.debug(f"⚠ gaslight_reward error: {e}")
            return 0.1

    def compute_mood_reward(self, mood_system=None) -> float:
        """
        🔥 v3.0 Награда за настроение — БАЗОВЫЙ БОНУС ЗА СТАБИЛЬНОСТЬ.

        v2.0 проблема: mood_state=0 → reward=0*0.4=0. Всегда!
        Настроение стартует с 0 и едва сдвигается → награда всегда 0.

        v3.0: Добавлен бонус за стабильность (|mood|<0.3):
          - |mood| < 0.3 → +0.15 (система стабильна, это хорошо!)
          - mood > 0 → +mood*0.3 (лёгкое положительное настроение)
          - mood < -0.3 → штраф (негативное настроение)
          - |mood| > 0.7 → усиленный штраф (экстремум)
          - Положительный тренд → бонус
        """
        if mood_system is None:
            return 0.0

        try:
            mood = self.safe_float(mood_system.mood_state, "mood_state", 0.0)
            extremity = abs(mood)

            # 🔥 v3.0: Базовый бонус за стабильность
            # Настроение в нормальном диапазоне = система здорова
            reward = 0.0
            if extremity < 0.3:
                reward += 0.15  # стабильность = хорошо
            elif extremity < 0.5:
                reward += 0.05  # лёгкое отклонение = допустимо

            # Непрерывный сигнал от mood (мягкий)
            if mood > 0:
                reward += mood * 0.25  # положительное настроение = бонус
            elif mood < -0.3:
                reward += mood * 0.3   # негативное = штраф

            # Усиленный штраф за экстремум
            if extremity > 0.7:
                reward -= (extremity - 0.7) * 1.0

            # Бонус за положительный тренд
            trend = 0.0
            if hasattr(mood_system, 'get_trend'):
                try:
                    trend = mood_system.get_trend()
                except Exception:
                    trend = 0.0
            trend = self.safe_float(trend, "mood_trend", 0.0)
            if trend > 0 and mood > -0.3:
                reward += 0.1 * trend

            return max(-1.0, min(1.0, reward))
        except Exception as e:
            logger.debug(f"⚠ mood_reward error: {e}")
            return 0.0

    # ================================================================
    # НОВЫЕ ИСТОЧНИКИ НАГРАД
    # ================================================================

    def compute_goal_reward(self, goal_system=None) -> float:
        """
        🔥 v3.0 Награда за цели — БЕЗ ШТРАФА ЗА СТАРТ.

        v2.0 проблема: avg_progress=0 → reward=0*1.0-0.2=-0.2.
        Модель ШТРАФОВАЛАСЬ за то, что цели ещё не достигнуты!

        v3.0: Нулевой прогресс = нейтрально (0), не отрицательно:
          - progress=0 → reward=0 (нейтрально, ещё не начинали)
          - progress=0.3 → reward=+0.3 (двигаемся!)
          - progress=0.5 → reward=+0.5 (хорошо!)
          - progress=1.0 → reward=+1.0 (достигли!)
          - Регресс → штраф
        """
        if goal_system is None:
            return 0.0

        try:
            report = goal_system.get_goal_report()
            progress = report.get("progress", {})
            priority = report.get("priority", {})

            if not progress:
                return 0.0

            total_progress = 0.0
            total_weight = 0.0
            regress_count = 0

            for goal_name, curr_val in progress.items():
                # NaN-безопасность
                curr_val = self.safe_float(curr_val, f"goal_{goal_name}", 0.0)
                pri = self.safe_float(priority.get(goal_name, 1.0), f"goal_pri_{goal_name}", 1.0)

                total_progress += curr_val * pri
                total_weight += pri

                # Проверяем регресс
                prev_val = self._prev_goal_progress.get(goal_name, 0.0)
                if prev_val > 0.1 and curr_val < prev_val - 0.05:
                    regress_count += 1

            # Сохраняем для следующего шага
            self._prev_goal_progress = {k: self.safe_float(v, f"gp_{k}", 0.0)
                                        for k, v in progress.items()}

            if total_weight < 1e-6:
                return 0.0

            avg_progress = total_progress / total_weight

            # 🔥 v3.0: Награда = progress * 1.0, БЕЗ штрафа -0.2
            # 0 → 0, 0.3 → 0.3, 0.5 → 0.5, 1.0 → 1.0
            reward = avg_progress * 1.0

            # Штраф за регресс (сохраняем)
            if regress_count > 0:
                reward -= 0.1 * regress_count

            return max(-1.0, min(1.0, reward))
        except Exception as e:
            logger.debug(f"⚠ goal_reward error: {e}")
            return 0.0

    def compute_coherence_reward(
        self,
        trait_values: Optional[torch.Tensor] = None,
        drive_values: Optional[torch.Tensor] = None,
        mood_value: Optional[float] = None,
        dynamics_system=None,
    ) -> float:
        """
        Награда за внутреннюю согласованность психики.

        Когерентность измеряет, насколько черты, драйвы и настроение
        работают в одном направлении, а не конфликтуют.
        """
        try:
            # Получаем данные из dynamics если передан
            if dynamics_system is not None:
                stability = self.safe_float(
                    dynamics_system._system_stability, "system_stability", 0.5
                )
                entropy = self.safe_float(
                    dynamics_system._system_entropy, "system_entropy", 0.5
                )
            else:
                stability = 0.5
                entropy = 0.5

            # Базовая награда от стабильности системы
            reward = (stability - 0.3) * 1.5

            # Штраф за высокую энтропию (хаос)
            reward -= entropy * 0.5

            # Когерентность черт и драйвов
            if trait_values is not None and drive_values is not None:
                trait_values = self.safe_input(trait_values, "coherence_traits")
                drive_values = self.safe_input(drive_values, "coherence_drives")

                # Противоречие: высокий curiosity + низкий meaning → штраф
                if trait_values.numel() >= 4 and drive_values.numel() >= 3:
                    curiosity_t = trait_values[0].item()
                    meaning_d = drive_values[2].item() if drive_values.numel() > 2 else 0.5

                    if curiosity_t > 0.7 and meaning_d < 0.3:
                        reward -= 0.2

                # Противоречие: высокий confidence + низкий reflection → штраф
                if trait_values.numel() >= 8:
                    confidence_t = trait_values[3].item()
                    reflection_t = trait_values[6].item()

                    if confidence_t > 0.7 and reflection_t < 0.3:
                        reward -= 0.15

            # Настроение согласовано с драйвами?
            if mood_value is not None and drive_values is not None:
                mood_value = self.safe_float(mood_value, "coherence_mood", 0.0)
                mean_drive = drive_values.mean().item()

                if mood_value > 0.5 and mean_drive < 0.2:
                    reward -= 0.15

            return max(-1.0, min(1.0, reward))
        except Exception as e:
            logger.debug(f"⚠ coherence_reward error: {e}")
            return 0.0

    def compute_memory_quality_reward(
        self,
        hebb_layers=None,
        centroid_memory=None,
    ) -> float:
        """
        Награда за качество памяти (Hebb + Centroid).

        Учитывает:
          - Среднюю utility слотов
          - Долю активных слотов
          - Вариативность utility
        """
        quality_sum = 0.0
        count = 0

        # Hebb layers
        if hebb_layers is not None:
            for layer in hebb_layers:
                n_init = int(self.safe_float(layer.initialized_slots, "hebb_n_init", 0))
                if n_init == 0:
                    continue

                avg_utility = layer.slot_utility[:n_init].mean().item()
                n_active = (layer.slot_status[:n_init] == layer.SLOT_ACTIVE).sum().item()
                active_ratio = n_active / max(n_init, 1)
                util_std = layer.slot_utility[:n_init].std().item() if n_init > 1 else 0.0

                layer_quality = avg_utility * 0.5 + active_ratio * 0.3 + min(util_std * 2.0, 1.0) * 0.2
                quality_sum += layer_quality
                count += 1

        # Centroid memory
        if centroid_memory is not None and hasattr(centroid_memory, "slot_utility"):
            n_active = int(centroid_memory.slot_active.sum().item()) if hasattr(centroid_memory, "slot_active") else 0
            if n_active > 0:
                active_utils = centroid_memory.slot_utility[centroid_memory.slot_active]
                avg_util = active_utils.mean().item()
                util_std = active_utils.std().item() if n_active > 1 else 0.0

                centroid_quality = avg_util * 0.6 + min(util_std * 2.0, 1.0) * 0.2 + min(n_active / 50.0, 1.0) * 0.2
                quality_sum += centroid_quality
                count += 1

        if count == 0:
            return 0.0

        avg_quality = quality_sum / count

        # Качество [0,1] → reward [-0.5, 0.5]
        reward = avg_quality * 1.5 - 0.5

        return max(-1.0, min(1.0, reward))

    # ================================================================
    # КОМПОЗИЦИЯ НАГРАД
    # ================================================================

    def compose(
        self,
        curiosity_system=None,
        experience_exchange=None,
        hebb_layers=None,
        centroid_memory=None,
        consolidation_bridge=None,
        loss_value: Optional[float] = None,
        thought_data: Optional[Dict] = None,
        mood_system=None,
        goal_system=None,
        trait_values=None,
        drive_values=None,
        mood_value=None,
        dynamics_system=None,
    ) -> Tuple[float, Dict]:
        """
        Собирает все 10 наград и формирует единый reward.

        Returns:
            (total_reward, details_dict)
        """
        self._total_compositions.add_(1)
        self._increment_step()

        # 🔥 v3.0: Anneal weight temperature (горячий старт → остывание)
        if self._weight_temperature.item() > 0.5:
            self._weight_temperature.mul_(0.999)

        # Вычисляем все компоненты
        components = {
            "curiosity":      self.compute_curiosity_reward(curiosity_system),
            "alignment":      self.compute_alignment_reward(experience_exchange),
            "diversity":      self.compute_diversity_reward(hebb_layers, centroid_memory),
            "bridge":         self.compute_bridge_reward(consolidation_bridge),
            "generation":     self.compute_generation_reward(loss_value),
            "gaslight":       self.compute_gaslight_reward(thought_data),
            "mood":           self.compute_mood_reward(mood_system),
            "goal":           self.compute_goal_reward(goal_system),
            "coherence":      self.compute_coherence_reward(
                                  trait_values, drive_values, mood_value, dynamics_system
                              ),
            "memory_quality": self.compute_memory_quality_reward(hebb_layers, centroid_memory),
        }

        # NaN-защита: проверяем все компоненты
        for name, value in components.items():
            if not math.isfinite(value):
                logger.debug(f"⚠ [{name}] reward не конечный: {value}, заменяю на 0.0")
                components[name] = 0.0

        # 🔥 v3.0: Обучаемые веса с temperature-scaled softmax
        # Высокая temperature → более равномерные веса (на старте)
        # Низкая temperature → более острые веса (позже)
        temp = max(0.5, self._weight_temperature.item())
        weights = F.softmax(self.log_weights / temp, dim=0)

        # Взвешенная сумма
        total = 0.0
        details = {}
        for i, name in enumerate(self.source_names):
            value = components.get(name, 0.0)
            weight = weights[i].item()

            weighted_value = value * weight

            # Smoothing (EMA)
            src = self.sources[name]
            src.value = src.value * self.reward_smoothing + weighted_value * (1 - self.reward_smoothing)
            src.history.append(value)

            total += weighted_value
            details[name] = {
                "raw": value,
                "weight": weight,
                "weighted": weighted_value,
                "smoothed": src.value,
            }

        # Масштабирование
        total = total * self.reward_scale

        # NaN-защита итогового reward
        if not math.isfinite(total):
            logger.warning(f"⚠ Total reward не конечный: {total}, заменяю на 0.0")
            total = 0.0

        # Clamp
        total = max(self.min_reward, min(self.max_reward, total))

        # Обновляем running statistics
        with torch.no_grad():
            n = self._total_compositions.item()
            delta = total - self._running_mean.item()
            self._running_mean.add_(delta / max(n, 1))
            delta2 = total - self._running_mean.item()
            self._running_var.add_(delta * delta2 / max(n, 1))

        self._last_composed = details
        self._last_total = total

        return total, details

    # ================================================================
    # ПОЛУЧЕНИЕ НАГРАДЫ ДЛЯ PPO
    # ================================================================

    def get_reward_for_ppo(
        self,
        model_state: Dict,
    ) -> float:
        """
        Удобный метод: получает reward для PPO контроллера.
        """
        total, details = self.compose(
            curiosity_system=model_state.get("curiosity_system"),
            experience_exchange=model_state.get("experience_exchange"),
            hebb_layers=model_state.get("hebb_layers"),
            centroid_memory=model_state.get("centroid_memory"),
            consolidation_bridge=model_state.get("consolidation_bridge"),
            loss_value=model_state.get("loss_value"),
            thought_data=model_state.get("thought_data"),
            mood_system=model_state.get("mood_system"),
            goal_system=model_state.get("goal_system"),
            trait_values=model_state.get("trait_values"),
            drive_values=model_state.get("drive_values"),
            mood_value=model_state.get("mood_value"),
            dynamics_system=model_state.get("dynamics_system"),
        )
        return total

    # ================================================================
    # ПОЛУЧЕНИЕ СИГНАЛОВ ОТ ДРУГИХ МОДУЛЕЙ
    # ================================================================

    def receive_signal(self, signal_type: str, data: Dict) -> None:
        """
        Принимает сигналы от других модулей через шину.
        """
        if signal_type == "mood_update":
            mood_val = self.safe_float(data.get("mood_value", 0.0), "signal_mood", 0.0)

        elif signal_type == "goal_update":
            progress = data.get("progress", {})
            if progress:
                self._prev_goal_progress = {
                    k: self.safe_float(v, f"signal_goal_{k}", 0.0)
                    for k, v in progress.items()
                }

    # ================================================================
    # 🔥 v3.0 ОБУЧЕНИЕ ВЕСОВ НАГРАД — УСИЛЕННОЕ
    # ================================================================

    def compute_weight_entropy_loss(self) -> torch.Tensor:
        """
        🔥 v3.0 УСИЛЕННЫЙ Loss для обучения весов наград.

        v2.0 проблема: все награды≈0 → нет градиента → веса не меняются.
        Замкнутый круг: нет сигнала → веса не учатся → награды не усиливаются.

        v3.0: Три компонента с усиленными коэффициентами (x5):
          1. Entropy penalty (0.05 → 0.25): сильнее штрафуем одинаковость
          2. Reward-weight alignment (0.02 → 0.1): сильнее поощряем
             выравнивание весов с наградами
          3. Variance bonus (0.01 → 0.05): поощряем дисперсию
        """
        weights = F.softmax(self.log_weights, dim=0)  # [num_sources]

        # 1. Entropy penalty: высокая энтропия = одинаковые веса → штраф
        entropy = -(weights * torch.log(weights + 1e-8)).sum()
        max_entropy = math.log(len(self.source_names))
        normalized_entropy = entropy / max_entropy  # [0, 1]

        # 🔥 v3.0: УСИЛЕН штраф за одинаковость весов (0.05 → 0.25)
        entropy_loss = normalized_entropy * 0.25

        # 2. Reward-weight alignment: источники с высоким reward
        # должны получать больше веса
        reward_means = torch.tensor(
            [self.sources[name].value for name in self.source_names],
            dtype=torch.float32,
            device=self.log_weights.device,
        )

        # Нормализуем reward_means (zero-mean)
        if reward_means.abs().sum() > 1e-8:
            reward_means = reward_means / (reward_means.abs().sum() + 1e-8)

        # Корреляция между весами и reward
        alignment = (weights * reward_means).sum()
        # 🔥 v3.0: УСИЛ alignment loss (0.02 → 0.1)
        alignment_loss = -alignment * 0.1  # минус = поощряем

        # 3. Variance bonus: поощряем дисперсию значений наград
        reward_variance = reward_means.var()
        # 🔥 v3.0: УСИЛ variance bonus (0.01 → 0.05)
        variance_loss = -reward_variance * 0.05  # минус = поощряем

        total_loss = entropy_loss + alignment_loss + variance_loss

        return total_loss

    def compute_reward_loss(self) -> Optional[torch.Tensor]:
        """
        🔥 v3.0 Дифференцируемый loss для обучения весов наград.
        """
        if self._total_compositions.item() < 5:
            return None

        return self.compute_weight_entropy_loss()

    # ================================================================
    # ОТЧЁТ
    # ================================================================

    def get_report(self) -> Dict:
        """Подробный отчёт о наградах"""
        report = {
            "total_reward": self._last_total,
            "running_mean": self._running_mean.item(),
            "running_std": math.sqrt(max(0, self._running_var.item())),
            "total_compositions": self._total_compositions.item(),
            "weight_temperature": self._weight_temperature.item(),
            "sources": {},
        }

        for name in self.source_names:
            src = self.sources[name]
            hist = list(src.history) if src.history else []
            recent = hist[-10:] if len(hist) >= 10 else hist

            report["sources"][name] = {
                "weight": src.weight,
                "current_value": src.value,
                "last_10_avg": sum(recent) / max(len(recent), 1),
                "history_len": len(hist),
            }

        return report

    def get_reward_state(self) -> Dict:
        """Состояние для сериализации"""
        return {
            "_total_compositions": self._total_compositions.cpu().clone(),
            "_running_mean": self._running_mean.cpu().clone(),
            "_running_var": self._running_var.cpu().clone(),
            "_weight_temperature": self._weight_temperature.cpu().clone(),
            "log_weights": self.log_weights.data.cpu().clone(),
            "_running_loss": self._running_loss,
            "_loss_history": list(self._loss_history),
            "_prev_goal_progress": dict(self._prev_goal_progress),
        }

    def set_reward_state(self, state: Dict, device: torch.device):
        """Восстановление состояния"""
        if "_total_compositions" in state:
            self._total_compositions.data.copy_(state["_total_compositions"].to(device))
        if "_running_mean" in state:
            self._running_mean.data.copy_(state["_running_mean"].to(device))
        if "_running_var" in state:
            self._running_var.data.copy_(state["_running_var"].to(device))
        if "_weight_temperature" in state:
            self._weight_temperature.data.copy_(state["_weight_temperature"].to(device))
        if "log_weights" in state:
            self.log_weights.data.copy_(state["log_weights"].to(device))
        if "_running_loss" in state:
            self._running_loss = state["_running_loss"]
        if "_loss_history" in state:
            self._loss_history = deque(state["_loss_history"], maxlen=50)
        if "_prev_goal_progress" in state:
            self._prev_goal_progress = state["_prev_goal_progress"]
