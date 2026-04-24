# -*- coding: utf-8 -*-
# modeling_thalia.py 
import torch
import os
import json
import sys
import threading
import contextlib
import torch.nn as nn
import torch.nn.functional as F
from temporal_hebb_layer import TemporalHebbLayer
from bidirectional_exchange import BidirectionalExperienceExchange
from consolidation_bridge import ConsolidationBridge
from reward_composer import RewardComposer
try:
    from thalia_heartbeat import ThaliaHeartbeat, SleepPhase, ThoughtType, TickEventType
    HEARTBEAT_AVAILABLE = True
except ImportError as e:
    HEARTBEAT_AVAILABLE = False
    logger.warning(f"⚠ ThaliaHeartbeat недоступен: {e}")
from transformers import GPT2LMHeadModel, GPT2Model, GPT2Config, GPT2Tokenizer, GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
import logging
import math
import time
import random
import numpy as np
from collections import deque
import warnings
warnings.filterwarnings(
    "ignore", 
    message="Full backward hook is firing when gradients"
)
warnings.filterwarnings("ignore", message="Some weights of Thalia were not initialized")
try:
    from config import ThaliaConfig
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.append(current_dir)
    from config import ThaliaConfig

logger = logging.getLogger(__name__)

# ===================================================================              
# НЕЙРОКОНТРОЛЛЕР v9.8
# ===================================================================
class ImprovedPsycheController(nn.Module):
    """🔥 Нейроконтроллер с правильным PPO"""
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        # Policy network (mean)
        self.policy_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        self.log_std = nn.Parameter(torch.zeros(output_dim) - 1.0)
        
        # Value network
        self.value_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Буферы данных - без register_buffer для индексов
        self.batch_buffer = deque(maxlen=1024)
        self.buffer_data = []  # будет сохраняться через state_dict
        
        # Параметры с register_buffer
        self.register_buffer('exploration_rate', torch.tensor(1.0))
        self.register_buffer('training_steps', torch.tensor(0))
        
        # 🔥 ИСПРАВЛЕНО v9.9: last_state/last_action/last_mean/last_action_raw/last_std
        # — 1D буферы. При batch forward .reshape(-1) flatten'ит весь батч,
        # что вызывает shape mismatch при .copy_(). 
        # Решение: берём только ПЕРВЫЙ элемент батча для сохранения в 1D буфер.
        self.register_buffer('last_state', torch.zeros(input_dim))
        self.register_buffer('last_action', torch.zeros(output_dim))
        self.register_buffer('last_log_prob', torch.tensor(0.0))
        self.register_buffer('last_action_raw', torch.zeros(output_dim))
        self.register_buffer('last_mean', torch.zeros(output_dim))
        self.register_buffer('last_std', torch.ones(output_dim))
        
        self.register_buffer('steps_since_update', torch.tensor(0))
        self.update_frequency = 128  # 🔥 ПАТЧ 10: 32→128 — минимум для стабильного PPO с 10 dims
        
        self.register_buffer('current_mood', torch.zeros(1))
        
        # 🔥 ИСПРАВЛЕНО: last_log_prob_batch объявлен в __init__, 
        # раньше создавался динамически в forward() и отсутствовал при deterministic=True
        self._last_log_prob_batch = None
        
        # Инициализация
        with torch.no_grad():
            self.policy_net[-1].weight.fill_(0.0)
            self.policy_net[-1].bias.fill_(0.0)
            self.value_net[-1].weight.fill_(0.0)
            self.value_net[-1].bias.fill_(0.0)
        
        logger.info(f"🧠 PPO контроллер v9.8: вход={input_dim}, выход={output_dim}, update_freq={self.update_frequency}")

    def forward(self, state, deterministic=False, mood=None):
        """
        Gaussian policy forward - возвращает действие и log_prob
        🔥 ИСПРАВЛЕННАЯ версия с правильным сохранением batch log_prob
        """
        device = state.device
        
        action_mean = self.policy_net(state)
        action_mean = torch.nan_to_num(action_mean, nan=0.0, posinf=5.0, neginf=-5.0)
        action_mean = torch.clamp(action_mean, -10.0, 10.0)
        
        if deterministic:
            return action_mean, None
        
        if mood is not None:
            mood_val = mood.mean().cpu().item()
            self.current_mood.fill_(mood_val)
        
        log_std = self.log_std.to(device)
        # 🔥 ИСПРАВЛЕНО: mood_influence = 0.3, единообразно с get_current_distribution/compute_log_prob_current
        # Но abs() от тензора создаёт новый тензор — .item() для консистентности
        mood_influence = abs(self.current_mood.item()) * 0.3
        current_log_std = log_std + mood_influence
        
        std = torch.exp(current_log_std)
        std = torch.nan_to_num(std, nan=0.1, posinf=5.0, neginf=0.1)
        std = torch.clamp(std, min=0.1, max=5.0)
        
        # 🔥 v9.9: безопасное сохранение в 1D буфер при batch forward
        # Берём первый элемент батча (буферы хранят одно состояние для PPO)
        self.last_mean.data.copy_(action_mean.detach().reshape(-1)[:self.output_dim])
        self.last_std.data.copy_(std.detach().reshape(-1)[:self.output_dim])
        
        try:
            action_dist = torch.distributions.Normal(action_mean, std)
            action_raw = action_dist.rsample()
        except Exception as e:
            logger.warning(f"⚠ Ошибка в rsample: {e}, возвращаю zero action")
            action_raw = torch.zeros_like(action_mean)
        
        action_raw = torch.nan_to_num(action_raw, nan=0.0, posinf=3.0, neginf=-3.0)
        action_raw = torch.clamp(action_raw, -10.0, 10.0)
        
        # 🔥 v9.9: безопасное copy в 1D буфер — берём первый элемент батча
        self.last_action_raw.data.copy_(action_raw.detach().reshape(-1)[:self.output_dim])
        
        # 🔥 v10.0 SAC-style: сначала tanh → потом коррекция → потом масштаб
        # Вычисляем tanh-действие БЕЗ масштаба
        action_unscaled = torch.tanh(action_raw)
        
        # 🔥 ИСПРАВЛЕНИЕ: Вычисляем log_prob с правильной размерностью
        try:
            # Получаем поэлементные log_prob: [batch_size, output_dim]
            log_prob_per_dim = action_dist.log_prob(action_raw)
        except Exception as e:
            logger.warning(f"⚠ Ошибка в log_prob: {e}, возвращаю -10.0")
            log_prob_per_dim = torch.full_like(action_raw, -10.0)
        
        log_prob_per_dim = torch.nan_to_num(log_prob_per_dim, nan=-10.0, posinf=10.0, neginf=-10.0)
        
        # 🔥 v10.0 SAC-style коррекция: используем уже вычисленный action_unscaled
        # Производная tanh(x) = 1 - tanh²(x). Фактор 2.0 (масштаб действия)
        # НЕ входит в Jacobian — он линейный и сокращается в PPO ratio
        # (exp(new_log - old_log): log(2.0) сокращается). Это устраняет
        # риск нулевых градиентов при экстремальных action_raw.
        safe_deriv = torch.clamp(1.0 - action_unscaled.pow(2), min=1e-6)
        
        # Поэлементная коррекция log_prob
        log_prob_corrected = log_prob_per_dim - torch.log(safe_deriv)
        
        # Масштабируем действие ПОСЛЕ коррекции: [-1,1] → [-2,2]
        action = action_unscaled * 2.0
        action = torch.nan_to_num(action, nan=0.0)
        
        # Суммируем по выходной размерности
        log_prob = log_prob_corrected.sum(dim=-1)
        
        log_prob = torch.nan_to_num(log_prob, nan=-10.0, posinf=10.0, neginf=-10.0)
        log_prob = torch.clamp(log_prob, min=-50.0, max=50.0)
        
        # 🔥 ИСПРАВЛЕНО: last_log_prob — скалярный буфер, .data.copy_() требует
        # точного совпадения shape. Всегда приводим к 0-мерному тензору.
        log_prob_scalar = log_prob.detach().clone()
        if log_prob_scalar.dim() > 0:
            log_prob_scalar = log_prob_scalar.mean()
        # .reshape(()) гарантирует 0-мерный тензор для copy_ в скалярный буфер
        self.last_log_prob.data.copy_(log_prob_scalar.reshape(()))
        self._last_log_prob_batch = log_prob.detach().clone() if log_prob.dim() > 0 else log_prob.detach().clone().unsqueeze(0)
        
        # 🔥 v9.9: безопасное copy в 1D буфер — берём первый элемент батча
        self.last_state.data.copy_(state.detach().reshape(-1)[:self.input_dim])
        self.last_action.data.copy_(action.detach().reshape(-1)[:self.output_dim])
        
        if self.training and self.training_steps.item() % 100 == 0:
            self.exploration_rate.mul_(0.998).clamp_(0.1, 1.0)
        
        self.training_steps.add_(1)
        self.steps_since_update.add_(1)
        
        return action, log_prob

    def get_current_distribution(self, state):
        """
        🔥 ПОЛУЧАЕТ ТЕКУЩЕЕ распределение (с текущими весами)
        """
        device = state.device
        
        action_mean = self.policy_net(state)
        
        log_std = self.log_std.to(device)
        mood_influence = abs(self.current_mood.item()) * 0.3
        current_log_std = log_std + mood_influence
        
        std = torch.exp(current_log_std)
        std = torch.clamp(std, min=0.1, max=5.0)
        
        return torch.distributions.Normal(action_mean, std)

    def compute_log_prob_current(self, state, action_raw):
        """
        🔥 ИСПРАВЛЕННОЕ вычисление log_prob для raw action используя ТЕКУЩИЕ веса
        С правильным согласованием размерностей и корректной коррекцией для tanh
        """
        device = state.device
        
        action_mean = self.policy_net(state)
        action_mean = torch.nan_to_num(action_mean, nan=0.0, posinf=5.0, neginf=-5.0)
        action_mean = torch.clamp(action_mean, -10.0, 10.0)
        
        log_std = self.log_std.to(device)
        mood_influence = abs(self.current_mood.item()) * 0.3
        current_log_std = log_std + mood_influence
        
        std = torch.exp(current_log_std)
        std = torch.nan_to_num(std, nan=0.1, posinf=5.0, neginf=0.1)
        std = torch.clamp(std, min=0.1, max=5.0)
        
        # ===========================================================
        # 🔥 Создаем распределение
        # ===========================================================
        try:
            action_dist = torch.distributions.Normal(action_mean, std)
            # action_raw: [batch_size, output_dim]
            # log_prob: [batch_size, output_dim] (не суммируем сразу!)
            log_prob = action_dist.log_prob(action_raw)
        except Exception as e:
            logger.warning(f"⚠ Ошибка в log_prob: {e}, возвращаю -10.0")
            return torch.full((state.shape[0],), -10.0, device=device)
        
        # ===========================================================
        # 🔥 v10.0 SAC-style коррекция (должно совпадать с forward()!)
        # ===========================================================
        # Вычисляем tanh(action_raw) для переиспользования
        action_unscaled = torch.tanh(action_raw)
        # Производная tanh = 1 - tanh². Фактор 2.0 НЕ нужен (сокращается в PPO ratio).
        safe_deriv = torch.clamp(1.0 - action_unscaled.pow(2), min=1e-6)
        
        # Поэлементная коррекция: [batch_size, output_dim]
        log_prob = log_prob - torch.log(safe_deriv)
        
        # 🔥 Суммируем по последнему измерению (output_dim) ТОЛЬКО после коррекции
        log_prob = log_prob.sum(dim=-1)
        
        # Защита от NaN/Inf
        log_prob = torch.nan_to_num(log_prob, nan=-10.0, posinf=10.0, neginf=-10.0)
        log_prob = torch.clamp(log_prob, min=-50.0, max=50.0)
        
        return log_prob
    
    def get_value(self, state):
        """Получение value estimation"""
        return self.value_net(state)
    
    def add_to_batch_buffer(self, state, action_raw, old_log_prob, reward, next_state, done, value):
        """
        С сохранением в буфер
        """
        idx = len(self.buffer_data)
        if idx >= 1024:
            self.buffer_data.pop(0)
            idx = 1023
        
        # Конвертируем всё в тензоры на CPU для сохранения
        item = {
            'state': state.detach().cpu() if torch.is_tensor(state) else torch.tensor(state),
            'action_raw': action_raw.detach().cpu() if torch.is_tensor(action_raw) else torch.tensor(action_raw),
            'old_log_prob': old_log_prob.detach().cpu() if torch.is_tensor(old_log_prob) else torch.tensor(old_log_prob),
            'reward': torch.tensor(reward) if not torch.is_tensor(reward) else reward.detach().cpu(),
            'next_state': next_state.detach().cpu() if torch.is_tensor(next_state) else torch.tensor(next_state),
            'done': torch.tensor(done) if not torch.is_tensor(done) else done.detach().cpu(),
            'value': value.detach().cpu() if value is not None else None
        }
        self.buffer_data.append(item)
    
    def should_update(self):
        """Проверяем, пора ли обновляться"""
        return len(self.buffer_data) >= self.update_frequency
    
    def clear_batch_buffer(self):
        """Очищаем буфер после обновления"""
        self.buffer_data.clear()
        # self.buffer_state_indices.zero_()    # ← ЗАКОММЕНТИРОВАТЬ
        # self.buffer_action_indices.zero_()   # ← ЗАКОММЕНТИРОВАТЬ
        self.steps_since_update.data.zero_()
    
    def get_minibatch(self):
        """
        🔥 ИСПРАВЛЕНО: Возвращает тензоры на CPU для последующего перемещения
        """
        batch = list(self.buffer_data)
        
        if not batch:
            return None
        
        # ✅ Возвращаем на CPU, основное устройство будет применено в _perform_ppo_update
        states = torch.stack([b['state'].cpu() for b in batch])
        action_raws = torch.stack([b['action_raw'].cpu() for b in batch])
        old_log_probs = torch.stack([b['old_log_prob'].cpu() for b in batch])
        rewards = torch.stack([b['reward'].cpu() for b in batch])
        next_states = torch.stack([b['next_state'].cpu() for b in batch])
        dones = torch.stack([b['done'].cpu() for b in batch])
        
        values = None
        if batch[0]['value'] is not None:
            values = torch.stack([b['value'].cpu() for b in batch])
        
        return states, action_raws, old_log_probs, rewards, next_states, dones, values

    def state_dict(self, *args, **kwargs):
        """Сохраняем состояние контроллера, буфер сохраняем отдельно"""
        state = super().state_dict(*args, **kwargs)
        
        # ВАЖНО: НЕ добавляем buffer_data в основной state_dict!
        # Он будет сохранён отдельно в thalia_enhanced_state.pt
        
        return state

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Загружаем состояние контроллера, буфер загружаем отдельно"""
        # Загружаем только основные параметры
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        
        # Буфер инициализируем пустым - он загрузится отдельно через set_psyche_state
        self.buffer_data = []
        
        return result

# ===================================================================
# ДИНАМИЧЕСКАЯ СИСТЕМА НАСТРОЕНИЯ (MOOD) v9.0
# ===================================================================
class MoodSystem(nn.Module):
    """
    🎭 Динамическая система настроения с адаптивным recovery
    """   
    def __init__(self, num_traits: int):
        super().__init__()
        
        # Обучаемые параметры
        self.mood_state = nn.Parameter(torch.tensor(0.0))
        self.mood_velocity = nn.Parameter(torch.tensor(0.0))
        
        # Динамические коэффициенты
        self.inertia = nn.Parameter(torch.tensor(0.85))
        self.recovery_rate = nn.Parameter(torch.tensor(0.08))
        
        # Чувствительность
        self.balance_sensitivity = nn.Parameter(torch.tensor(0.08))
        self.tension_sensitivity = nn.Parameter(torch.tensor(0.2))
        self.experience_sensitivity = nn.Parameter(torch.tensor(0.07))
        
        # Дополнительные параметры
        self.mood_mass = nn.Parameter(torch.tensor(0.8))
        self.mood_damping = nn.Parameter(torch.tensor(0.08))
        
        # История для анализа
        self.register_buffer("_mood_history", torch.zeros(100))
        self.register_buffer("_history_idx", torch.tensor(0))
        
        # Эмоциональное перенапряжение (ИСПРАВЛЕНО: register_buffer)
        self.register_buffer("_overload_factor", torch.tensor(1.0))
        self.register_buffer("_overload_recovery", torch.tensor(1.0))
        
        logger.info(f"🎭 Динамическая система настроения v9.0 инициализирована")
    
    def update(self, trait_values: torch.Tensor, 
               tension_level: float,
               experience_intensity: float = 0.5) -> None:
        device = trait_values.device
        
        with torch.no_grad():
            # 🔥 ОПТИМИЗИРОВАНО: векторизованные вычисления
            if trait_values.numel() > 1:
                std_val = torch.std(trait_values).item()
            else:
                std_val = 0.0  # один элемент → нет отклонения
            balance_score = max(-1.0, min(1.0, 1.0 - std_val * 3))
            
            tension_effect = -tension_level * self.tension_sensitivity.item() * self._overload_factor.item()
            experience_effect = ((experience_intensity - 0.5) ** 3) * self.experience_sensitivity.item() * 4
            
            current_mood = self.mood_state.item()
            recovery_strength = self.recovery_rate.item() + 2.0 * (current_mood ** 2)
            recovery_effect = -current_mood * recovery_strength * 2.0

            external_delta = (
                balance_score * self.balance_sensitivity.item() +
                tension_effect +
                experience_effect
            )
            
            external_delta = max(-0.1, min(0.1, external_delta))
            
            total_delta = external_delta + recovery_effect
            effective_mass = self.mood_mass.item() * 0.5 
            # 🔥 ИСПРАВЛЕНО: деление на ноль при effective_mass ≈ 0
            if abs(effective_mass) < 1e-6:
                effective_mass = 0.1
            mood_acceleration = total_delta / effective_mass
            
            # 🔥 ИСПРАВЛЕНО: new_velocity вычислялся mixing scalar + nn.Parameter
            # 0.6 * self.mood_velocity — это 0.6 * Parameter, результат — тензор.
            # + 0.4 * mood_acceleration (float) — нормально, но .item() в torch.clamp
            # может давать shape-проблемы. Явно конвертируем в скаляр.
            new_velocity_val = (
                0.6 * self.mood_velocity.item() +
                0.4 * mood_acceleration -
                self.mood_damping.item() * self.mood_velocity.item()
            )
            
            new_velocity_val = max(-0.2, min(0.2, new_velocity_val))
            self.mood_velocity.data.fill_(new_velocity_val)
            
            new_mood_val = self.mood_state.item() + self.mood_velocity.item() * 0.8
            new_mood_val = max(-1.0, min(1.0, new_mood_val))
            self.mood_state.data.fill_(new_mood_val)
            
            # 🔥 ДОБАВЛЕНО: ОБНОВЛЕНИЕ ИСТОРИИ
            idx = self._history_idx.item()
            self._mood_history[idx] = new_mood_val  # 🔥 ИСПРАВЛЕНО: new_mood_val вместо new_mood.item()
            self._history_idx.fill_((idx + 1) % 100)
            
            self._update_overload(current_mood)
    
    def get_modifiers(self) -> Dict[str, float]:
        """🔥 ОПТИМИЗИРОВАННЫЕ модификаторы на основе настроения"""
        mood = self.mood_state.item()
        
        if math.isnan(mood) or math.isinf(mood):
            mood = 0.0
            self.mood_state.data.fill_(0.0)
        
        # 🔥 ОПТИМИЗИРОВАНО: вычисляем sigmoid один раз
        mood_sigmoid = float(torch.sigmoid(torch.tensor(mood * 3.0)).item())
        plasticity_mult = 0.7 + 0.9 * mood_sigmoid
        resistance_mult = 1.8 - 1.2 * mood_sigmoid
        
        overload_effect = 1.0 / (1.0 + abs(mood) * self._overload_factor.item() * 1.2)
        
        return {
            "plasticity_mult": plasticity_mult * overload_effect,
            "resistance_mult": resistance_mult * overload_effect,
            "exploration_bonus": max(0, mood) ** 2 * 0.4 * overload_effect,
            "noise_mult": 1.0 + abs(mood) * 0.7,
            "learning_rate_mult": 0.7 + 0.6 * (1 - abs(mood)) * overload_effect,
            "overload_factor": self._overload_factor.item(),
            "overload_recovery": self._overload_recovery.item(),
        }
    
    def _update_overload(self, current_mood):
        """🔥 СИММЕТРИЧНАЯ коррекция экстремальных значений настроения"""
        if abs(current_mood) > 0.7:
            overload_growth = 1.5 + (abs(current_mood) - 0.7) * 2.0
            
            # 🔥 ИСПРАВЛЕНО: in-place обновление буферов
            new_overload = self._overload_factor.item() * overload_growth
            self._overload_factor.fill_(min(4.0, max(1.0, new_overload)))
            
            new_recovery = self._overload_recovery.item() - 0.12
            self._overload_recovery.fill_(max(0.05, min(1.0, new_recovery)))
        else:
            target_factor = torch.tensor(1.0, device=self._overload_factor.device)
            target_recovery = torch.tensor(1.0, device=self._overload_recovery.device)
            
            # Используем lerp для плавного перехода
            self._overload_factor.lerp_(target_factor, 0.25)
            self._overload_recovery.lerp_(target_recovery, 0.25)
       
    def get_trend(self) -> float:
        """Возвращает тренд настроения с корректной индексацией кольцевого буфера"""
        history = self._mood_history
        
        # 🔥 ИСПРАВЛЕНО: ненулевые записи могут быть отрицательными!
        # Проверяем (history != 0).sum(), а не history.sum() == 0
        nonzero_count = int((history != 0).sum().item())
        if nonzero_count == 0:
            return 0.0
        
        buffer_size = 100  # размер кольцевого буфера
        n = min(20, max(1, nonzero_count))
        
        idx = self._history_idx.item()
        
        # Берём последние n записей в хронологическом порядке
        indices = [(idx - 1 - i) % buffer_size for i in range(n)]
        recent = history[indices].flip(0)  # flip для правильного порядка
        
        if torch.isnan(recent).any() or torch.isinf(recent).any():
            return 0.0
        
        # 🔥 ИСПРАВЛЕНО: recent может содержать отрицательные значения (mood ∈ [-1,1])
        # Проверяем ненулевые, а не сумму
        if (recent == 0).all():
            return 0.0
        
        x = torch.arange(n, dtype=torch.float32, device=history.device)
        denominator = (x ** 2).sum() - x.sum() ** 2 / n
        
        if abs(denominator) < 1e-8:
            return 0.0
            
        slope = ((x * recent).sum() - x.sum() * recent.sum() / n) / denominator
        
        if torch.isnan(slope) or torch.isinf(slope):
            return 0.0
        
        return float(torch.tanh(slope * 120).item())

# ===================================================================
# ДИНАМИЧЕСКИЕ КОЭФФИЦИЕНТЫ v6 
# ===================================================================
class DynamicCoefficientsV6(nn.Module):
    """🔥 УСИЛЕННЫЕ динамические коэффициенты v6 (ОПТИМИЗИРОВАННЫЕ)"""   
    def __init__(self, num_traits: int, num_drives: int, drive_names: List[str] = None):
        super().__init__()
        self.num_traits = num_traits
        self.num_drives = num_drives
        self.drive_names = drive_names or []
        
        # Обучаемые базовые параметры
        self.base_plasticity = nn.Parameter(torch.zeros(num_traits))
        self.base_resistance = nn.Parameter(torch.zeros(num_traits))
        self.base_drive_rate = nn.Parameter(torch.zeros(num_drives))
        
        # Улучшенные матрицы влияния
        self.trait_influence = nn.Parameter(torch.randn(num_traits, num_traits) * 0.02)
        self.trait_to_drive = nn.Parameter(torch.randn(num_traits, num_drives) * 0.02)
        self.drive_to_trait = nn.Parameter(torch.randn(num_drives, num_traits) * 0.02)
        
        with torch.no_grad():
            self.trait_influence.data.fill_diagonal_(0)
        
        # Горячий буфер для расчетов
        self.register_buffer("_rolling_traits", torch.zeros(3, num_traits))
        self.register_buffer("_rolling_drives", torch.zeros(3, num_drives))
        
        # История и метрики
        self.register_buffer("_trait_history", torch.zeros(100, num_traits))
        self.register_buffer("_drive_history", torch.zeros(100, num_drives))
        self.register_buffer("_history_idx", torch.tensor(0))
        
        self.register_buffer("_trait_velocity", torch.zeros(num_traits))
        self.register_buffer("_trait_acceleration", torch.zeros(num_traits))
        self.register_buffer("_drive_velocity", torch.zeros(num_drives))
        
        self.register_buffer("_system_entropy", torch.tensor(0.5))
        self.register_buffer("_system_energy", torch.tensor(1.0))
        self.register_buffer("_system_stability", torch.tensor(0.5))
        
        logger.info(f"📊 Динамические коэффициенты v6 (FAST): {num_traits} черт, {num_drives} драйвов")
    
    def compute_plasticity(self, trait_values: torch.Tensor,
                           experience_count: int,
                           mood_mult: float = 1.0,
                           drive_values: torch.Tensor = None) -> torch.Tensor:
        """🔥 УСИЛЕННАЯ пластичность"""
        device = trait_values.device
        
        if torch.isnan(trait_values).any() or torch.isinf(trait_values).any():
            return torch.ones_like(trait_values) * 0.5
        
        base = torch.sigmoid(self.base_plasticity.to(device)) * 0.9 + 0.05
        position_factor = 0.1 + 5.9 * trait_values * (1 - trait_values)
        velocity_factor = 1.0 / (1.0 + torch.abs(self._trait_velocity.to(device)) * 20)
        experience_factor = 0.4 + 0.6 * math.exp(-experience_count / 80000)
        
        influence = torch.mv(self.trait_influence.to(device), trait_values)
        influence_factor = torch.sigmoid(influence * 1.0) * 0.4 + 0.6
        
        drive_factor = torch.ones_like(trait_values)
        if drive_values is not None:
            drive_effect = torch.matmul(
                drive_values.unsqueeze(0),
                self.drive_to_trait.to(device)
            ).squeeze(0)
            drive_factor = torch.sigmoid(drive_effect * 1.2) * 0.5 + 0.5
        
        stability_factor = 0.7 + 0.6 * self._system_stability.to(device)
        
        plasticity = (base * position_factor * velocity_factor * 
                     experience_factor * influence_factor * drive_factor * stability_factor)
        
        plasticity = plasticity * mood_mult
        
        if torch.isnan(plasticity).any() or torch.isinf(plasticity).any():
            plasticity = torch.ones_like(plasticity) * 0.5
        
        return torch.clamp(plasticity, 1e-6, 1.0)
    
    def compute_resistance(self, trait_values: torch.Tensor,
                           target_min: torch.Tensor,
                           target_max: torch.Tensor,
                           mood_mult: float = 1.0,
                           drive_values: torch.Tensor = None) -> torch.Tensor:
        """🔥 УСИЛЕННОЕ сопротивление"""
        device = trait_values.device
        
        if torch.isnan(trait_values).any() or torch.isinf(trait_values).any():
            return torch.ones_like(trait_values) * 0.01
        
        base = torch.sigmoid(self.base_resistance.to(device)) * 0.03
        
        target_center = (target_min.to(device) + target_max.to(device)) / 2
        target_width = (target_max.to(device) - target_min.to(device)) / 2
        
        displacement = trait_values - target_center
        normalized_dist = displacement / (target_width + 1e-6)
        
        inside = torch.abs(normalized_dist) < 1.0
        
        range_factor = torch.where(
            inside,
            normalized_dist ** 2 * 0.12,
            torch.sign(normalized_dist) * (torch.exp(torch.abs(normalized_dist) - 1.0) - 1.0) * 0.05
        )
        
        accel_factor = 1.0 + torch.abs(self._trait_acceleration.to(device)) * 10
        entropy_factor = 0.8 + self._system_entropy.to(device) * 0.4
        
        drive_resist_factor = torch.ones_like(trait_values)
        if drive_values is not None:
            drive_resist_effect = torch.matmul(
                drive_values.unsqueeze(0),
                self.drive_to_trait.to(device) * 0.2
            ).squeeze(0)
            drive_resist_factor = torch.sigmoid(-drive_resist_effect) * 0.5 + 0.5
        
        stability_factor = 0.95 + 0.1 * self._system_stability.to(device)
        
        resistance = (base + range_factor * 0.12) * accel_factor * entropy_factor * mood_mult * drive_resist_factor * stability_factor
        
        if torch.isnan(resistance).any() or torch.isinf(resistance).any():
            resistance = torch.ones_like(resistance) * 0.01
        
        return torch.clamp(resistance, 1e-6, 0.3)
    
    def compute_drive_dynamics(self, drive_values: torch.Tensor,
                               trait_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """🔥 ОПТИМИЗИРОВАННАЯ динамика драйвов"""
        device = drive_values.device
        
        if torch.isnan(drive_values).any() or torch.isinf(drive_values).any():
            return {
                "growth": torch.zeros_like(drive_values),
                "decay": torch.zeros_like(drive_values),
                "net_change": torch.zeros_like(drive_values)
            }
        
        # Конфиги драйвов (без изменений)
        drive_configs = {
            "novelty": {"base_mult": 1.2, "saturation_exp": 3.0, "hunger_power": 1.3, "decay_mult": 1.5},
            "fatigue": {"base_mult": 0.8, "saturation_exp": 1.8, "hunger_power": 2.5, "decay_mult": 2.0},
            "meaning": {"base_mult": 1.1, "saturation_exp": 2.5, "hunger_power": 2.0, "decay_mult": 1.8},
            "competence": {"base_mult": 1.0, "saturation_exp": 2.2, "hunger_power": 1.6, "decay_mult": 1.5},
            "identity": {"base_mult": 1.0, "saturation_exp": 2.5, "hunger_power": 2.0, "decay_mult": 1.8},
            "social": {"base_mult": 1.0, "saturation_exp": 2.5, "hunger_power": 2.0, "decay_mult": 1.8},
            "share": {"base_mult": 0.9, "saturation_exp": 2.0, "hunger_power": 2.0, "decay_mult": 1.8},
        }
        
        base_rate_raw = torch.sigmoid(self.base_drive_rate.to(device)) * 0.008
        trait_influence = torch.mv(self.trait_to_drive.to(device).T, trait_values)
        trait_factor = torch.tanh(trait_influence * 2.0) * 0.3 + 0.7
        
        growth = torch.zeros_like(drive_values)
        decay = torch.zeros_like(drive_values)
        
        # 🔥 ОПТИМИЗИРОВАНО: векторизованные вычисления для всех драйвов
        for i in range(self.num_drives):
            if i < len(self.drive_names):
                drive_name = self.drive_names[i]
                config = drive_configs.get(drive_name, {"base_mult": 1.0, "saturation_exp": 1.0, "hunger_power": 1.0, "decay_mult": 1.0})
            else:
                config = {"base_mult": 1.0, "saturation_exp": 1.0, "hunger_power": 1.0, "decay_mult": 1.0}
            
            base_rate = base_rate_raw[i] * config["base_mult"]
            saturation = 1.0 - drive_values[i] ** (config["saturation_exp"] * 1.8)
            hunger = (1.0 - drive_values[i] + 1e-6) ** (config["hunger_power"] * 1.8)
            velocity_damping = 1.0 / (1.0 + torch.abs(self._drive_velocity[i]) * 15)
            # 🔥 ИСПРАВЛЕНО: self._system_stability — тензор на CPU, trait_values на GPU.
            # Прямое использование в арифметике с GPU-тензором создаёт проблемы.
            # Явно извлекаем .item() и создаём тензор на нужном устройстве.
            stability_factor = 0.8 + 0.4 * self._system_stability.item()
            
            growth[i] = base_rate * trait_factor[i] * saturation * hunger * velocity_damping * stability_factor * 1.2
            decay[i] = drive_values[i] ** 3 * 0.005 * config["decay_mult"]
        
        net_change = growth - decay
        
        # 🔥 ОПТИМИЗИРОВАНО: векторизованная балансировка вместо циклов
        mean_drive = drive_values.mean()
        
        if mean_drive < 0.3:
            balance_boost = (0.4 - mean_drive) * 0.025
            net_change = net_change + balance_boost
        elif mean_drive > 0.7:
            balance_reduction = (mean_drive - 0.6) * 0.03
            net_change = net_change - balance_reduction
        
        if mean_drive > 0.55:
            excess = mean_drive - 0.55
            correction_strength = torch.clamp(excess * 0.07, max=0.03)
            correction = excess * excess * correction_strength * 1.5
            net_change -= correction
        elif mean_drive < 0.45:
            deficit = 0.45 - mean_drive
            correction_strength = torch.clamp(deficit * 0.07, max=0.03)
            correction = deficit * deficit * correction_strength * 1.5
            net_change += correction
        
        if torch.isnan(net_change).any() or torch.isinf(net_change).any():
            net_change = torch.zeros_like(net_change)
        
        return {
            "growth": growth,
            "decay": decay,
            "net_change": net_change
        }
    
    def update_history(self, trait_values: torch.Tensor, drive_values: torch.Tensor):
        """🚀 РЕАКТИВНОЕ обновление истории"""
        device = trait_values.device
        idx = self._history_idx
        
        if not torch.isfinite(trait_values).all():
            trait_values = torch.zeros_like(trait_values)
        if not torch.isfinite(drive_values).all():
            drive_values = torch.ones_like(drive_values) * 0.5

        # 🔥 ИСПРАВЛЕНО: используем .data.copy_() вместо присвоения, 
        # чтобы не заменять register_buffer на новый тензор вне state_dict
        self._rolling_traits.data.copy_(torch.roll(self._rolling_traits, shifts=1, dims=0))
        self._rolling_drives.data.copy_(torch.roll(self._rolling_drives, shifts=1, dims=0))
        self._rolling_traits.data[0] = trait_values.detach()
        self._rolling_drives.data[0] = drive_values.detach()

        t_0, t_1, t_2 = self._rolling_traits[0], self._rolling_traits[1], self._rolling_traits[2]
        d_0, d_1 = self._rolling_drives[0], self._rolling_drives[1]

        self._trait_velocity.data.copy_(t_0 - t_1)
        self._drive_velocity.data.copy_(d_0 - d_1)
        
        prev_velocity = t_1 - t_2
        self._trait_acceleration.data.copy_(self._trait_velocity - prev_velocity)

        self._system_energy.data.copy_(torch.norm(t_0) / math.sqrt(self.num_traits))

        curr_idx_int = idx.item()
        self._trait_history[curr_idx_int] = t_0.cpu()
        self._drive_history[curr_idx_int] = d_0.cpu()

        if curr_idx_int >= 20:
            recent = self._trait_history[max(0, curr_idx_int-20):curr_idx_int+1]
            std_val = recent.std(dim=0).mean()
            self._system_stability.data.copy_(torch.clamp(1.0 - std_val * 1.5, 0.0, 1.0))
            
            var_val = recent.var(dim=0).mean()
            self._system_entropy.data.copy_(torch.clamp(var_val * 1000, 0.0, 1.0))

        self._history_idx.data.fill_((curr_idx_int + 1) % 100)

# ===================================================================
# СИСТЕМА ДОЛГОСРОЧНЫХ ЦЕЛЕЙ 
# ===================================================================
class GoalSystem(nn.Module):
    """🎯 Система долгосрочных целей с динамическим приоритетом"""
    
    def __init__(self, num_traits: int, num_goals: int = 5):
        super().__init__()
        self.num_traits = num_traits
        self.num_goals = num_goals
        
        self.goal_embeddings = nn.Embedding(num_goals, num_traits)
        self.goal_progress = nn.Parameter(torch.zeros(num_goals))
        self.goal_priority = nn.Parameter(torch.ones(num_goals))
        self.goal_urgency = nn.Parameter(torch.zeros(num_goals))
        
        self.progress_network = nn.Sequential(
            nn.Linear(num_traits * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.register_buffer("_goal_history", torch.zeros(50, num_goals))
        self.register_buffer("_history_idx", torch.tensor(0))
        
        logger.info(f"🎯 Система долгосрочных целей инициализирована: {num_goals} целей")
    
    def update_progress(self, current_traits: torch.Tensor, target_traits: torch.Tensor):
        # 🔥 ПАТЧ 4: Нормализация goal_embeddings через sigmoid
        # ПРОБЛЕМА: goal_embeddings инициализированы N(0,1), current_traits ∈ [0,1]
        # → dist ≈ sqrt(11*0.3) ≈ 1.0 → exp(-1.0) ≈ 0.37 ВСЕГДА
        # ТЕПЕРЬ: torch.sigmoid(goal_emb) ∈ [0,1] как current_traits
        with torch.no_grad():
            for i in range(self.num_goals):
                goal_emb = self.goal_embeddings(torch.tensor(i, device=current_traits.device))
                # 🔥 Нормализуем goal в [0,1] как current_traits
                goal_emb_norm = torch.sigmoid(goal_emb)
                dist = torch.norm(current_traits - goal_emb_norm)
                # Масштабируем: dist/sqrt(num_traits) → [0,1] → exp(-3x) → реальный прогресс
                normalized_dist = dist / (self.num_traits ** 0.5 + 1e-8)
                actual_progress = torch.exp(-3.0 * normalized_dist)
                # Теперь: goal близко (dist≈0) → progress≈1.0, далеко (dist≈1.0) → progress≈0.05
                
                self.goal_progress[i] = 0.95 * self.goal_progress[i] + 0.05 * actual_progress
                curr_p = self.goal_progress[i].item()
                
                if curr_p > 0.85:
                    target_priority = 0.3
                elif curr_p < 0.15:
                    target_priority = 0.5
                else:
                    target_priority = 1.5
                
                self.goal_priority[i].data.lerp_(torch.tensor(target_priority, device=self.goal_priority.device), 0.1)
    
    def get_goal_influence(self, current_traits: torch.Tensor) -> torch.Tensor:
        # 🔥 ПАТЧ 4: Нормализация goal_embeddings через sigmoid
        device = current_traits.device
        total_steer = torch.zeros_like(current_traits)
        
        for i in range(self.num_goals):
            goal_emb = self.goal_embeddings(torch.tensor(i, device=device))
            goal_emb_norm = torch.sigmoid(goal_emb)  # 🔥 Нормализовать в [0,1]!
            desired_direction = goal_emb_norm - current_traits
            importance = self.goal_priority[i] * (1.0 - self.goal_progress[i])
            total_steer += desired_direction * importance
            
        steer_norm = torch.norm(total_steer)
        max_force = 0.1
        if steer_norm > max_force:
            total_steer = total_steer * (max_force / steer_norm)
            
        return total_steer
    
    def get_goal_report(self) -> Dict:
        """Отчет о целях"""
        return {
            "progress": {f"goal_{i}": self.goal_progress[i].item() for i in range(self.num_goals)},
            "priority": {f"goal_{i}": self.goal_priority[i].item() for i in range(self.num_goals)},
            "urgency": {f"goal_{i}": self.goal_urgency[i].item() for i in range(self.num_goals)},
        }

# ===================================================================
# УЛУЧШЕННЫЕ ВЕСА ДЕЙСТВИЙ
# ===================================================================
class EnhancedActionWeights(nn.Module):
    """🎯 Улучшенные веса влияния действий"""   
    def __init__(self, num_traits: int, action_names: List[str] = None):
        super().__init__()
        self.num_traits = num_traits
        self.action_names = action_names or [
            "research", "explore", "reflect", "think",
            "social", "communicate", "create", "creative",
            "structure", "organize"
        ]
        self.num_actions = len(self.action_names)
        
        self.action_to_idx = {name: i for i, name in enumerate(self.action_names)}
        self.action_weights = nn.Parameter(
            torch.randn(self.num_actions, num_traits) * 0.1
        )
        
        self.register_buffer("_action_efficacy", torch.ones(self.num_actions))
        self.register_buffer("_action_usage", torch.zeros(self.num_actions))
        self.register_buffer("_last_trait_change", torch.zeros(num_traits))
        
        self.register_buffer("_efficacy_history", torch.zeros(100, self.num_actions))
        self.register_buffer("_efficacy_idx", torch.tensor(0))
        
        logger.info(f"🎯 Улучшенные веса действий: {self.num_actions} действий")
    
    def get_weights(self, action_type: str, 
                    trait_values: torch.Tensor,
                    mood_modifier: float = 1.0) -> torch.Tensor:
        """🔥 УЛУЧШЕННЫЕ адаптивные веса для действия"""
        device = trait_values.device
        weights = torch.zeros(self.num_traits, device=device)
        matched_indices = []
        
        for i, action_name in enumerate(self.action_names):
            if action_name in action_type.lower():
                matched_indices.append(i)
        
        if matched_indices:
            for idx in matched_indices:
                weights += self.action_weights[idx].to(device)
            weights = weights / len(matched_indices)
        else:
            weights = self.action_weights[0].to(device) * 0.3
        
        if matched_indices:
            current_efficacy = torch.mean(self._action_efficacy[matched_indices]).to(device)
        else:
            current_efficacy = torch.tensor(0.5, device=device)
        
        edge_proximity = 4 * trait_values * (1 - trait_values)
        adaptation = 0.4 + 0.6 * edge_proximity
        
        usage_entropy = -torch.sum(
            F.softmax(self._action_usage.float(), dim=0) * 
            torch.log(F.softmax(self._action_usage.float(), dim=0) + 1e-8)
        )
        diversity_bonus = 1.0 + torch.sigmoid(usage_entropy - 1.0) * 0.2
        
        return weights * adaptation * current_efficacy * mood_modifier * diversity_bonus
    
    def update_efficacy(self, action_type: str,
                        trait_values_before: torch.Tensor,
                        trait_values_after: torch.Tensor,
                        target_center: torch.Tensor) -> None:
        """🔥 УЛУЧШЕННОЕ обновление эффективности"""
        device = trait_values_before.device
        
        with torch.no_grad():
            dist_before = torch.abs(trait_values_before - target_center.to(device))
            dist_after = torch.abs(trait_values_after - target_center.to(device))
            improvement = torch.mean(dist_before - dist_after).item()
            
            matched_indices = []
            for i, action_name in enumerate(self.action_names):
                if action_name in action_type.lower():
                    matched_indices.append(i)
            
            if not matched_indices:
                matched_indices = [0]
            
            for idx in matched_indices:
                efficacy_gain = 0.1 + max(0.0, improvement * 15.0)
                new_efficacy = 0.9 * self._action_efficacy[idx] + 0.1 * efficacy_gain
                self._action_efficacy[idx] = torch.clamp(new_efficacy, 0.1, 2.0)
                self._action_usage[idx] += 1
            
            self._last_trait_change = trait_values_after - trait_values_before
            
            idx_val = self._efficacy_idx.item()
            self._efficacy_history[idx_val] = self._action_efficacy.clone()
            self._efficacy_idx.fill_((idx_val + 1) % 100)
    
    def get_efficacy_report(self) -> Dict:
        """Отчет об эффективности действий"""
        return {
            "efficacy": {name: self._action_efficacy[i].item() 
                        for i, name in enumerate(self.action_names)},
            "usage": {name: self._action_usage[i].item() 
                     for i, name in enumerate(self.action_names)},
            "diversity": float(-torch.sum(
                F.softmax(self._action_usage.float(), dim=0) * 
                torch.log(F.softmax(self._action_usage.float(), dim=0) + 1e-8)
            ).item())
        }

# ===================================================================
# 🔮 ПРЕДИКТИВНОЕ КОДИРОВАНИЕ v1.0 — Surprise как главный драйвер памяти
# ===================================================================
class PredictiveCodingLayer(nn.Module):
    """
    🔮 Predictive Coding — предсказание → ошибка → сюрприз → write_gate
    
    Принцип (Free Energy Principle, Karl Friston):
    1. ДО получения входа: генерируем prediction_vector (что ожидаем увидеть)
    2. ПОСЛЕ получения входа: MSE(prediction, actual) = prediction_error
    3. prediction_error → нормализованный surprise ∈ [0, 1]
    4. surprise модулирует write_gate:
       - Высокий surprise → write_gate → 1.0 (НОВОЕ! ПИШИ В ПАМЯТЬ!)
       - Низкий surprise → write_gate → ~0.2 (ожидаемое, не пиши)
    
    Это решает проблему: сейчас hebb_write_gate контролируется только PPO-контроллером,
    который не знает, насколько вход "неожиданный". Predictive Coding добавляет
    ЧИСТЫЙ МАТЕМАТИЧЕСКИЙ сигнал неожиданности.
    """
    
    def __init__(self, hidden_dim: int, prediction_horizon: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.prediction_horizon = prediction_horizon
        
        # ── Предиктор: prev_hidden + context → predicted_hidden ──
        # Лёгкая сеть (3 слоя), обучается self-supervised
        # Вход: [prev_hidden (hidden_dim) + context (hidden_dim)] = 2 * hidden_dim
        # Выход: predicted_hidden (hidden_dim)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        # Xavier init с малым gain → предсказания начинаются осторожные
        for layer in self.predictor:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.3)
                nn.init.zeros_(layer.bias)
        
        # ── EMA для адаптивной нормализации surprise ──
        # surprise_raw = MSE + cosine_error
        # Нормализуем через running mean/std → z-score → sigmoid → [0, 1]
        self.register_buffer('surprise_ema', torch.tensor(0.05))        # running mean
        self.register_buffer('surprise_var_ema', torch.tensor(0.001))   # running variance
        self.register_buffer('surprise_count', torch.tensor(0.0))       # count for Welford
        self.register_buffer('global_surprise', torch.tensor(0.0))      # текущий нормализованный surprise
        
        # ── Коэффициенты для surprise → write_gate модуляции ──
        # 🔥 ИСПРАВЛЕНО: register_buffer вместо nn.Parameter!
        # При nn.Parameter градиенты от основного loss толкали beta → ∞
        # (beta взорвался до 9.1e15, gate_mod всегда 1.0).
        # Теперь это фиксированные гиперпараметры — surprise-сигнал
        # модулирует gate через формулу, а не через градиенты.
        self.register_buffer('surprise_gate_alpha', torch.tensor(2.0))   # сила влияния surprise
        self.register_buffer('surprise_gate_beta', torch.tensor(0.15))   # baseline gate (низкий!)
        
        # ── Буфер предыдущего hidden state ──
        self.register_buffer('_prev_hidden_pooled', torch.zeros(hidden_dim))
        self.register_buffer('_prev_prediction', torch.zeros(hidden_dim))
        self._prediction_valid = False  # первый шаг — нет предыдущего hidden
        self._last_memory_context = None  # 🔥 сохраняем контекст для pc_prediction_loss
        
        # ── Статистика для логирования ──
        self._step_count = 0
        self._surprise_history = deque(maxlen=200)
        self._prediction_errors_raw = deque(maxlen=200)
        self._mse_history = deque(maxlen=200)
        self._cosine_history = deque(maxlen=200)
        
        # ── Predictor optimizer (отдельный, чтобы не конфликтовать с основным) ──
        self._predictor_optimizer = None
        self._predictor_lr = 1e-4
        
        logger.info(f"🔮 PredictiveCodingLayer инициализирован: dim={hidden_dim}, "
                    f"alpha=2.00 (buffer), beta=0.15 (buffer)")
    
    def generate_prediction(self, prev_hidden: torch.Tensor, 
                           memory_context: torch.Tensor = None) -> torch.Tensor:
        """
        Фаза 1: Генерация предсказания ДО прихода реального входа.
        
        Args:
            prev_hidden: пулированный hidden state с предыдущего шага [B, D] или [D]
            memory_context: опциональный контекст из памяти [B, D] или [D]
        
        Returns:
            prediction_vector: предсказание следующего hidden state [B, D]
        """
        device = prev_hidden.device
        
        # Нормализация размерностей
        if prev_hidden.dim() == 1:
            prev_hidden = prev_hidden.unsqueeze(0)
        
        # Если нет memory_context — используем нули
        if memory_context is None:
            memory_context = torch.zeros_like(prev_hidden)
        elif memory_context.dim() == 1:
            memory_context = memory_context.unsqueeze(0)
        
        # Защита от размерностей
        if memory_context.shape[-1] != prev_hidden.shape[-1]:
            # Адаптируем через усреднение или повторение
            if memory_context.shape[-1] < prev_hidden.shape[-1]:
                repeat_factor = prev_hidden.shape[-1] // memory_context.shape[-1] + 1
                memory_context = memory_context.repeat(1, repeat_factor)[:, :prev_hidden.shape[-1]]
            else:
                memory_context = memory_context[:, :prev_hidden.shape[-1]]
        
        # Match batch sizes
        if memory_context.shape[0] != prev_hidden.shape[0]:
            min_batch = min(prev_hidden.shape[0], memory_context.shape[0])
            prev_hidden = prev_hidden[:min_batch]
            memory_context = memory_context[:min_batch]
        
        # Конкатенируем: [prev_hidden | memory_context] → predictor
        predictor_input = torch.cat([prev_hidden, memory_context], dim=-1)
        predictor_input = torch.clamp(predictor_input, -5.0, 5.0)  # анти-взрыв
        
        # Генерируем предсказание (без градиентов — предсказание не учит основной модель)
        with torch.no_grad():
            prediction = self.predictor(predictor_input.detach())
        
        # Сохраняем для следующего шага
        self._prev_prediction = prediction.mean(dim=0).detach().clone()
        # 🔥 Сохраняем memory_context для использования в pc_prediction_loss
        self._last_memory_context = memory_context.mean(dim=0).detach().clone()
        self._prediction_valid = True
        
        return prediction
    
    def compute_surprise(self, prediction: torch.Tensor, 
                        actual_hidden: torch.Tensor) -> Dict[str, Any]:
        """
        Фаза 2: Вычисление surprise после получения реального hidden state.
        
        Args:
            prediction: предсказанный hidden state [B, D] или [D]
            actual_hidden: реальный hidden state от трансформера [B, D] или [D]
        
        Returns:
            dict с surprise, mse, cosine_sim, gate_modulation
        """
        self._step_count += 1
        
        # Нормализация размерностей
        if prediction.dim() == 1:
            prediction = prediction.unsqueeze(0)
        if actual_hidden.dim() == 1:
            actual_hidden = actual_hidden.unsqueeze(0)
        
        # Match batch sizes
        if prediction.shape[0] != actual_hidden.shape[0]:
            min_batch = min(prediction.shape[0], actual_hidden.shape[0])
            prediction = prediction[:min_batch]
            actual_hidden = actual_hidden[:min_batch]
        
        # ── Вычисление ошибок ──
        # MSE (нормализованный — по размерности)
        mse = F.mse_loss(prediction, actual_hidden.detach())
        mse_val = mse.item()
        
        # Cosine error (1 - cos_sim) — направление важно, не только магнитуда
        cos_sim = F.cosine_similarity(prediction, actual_hidden.detach(), dim=-1).mean()
        cos_error = (1.0 - cos_sim.item()) * 0.5  # → [0, 1]
        
        # Комбинированная ошибка: MSE даёт магнитуду, cosine — направление
        # Взвешенная сумма (cosine важнее — семантическое сходство)
        raw_error = 0.35 * mse_val + 0.65 * cos_error
        raw_error = max(0.0, min(1.0, raw_error))  # clamp
        
        # ── Адаптивная нормализация (Welford's online algorithm) ──
        # Surprise — это z-score raw_error относительно running statistics
        # Если ошибка выше среднего → surprise > 0.5, ниже → < 0.5
        self.surprise_count += 1
        delta = raw_error - self.surprise_ema
        self.surprise_ema += delta / self.surprise_count
        delta2 = raw_error - self.surprise_ema
        self.surprise_var_ema += delta * delta2
        
        # Z-score → sigmoid → [0, 1]
        std = torch.sqrt(self.surprise_var_ema / (self.surprise_count + 1e-8)).clamp(min=1e-6)
        z_score = (raw_error - self.surprise_ema.item()) / std.item()
        
        # Sigmoid с усилением: крутой переход вокруг 0
        surprise = 1.0 / (1.0 + math.exp(-z_score * 1.5))
        surprise = max(0.0, min(1.0, surprise))
        
        # ── Сохраняем глобальный surprise ──
        self.global_surprise.fill_(surprise)
        
        # ── История для логирования ──
        self._surprise_history.append(surprise)
        self._prediction_errors_raw.append(raw_error)
        self._mse_history.append(mse_val)
        self._cosine_history.append(cos_sim.item())
        
        # ── Вычисляем gate modulation ──
        # 🔥 ИСПРАВЛЕНО: новая формула с плавной кривой
        # Старая: gate = beta + alpha * surprise — при alpha=2, surprise>0.4 → уже 1.0
        # Новая: gate = beta + (1 - beta) * sigmoid(alpha * (surprise - 0.3))
        #   - surprise < 0.3 → gate ≈ beta (0.15) — ожидаемое, НЕ пиши
        #   - surprise ≈ 0.3 → gate ≈ 0.5 — порог, начало записи
        #   - surprise → 1.0 → gate → 1.0 — НОВОЕ! ПИШИ!
        # Плавный S-переход вместо линейного, который сразу упирался в ceiling.
        alpha = self.surprise_gate_alpha.item()
        beta = self.surprise_gate_beta.item()
        sigmoid_input = alpha * (surprise - 0.3)  # surprise=0.3 — точка перегиба
        sigmoid_input = max(-10.0, min(10.0, sigmoid_input))  # анти-overflow
        smooth_gate = 1.0 / (1.0 + math.exp(-sigmoid_input))
        gate_modulation = beta + (1.0 - beta) * smooth_gate
        gate_modulation = max(0.05, min(1.0, gate_modulation))
        
        # ── Обучаем предиктор (self-supervised) ──
        # Predictor учится минимизировать ошибку предсказания
        # Это НЕ конфликтует с основным обучением, т.к. predictor detached
        # 🔥 ИСПРАВЛЕНО: обучаем на КАЖДОМ шаге (было каждый 2-й)
        if self.training:
            self._train_predictor_step(prediction, actual_hidden.detach())
        
        # ── Сохраняем actual для следующего шага ──
        self._prev_hidden_pooled = actual_hidden.mean(dim=0).detach().clone()
        
        result = {
            'surprise': surprise,
            'mse': mse_val,
            'cosine_sim': cos_sim.item(),
            'raw_error': raw_error,
            'z_score': z_score,
            'gate_modulation': gate_modulation,
            'predictor_loss': mse.item() if isinstance(mse, torch.Tensor) else mse_val,
        }
        
        # 🔥 v20.1: Реже + debug — не спамим
        if self._step_count % 500 == 0:
            avg_surprise = sum(list(self._surprise_history)[-50:]) / min(50, len(self._surprise_history))
            avg_mse = sum(list(self._mse_history)[-50:]) / min(50, len(self._mse_history))
            logger.debug(
                f"🔮 PredictiveCoding [step={self._step_count}]: "
                f"surprise={surprise:.4f} (avg={avg_surprise:.4f}), "
                f"mse={mse_val:.5f} (avg={avg_mse:.5f}), "
                f"cos_sim={cos_sim.item():.4f}, "
                f"gate_mod={gate_modulation:.4f}, "
                f"alpha={alpha:.2f}, beta={beta:.2f}, "
                f"ema_mean={self.surprise_ema.item():.5f}, ema_std={std.item():.5f}"
            )
        
        return result
    
    def _train_predictor_step(self, prediction: torch.Tensor, target: torch.Tensor):
        """
        Обучение предиктора: минимизация MSE(predicted, actual).
        Отдельный оптимизатор, не влияет на основной backward pass.
        🔥 ИСПРАВЛЕНО: используем реальный memory_context вместо dummy zeros.
        """
        if self._predictor_optimizer is None:
            self._predictor_optimizer = torch.optim.AdamW(
                self.predictor.parameters(),
                lr=self._predictor_lr,
                weight_decay=0.01
            )
        
        # Пересчитываем с градиентами (prediction был no_grad)
        prev_h = self._prev_hidden_pooled.detach().unsqueeze(0).to(prediction.device)
        
        # 🔥 Используем реальный memory_context, если есть
        mem_ctx = getattr(self, '_last_memory_context', None)
        if mem_ctx is not None:
            mem_ctx = mem_ctx.detach().to(prediction.device)
            if mem_ctx.dim() == 1:
                mem_ctx = mem_ctx.unsqueeze(0)
            # Защита размерностей
            if mem_ctx.shape[-1] != prev_h.shape[-1]:
                if mem_ctx.shape[-1] < prev_h.shape[-1]:
                    rep = prev_h.shape[-1] // mem_ctx.shape[-1] + 1
                    mem_ctx = mem_ctx.repeat(1, rep)[:, :prev_h.shape[-1]]
                else:
                    mem_ctx = mem_ctx[:, :prev_h.shape[-1]]
            if mem_ctx.shape[0] != prev_h.shape[0]:
                mem_ctx = mem_ctx[:prev_h.shape[0]]
        else:
            mem_ctx = torch.zeros_like(prev_h)
        
        predictor_input = torch.cat([prev_h, mem_ctx], dim=-1)
        predictor_input = torch.clamp(predictor_input, -5.0, 5.0)
        
        pred_with_grad = self.predictor(predictor_input)
        target_detached = target.mean(dim=0, keepdim=True).detach()
        
        # Match batch size
        if pred_with_grad.shape[0] != target_detached.shape[0]:
            min_b = min(pred_with_grad.shape[0], target_detached.shape[0])
            pred_with_grad = pred_with_grad[:min_b]
            target_detached = target_detached[:min_b]
        
        loss = F.mse_loss(pred_with_grad, target_detached)
        
        self._predictor_optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
        self._predictor_optimizer.step()
    
    def get_surprise_signal(self) -> float:
        """Возвращает текущий нормализованный surprise для внешних потребителей."""
        return self.global_surprise.item()
    
    def get_gate_modulation(self) -> float:
        """Возвращает gate_modulation на основе текущего surprise (S-кривая)."""
        alpha = self.surprise_gate_alpha.item()
        beta = self.surprise_gate_beta.item()
        surprise = self.global_surprise.item()
        sigmoid_input = alpha * (surprise - 0.3)
        sigmoid_input = max(-10.0, min(10.0, sigmoid_input))
        smooth_gate = 1.0 / (1.0 + math.exp(-sigmoid_input))
        gate_mod = beta + (1.0 - beta) * smooth_gate
        return max(0.05, min(1.0, gate_mod))
    
    def get_prediction_valid(self) -> bool:
        """Есть ли валидное предсказание для текущего шага."""
        return self._prediction_valid
    
    def reset_prediction(self):
        """Сброс при новом разговоре / начале обучения."""
        self._prediction_valid = False
        self._prev_hidden_pooled.zero_()
        self._prev_prediction.zero_()
        self._last_memory_context = None  # 🔥 сбрасываем контекст


# ===================================================================
# 🌀 GENERATIVE REPLAY — REM-фаза сна: консолидация через повторное проживание
# ===================================================================
class GenerativeReplayLayer(nn.Module):
    """
    🌀 Generative Replay — консолидация памяти через генеративное повторное проживание
    
    Принцип (Shin et al., 2017; van de Ven & Tolias, 2020):
    1. Replay Buffer хранит (hidden_state, centroid_context) пары из реальных шагов
    2. Каждый N-й шаг: сэмплируем из буфера → predictor генерирует "dream"
    3. Consistency Loss: MSE(predictor(dream), stored_hidden) — предотвращает forgetting
    4. Dream Surprise: если dream неожиданный → память нуждается в обновлении (reconsolidation)
    5. Anti-forgetting: старые паттерны повторно "проживаются" через модель
    
    Интеграция с Predictive Coding:
    - Predictor уже обучен предсказывать "что дальше" из (prev_hidden + context)
    - Generative Replay использует predictor для генерации "dreams" из centroid-семян
    - Dream surprise через compute_surprise → если surprise высокий → reconsolidation
    
    Три режима:
    - AWAKE: лёгкий replay каждый N-й шаг (replay_frequency=4), 1 sample
    - SLOW_WAVE: средний replay, 2 samples, фокус на стабильности
    - REM: глубокий replay, 4 samples, фокус на consolidation + novelty
    
    Anti-forgetting гарантия:
    - Чем старше запись в буфере → тем выше приоритет выбора (recency bias инвертирован)
    - Это заставляет модель "вспоминать" старые паттерны, а не только недавние
    """
    
    def __init__(self, hidden_dim: int, buffer_size: int = 200,
                 replay_frequency: int = 4, replay_num_samples: int = 2,
                 replay_temperature: float = 0.8, predictor_ref=None):  # predictor_ref deprecated, kept for compat
        super().__init__()
        self.hidden_dim = hidden_dim
        self.buffer_size = buffer_size
        self.replay_frequency = replay_frequency
        self.replay_num_samples = replay_num_samples
        self.replay_temperature = replay_temperature
        # 🔥 ИСПРАВЛЕНО: НЕ храним predictor_ref как nn.Module атрибут!
        # Раньше: self.predictor_ref = predictor_ref → PyTorch регистрировал как submodule →
        # веса predictor дублировались в state_dict под generative_replay.predictor_ref.*
        # safetensors ругался: "Some tensors share memory".
        # Теперь: predictor передаётся явно через generate_dream(predictor=...),
        # а _predictor_ref хранится как обычный Python-атрибут (НЕ submodule).
        object.__setattr__(self, '_predictor_ref', predictor_ref)
        
        # ── Replay Buffer: кольцевой буфер (hidden, context) пар ──
        # Используем register_buffer для autocast/device совместимости
        self.register_buffer('_replay_hidden', torch.zeros(buffer_size, hidden_dim))
        self.register_buffer('_replay_context', torch.zeros(buffer_size, hidden_dim))
        self.register_buffer('_replay_age', torch.zeros(buffer_size, dtype=torch.long))
        self.register_buffer('_replay_active', torch.zeros(buffer_size, dtype=torch.bool))
        self._replay_write_idx = 0
        self._replay_count = 0
        
        # ── Статистика для логирования ──
        self._step_count = 0
        self._replay_loss_history = deque(maxlen=200)
        self._dream_surprise_history = deque(maxlen=200)
        self._consistency_history = deque(maxlen=200)
        
        # ── Dream projector: проецирует dream-выход обратно в hidden_dim ──
        # Это нужно, если dream идёт через predictor (выход = hidden_dim),
        # но мы хотим дополнительную трансформацию для diversity
        self.dream_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Малый init → dream_projector начинается как почти identity
        for layer in self.dream_projector:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=0.1)
                nn.init.zeros_(layer.bias)
        
        # ── EMA для dream quality tracking ──
        self.register_buffer('dream_quality_ema', torch.tensor(0.5))
        self.register_buffer('replay_consolidation_score', torch.tensor(0.0))
        
        predictor_status = "с predictor" if predictor_ref is not None else "без predictor"
        logger.info(f"🌀 GenerativeReplayLayer инициализирован: buffer={buffer_size}, "
                    f"freq={replay_frequency}, samples={replay_num_samples}, "
                    f"temp={replay_temperature}, {predictor_status}")
    
    def store_experience(self, hidden_state: torch.Tensor, 
                         memory_context: torch.Tensor = None):
        """
        Сохраняет опыт в replay buffer.
        Вызывается на каждом шаге _forward_impl после вычисления hidden_states.
        
        Args:
            hidden_state: пулированный hidden state [D]
            memory_context: контекст из centroid memory [D] или None
        """
        if hidden_state.dim() > 1:
            hidden_state = hidden_state.mean(dim=0)
        if memory_context is not None and memory_context.dim() > 1:
            memory_context = memory_context.mean(dim=0)
        
        idx = self._replay_write_idx % self.buffer_size
        
        self._replay_hidden[idx].copy_(hidden_state.detach())
        if memory_context is not None:
            self._replay_context[idx].copy_(memory_context.detach())
        else:
            self._replay_context[idx].zero_()
        
        self._replay_age[idx].fill_(self._step_count)
        self._replay_active[idx].fill_(True)
        
        self._replay_write_idx += 1
        self._replay_count = min(self._replay_count + 1, self.buffer_size)
    
    def sample_replay(self, num_samples: int = None, 
                      temperature: float = None) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Сэмплирует из replay buffer с anti-forgetting bias.
        Старые записи получают БОЛЬШИЙ вес выбора (инверсия recency bias).
        
        Returns:
            (hidden_states, contexts, ages) — [num_samples, D], [num_samples, D], [num_samples]
            или None если буфер пуст
        """
        if self._replay_count < 2:
            return None
        
        num_samples = num_samples or self.replay_num_samples
        temperature = temperature or self.replay_temperature
        device = self._replay_hidden.device
        
        # Активные индексы
        active_mask = self._replay_active[:self._replay_count]
        active_indices = active_mask.nonzero(as_tuple=True)[0]
        
        if len(active_indices) < 2:
            return None
        
        # ── Anti-forgetting bias: старые записи → выше приоритет ──
        ages = self._replay_age[active_indices].float()
        if self._step_count > 0:
            # Нормализуем возраст: 0 = самый свежий, 1 = самый старый
            age_normalized = 1.0 - (ages / max(self._step_count, 1))
            # Инвертируем: старые → высокий weight
            anti_forget_weights = (1.0 - age_normalized) ** temperature
            anti_forget_weights = anti_forget_weights / (anti_forget_weights.sum() + 1e-8)
        else:
            anti_forget_weights = torch.ones(len(active_indices), device=device) / len(active_indices)
        
        # Сэмплируем с весами
        num_samples = min(num_samples, len(active_indices))
        sampled_local = torch.multinomial(anti_forget_weights, num_samples, replacement=False)
        sampled_indices = active_indices[sampled_local]
        
        hidden_samples = self._replay_hidden[sampled_indices]
        context_samples = self._replay_context[sampled_indices]
        age_samples = self._replay_age[sampled_indices]
        
        return hidden_samples, context_samples, age_samples
    
    def generate_dream(self, hidden_seed: torch.Tensor, 
                       context_seed: torch.Tensor,
                       predictor: nn.Module = None) -> torch.Tensor:
        """
        Генерирует "dream" — предсказание следующего состояния из seed.
        
        Использует predictor (если доступен) для генерации dream,
        затем dream_projector для добавления diversity.
        
        Args:
            hidden_seed: стартовый hidden state [B, D]
            context_seed: контекст памяти [B, D]
            predictor: ссылка на PredictiveCodingLayer.predictor
            
        Returns:
            dream_output: "dream" hidden state [B, D]
        """
        # 🔥 ИСПРАВЛЕНО: берём predictor из аргумента или из _predictor_ref (non-module)
        pred = predictor if predictor is not None else getattr(self, '_predictor_ref', None)
        
        if pred is not None:
            # Прогоняем через predictor: [prev_hidden | context] → predicted_next
            if hidden_seed.dim() == 1:
                hidden_seed = hidden_seed.unsqueeze(0)
            if context_seed.dim() == 1:
                context_seed = context_seed.unsqueeze(0)
            
            # Защита размерностей
            if context_seed.shape[-1] != hidden_seed.shape[-1]:
                min_dim = min(context_seed.shape[-1], hidden_seed.shape[-1])
                # Паддим или обрезаем context до hidden_dim
                if context_seed.shape[-1] < hidden_seed.shape[-1]:
                    repeat_f = hidden_seed.shape[-1] // context_seed.shape[-1] + 1
                    context_seed = context_seed.repeat(1, repeat_f)[:, :hidden_seed.shape[-1]]
                else:
                    context_seed = context_seed[:, :hidden_seed.shape[-1]]
            
            if context_seed.shape[0] != hidden_seed.shape[0]:
                min_b = min(context_seed.shape[0], hidden_seed.shape[0])
                hidden_seed = hidden_seed[:min_b]
                context_seed = context_seed[:min_b]
            
            predictor_input = torch.cat([hidden_seed, context_seed], dim=-1)
            predictor_input = torch.clamp(predictor_input, -5.0, 5.0)
            
            with torch.no_grad():
                dream_prediction = pred(predictor_input.detach())
            
            # Добавляем diversity через dream_projector
            dream_output = dream_prediction + 0.1 * self.dream_projector(dream_prediction.detach())
        else:
            # Нет predictor — просто пропускаем через dream_projector
            dream_output = self.dream_projector(hidden_seed)
        
        return dream_output
    
    def compute_replay_loss(self, dream_output: torch.Tensor, 
                           stored_hidden: torch.Tensor) -> torch.Tensor:
        """
        Consistency Loss: насколько dream совпадает с сохранённым опытом.
        
        Высокий loss → модель "забыла" этот паттерн → нужно обновление
        Низкий loss → паттерн хорошо консолидирован
        
        Args:
            dream_output: предсказанный dream [B, D]
            stored_hidden: сохранённый hidden state [B, D]
            
        Returns:
            consistency_loss: скалярный тензор с градиентами
        """
        # MSE на dream_projector весах (градиенты текут через dream_projector)
        if dream_output.dim() == 1:
            dream_output = dream_output.unsqueeze(0)
        if stored_hidden.dim() == 1:
            stored_hidden = stored_hidden.unsqueeze(0)
        
        # Match batch size
        if dream_output.shape[0] != stored_hidden.shape[0]:
            min_b = min(dream_output.shape[0], stored_hidden.shape[0])
            dream_output = dream_output[:min_b]
            stored_hidden = stored_hidden[:min_b]
        
        # MSE loss — градиенты текут через dream_output к dream_projector
        consistency_loss = F.mse_loss(dream_output, stored_hidden.detach())
        
        # Cosine loss — направление важно для семантической консолидации
        cos_sim = F.cosine_similarity(dream_output, stored_hidden.detach(), dim=-1).mean()
        direction_loss = 1.0 - cos_sim
        
        # Комбинированный loss: MSE (магнитуда) + cosine (направление)
        total_loss = 0.6 * consistency_loss + 0.4 * direction_loss
        
        return total_loss
    
    def should_replay(self, step_count: int) -> bool:
        """Определяет, нужно ли делать replay на этом шаге."""
        if self._replay_count < 4:
            return False  # слишком мало опыта
        return step_count % self.replay_frequency == 0
    
    def compute_dream_surprise(self, dream_output: torch.Tensor,
                               stored_hidden: torch.Tensor) -> float:
        """
        Вычисляет "dream surprise" — насколько dream отличается от сохранённого.
        Высокий surprise → паттерн "забыт" → нужен reconsolidation.
        
        Возвращает float для логирования и модуляции.
        """
        with torch.no_grad():
            if dream_output.dim() == 1:
                dream_output = dream_output.unsqueeze(0)
            if stored_hidden.dim() == 1:
                stored_hidden = stored_hidden.unsqueeze(0)
            
            mse = F.mse_loss(dream_output, stored_hidden).item()
            cos_sim = F.cosine_similarity(dream_output, stored_hidden, dim=-1).mean().item()
            surprise = 0.35 * mse + 0.65 * (1.0 - cos_sim) * 0.5
            return max(0.0, min(1.0, surprise))
    
    def update_quality_ema(self, dream_surprise: float):
        """Обновляет EMA качества dreams."""
        # Низкий surprise = хороший dream (консолидированный)
        quality = 1.0 - dream_surprise
        self.dream_quality_ema.mul_(0.95).add_(quality * 0.05)
    
    def get_replay_stats(self) -> Dict[str, Any]:
        """Возвращает статистику для логирования."""
        avg_loss = (sum(list(self._replay_loss_history)[-50:]) / 
                    max(1, min(50, len(self._replay_loss_history))))
        avg_surprise = (sum(list(self._dream_surprise_history)[-50:]) / 
                       max(1, min(50, len(self._dream_surprise_history))))
        avg_consistency = (sum(list(self._consistency_history)[-50:]) / 
                          max(1, min(50, len(self._consistency_history))))
        
        return {
            'buffer_fill': self._replay_count,
            'buffer_capacity': self.buffer_size,
            'avg_replay_loss': avg_loss,
            'avg_dream_surprise': avg_surprise,
            'avg_consistency': avg_consistency,
            'dream_quality_ema': self.dream_quality_ema.item(),
            'consolidation_score': self.replay_consolidation_score.item(),
            'step_count': self._step_count,
        }
    
    def step(self):
        """Инкрементирует счётчик шагов."""
        self._step_count += 1
    
    def reset(self):
        """Сброс при новом разговоре."""
        self._replay_hidden.zero_()
        self._replay_context.zero_()
        self._replay_age.zero_()
        self._replay_active.zero_()
        self._replay_write_idx = 0
        self._replay_count = 0
        self._step_count = 0


# ===================================================================
# ДИНАМИЧНАЯ ПСИХИКА v9.0 с НЕЙРОКОНТРОЛЛЕРОМ
# ===================================================================
class DynamicPsycheCoreV6(nn.Module):
    """
    🔥 v9.0.1: Переопределён __setattr__ для предотвращения shared tensors.
    
    Атрибуты из _NON_PERSISTENT_REFS хранятся как обычные Python-ссылки
    (в __dict__, НЕ в _modules), поэтому они:
    - Доступны через self._hebb_layers и т.д.
    - НЕ появляются в state_dict / named_modules / named_parameters
    - НЕ вызывают RuntimeError shared tensors при save_pretrained
    """
    
    # 🔥 CRITICAL: эти имена атрибутов НЕ регистрируются как nn.Module подмодули
    # Это ссылки на модули, которые уже зарегистрированы на верхнем уровне ThaliaModel
    _NON_PERSISTENT_REFS = frozenset({
        '_reward_composer',
        '_curiosity_system',
        '_experience_exchange',
        '_hebb_layers',
        '_centroid_memory',
        '_consolidation_bridge',
    })
    
    def __setattr__(self, name, value):
        # 🔥 Перехватываем присвоение "теневых" атрибутов и храним их
        # как обычные Python-атрибуты, минуя nn.Module.__setattr__
        if name in DynamicPsycheCoreV6._NON_PERSISTENT_REFS:
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # === ИМЕНА ===
        self.trait_names = getattr(config, 'trait_names', [
            "curiosity", "depth", "empathy", "confidence", "rigidity",
            "creativity", "reflection", "ethics", "persistence",
            "arrogance", "order"
        ])
        self.drive_names = getattr(config, 'drive_names', [
            "novelty", "fatigue", "meaning", "competence", "identity", "social", "share"
        ])
        
        self.num_traits = len(self.trait_names)
        self.num_drives = len(self.drive_names)
        
        self.trait_name_to_idx = {name: i for i, name in enumerate(self.trait_names)}
        self.drive_name_to_idx = {name: i for i, name in enumerate(self.drive_names)}
        
        # === СОСТОЯНИЕ ===
        self.trait_raw = nn.Parameter(torch.zeros(self.num_traits))
        self.trait_momentum = nn.Parameter(torch.zeros(self.num_traits))
        self.drive_values = nn.Parameter(torch.ones(self.num_drives) * 0.5)
        
        # === УСИЛЕННЫЕ ПОДСИСТЕМЫ ===
        self.dynamics = DynamicCoefficientsV6(
            self.num_traits, 
            self.num_drives, 
            drive_names=self.drive_names
        )
        
        self.mood = MoodSystem(self.num_traits)
        self.goal_system = GoalSystem(self.num_traits)
        self.action_weights = EnhancedActionWeights(self.num_traits)
        
        # =============================================
        # НЕЙРОКОНТРОЛЛЕР v9.8 с ПОЛНЫМ PPO
        # =============================================
        controller_input_size = self.num_traits + self.num_drives + 1
        controller_output_size = 10
        controller_hidden = getattr(config, 'controller_hidden_dim', 32)
        
        self.controller = ImprovedPsycheController(
            controller_input_size, 
            controller_output_size,
            hidden_dim=controller_hidden
        )
        
        # 🔥 ОПТИМИЗАТОР (будет создан при первом использовании)
        self.controller_optimizer = None
        self._optimizers_initialized = False
        
        # 🔥 ГИПЕРПАРАМЕТРЫ PPO (ОБЫЧНЫЕ АТРИБУТЫ, НЕ БУФЕРЫ!)
        self.controller_lr = getattr(config, 'controller_lr', 3e-4)
        self.controller_clip_epsilon = getattr(config, 'controller_clip_epsilon', 0.2)
        self.controller_gamma = getattr(config, 'controller_gamma', 0.99)
        self.controller_lambda = getattr(config, 'controller_lambda', 0.95)
        self.controller_value_coef = 0.5  # 🔥 ДОБАВИТЬ
        self.controller_entropy_coef = 0.01  # 🔥 ДОБАВИТЬ
        
        # Состояния PPO (буферы)
        self.register_buffer('controller_reward_baseline', torch.tensor(0.0))
        self.register_buffer('controller_loss_history', torch.zeros(100))
        self.register_buffer('controller_reward_history', torch.zeros(100))
        self.register_buffer('controller_history_idx', torch.tensor(0))
        self.register_buffer('_prev_controller_log_prob', torch.tensor(0.0))
        self.register_buffer('_prev_controller_state', torch.zeros(controller_input_size))
        self.register_buffer('_prev_controller_action', torch.zeros(controller_output_size))
        self.register_buffer('_prev_controller_reward', torch.tensor(0.0))

        logger.info(f"🧠 Нейроконтроллер с PPO инициализирован (lr={self.controller_lr})")
        
        # === ЦЕЛЕВЫЕ ДИАПАЗОНЫ ===
        self.register_buffer("_trait_target_min", torch.tensor([
            0.3, 0.4, 0.3, 0.3, 0.2, 0.3, 0.4, 0.3, 0.3, 0.2, 0.3
        ]))
        self.register_buffer("_trait_target_max", torch.tensor([
            0.8, 0.9, 0.8, 0.8, 0.7, 0.8, 0.9, 0.8, 0.8, 0.6, 0.7
        ]))
        self.register_buffer("_drive_target_min", torch.tensor([
            0.2, 0.1, 0.2, 0.3, 0.2, 0.2, 0.1
        ]))
        self.register_buffer("_drive_target_max", torch.tensor([
            0.8, 0.7, 0.8, 0.9, 0.7, 0.8, 0.6
        ]))
        
        # === УЛУЧШЕННЫЕ ОППОЗИЦИОННЫЕ ВЕСА ===
        self.opposition_weights = nn.Parameter(self._init_enhanced_opposition_weights())
        
        # === СЧЁТЧИКИ ===
        self.register_buffer("experiences_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_ticks", torch.tensor(0, dtype=torch.long))
        
        # === ДИНАМИЧЕСКИЕ ПАРАМЕТРЫ ===
        self.register_buffer("_radicalization", torch.tensor(1.0))
        self.register_buffer("_learning_rate_factor", torch.tensor(1.0))
        
        # === СТОХАСТИЧЕСКИЙ РЕЗОНАНС ===
        self.resonance_frequency = nn.Parameter(torch.tensor(0.015))
        self.resonance_amplitude = nn.Parameter(torch.tensor(0.0008))
        
        # === RL ПАРАМЕТРЫ ===
        self.register_buffer("temperature", torch.tensor(1.0))
        self.register_buffer("last_reward", torch.tensor(0.0))
        self.register_buffer("reward_history", torch.zeros(100))
        self.register_buffer("reward_idx", torch.tensor(0))
 
        # ===========================================================
        # 🔥 ДОБАВЛЯЕМ LayerNorm 
        # ===========================================================
        self._influence_gate_logit = nn.Parameter(torch.tensor(-3.0))
        self._influence_layer_norm = nn.LayerNorm(config.n_embd)
 
        # ===========================================================
        # 🔥 ВЛИЯНИЕ НА HIDDEN STATES (ДИНАМИЧЕСКИЙ ВЕС, БЕЗ ГРАДИЕНТОВ)
        # ===========================================================
        num_inputs = self.num_traits + self.num_drives
        self.input_norm = nn.LayerNorm(num_inputs)
        self.psyche_to_hidden = nn.Linear(num_inputs, config.n_embd, bias=False)
        
        # 🔥 ДИНАМИЧЕСКИЙ ВЕС ВЛИЯНИЯ (буферы)
        self.register_buffer("psyche_influence_dynamic", torch.tensor(0.25))
        self.register_buffer("psyche_influence_target", torch.tensor(0.25))
        self.register_buffer("psyche_influence_velocity", torch.tensor(0.0))
        self.register_buffer("psyche_influence_inertia", torch.tensor(0.95))
        self.register_buffer("psyche_influence_max", torch.tensor(0.45))
        self.register_buffer("psyche_influence_min", torch.tensor(0.10))
        
        # === ДОПОЛНИТЕЛЬНЫЕ РЕГИСТРЫ ===
        self.register_buffer("_last_opposition_forces", torch.zeros(self.num_traits))
        self.register_buffer("_stability_counter", torch.tensor(0))
        self.register_buffer("_extreme_correction_counter", torch.tensor(0))
        
        # Регистрация буферов для repulsion loss
        self.register_buffer('_repulsion_loss_buffer', torch.tensor(0.0))
        self._current_repulsion_loss = None
 
        # === ФЛАГ ДЛЯ УПРАВЛЕНИЯ PPO ===
        self.ppo_enabled = getattr(config, 'ppo_enabled', True)
        
        # Буферы для истории эмбеддингов
        self.register_buffer("psyche_embed_history", torch.zeros(config.n_embd))
        self.register_buffer("embed_change_history", torch.zeros(10))
        self.register_buffer("embed_history_idx", torch.tensor(0))
        
        max_seq_len = getattr(config, "n_positions", 2048)
        decay = torch.linspace(1.0, 0.4, max_seq_len)
        self.register_buffer("decay_template", decay)
 
        logger.info(f"🧠 Динамичная психика v9.0 с полным PPO: {self.num_traits} черт, {self.num_drives} драйвов")

        # 🆕 RewardComposer — мультиточечная система вознаграждений
        # 🔥 __setattr__ override перехватывает эти имена и хранит в __dict__,
        # а не в _modules — предотвращает shared tensors в state_dict
        self._reward_composer = None
        
        # 🆕 Ссылки на внешние подсистемы (передаются через connect_subsystems)
        # 🔥 Аналогично — __setattr__ override обходит nn.Module.__setattr__
        self._curiosity_system = None
        self._experience_exchange = None
        self._hebb_layers = None
        self._centroid_memory = None
        self._consolidation_bridge = None
    
    def _ensure_optimizers(self, device):
        """Создание оптимизатора контроллера"""
        if self._optimizers_initialized:
            return
        
        self.controller_optimizer = torch.optim.AdamW(
            self.controller.parameters(),
            lr=self.controller_lr,
            weight_decay=0.01
        )
        
        self._optimizers_initialized = True
        logger.info(f"✅ Оптимизатор контроллера создан на {device} (lr={self.controller_lr})")
    
    def _ensure_optimizer_state_device(self, device):
        """
        🔥 ГАРАНТИРУЕТ, что все состояния оптимизатора на правильном устройстве
        """
        if not hasattr(self, 'controller_optimizer') or self.controller_optimizer is None:
            return
        
        optimizer = self.controller_optimizer
        
        # Перемещаем состояния оптимизатора
        for param_group in optimizer.param_groups:
            for param in param_group['params']:
                if param is None:
                    continue
                
                if param.device != device:
                    param.data = param.data.to(device)
                    if param.grad is not None:
                        param.grad.data = param.grad.data.to(device)
                
                # Перемещаем состояния оптимизатора
                if param in optimizer.state:
                    state = optimizer.state[param]
                    for key, value in list(state.items()):
                        if isinstance(value, torch.Tensor) and value.device != device:
                            state[key] = value.to(device)
    
    def get_memory_control_signals(self) -> Dict[str, float]:
        """🔥 ОПТИМИЗИРОВАННАЯ - все 10 сигналов для управления памятью"""
        device = next(self.parameters()).device
       
        with torch.no_grad():
            trait_values = self.get_trait_values().to(device)
            drive_values = self.get_drive_values().to(device)
            mood_state = self.mood.mood_state.to(device).unsqueeze(0) if self.mood.mood_state.dim() == 0 else self.mood.mood_state.to(device)
           
            state = torch.cat([trait_values, drive_values, mood_state]).detach()
           
            raw_output, log_prob = self.controller(
                state,
                deterministic=not self.training,
                mood=mood_state
            )
           
            if log_prob is not None:
                self._prev_controller_log_prob.data.copy_(log_prob.detach().clone())
            
            # 🔥 ОПТИМИЗИРОВАНО: один проход по numpy для всех сигналов
            raw_np = raw_output.detach().cpu().numpy()
            mood_val = float(mood_state.mean().item())
            
            decoded = {
                "curiosity_threshold": float(0.05 + (1 / (1 + np.exp(-raw_np[0]))) * 0.35),
                "recall_threshold_mod": float(0.5 + (1 / (1 + np.exp(-raw_np[1]))) * 1.0),
                "write_intensity": float(0.5 + np.log1p(np.exp(raw_np[2])) * 2.0),
                "noise_mod": float(0.8 + np.log1p(np.exp(raw_np[3])) * 1.0),
                "negative_sensitivity": float(0.5 + (1 / (1 + np.exp(-raw_np[4]))) * 1.0),
                "exploration_bonus": float(np.log1p(np.exp(raw_np[5])) * 0.4),
                "learning_rate_mult": float(0.7 + (1 / (1 + np.exp(-raw_np[6]))) * 0.8),
               
                "hebb_write_gate": float(1 / (1 + np.exp(-raw_np[7]))),
                "hebb_lr_mult": float(0.3 + np.log1p(np.exp(raw_np[8])) * 0.7),
                # 🔥 ИСПРАВЛЕНО: raw_np[9] использовался для stability_factor И
                # attention_temperature — разные сигналы! Теперь stability_factor = [9],
                # attention_temperature вычисляется на основе hebb_lr_mult
                "stability_factor": float((1 / (1 + np.exp(-raw_np[9]))) * 0.5),
               
                "attention_temperature": float(1.5 + np.log1p(np.exp(raw_np[8])) * 2.5),
                "mood_influence": mood_val,
            }
           
            decoded["creativity_level"] = float(trait_values[5] if len(trait_values) > 5 else 0.5)
            decoded["curiosity_level"] = float(trait_values[0] if len(trait_values) > 0 else 0.5)
           
            return decoded
    
    # ===================================================================
    #  update_controller
    # ===================================================================
    def update_controller(self, reward: float, done: bool = False):
        """Обновление контроллера с проверкой обучаемости
        
        🔥 v17.0: УБРАНА проверка `not self.training`!
        Раньше PPO обновление блокировалось в eval-режиме, что замораживало
        контроллер → write_gate/write_intensity/stability_factor становились
        статичными → мысли не записывались в автономном режиме.
        
        Теперь контроллер обновляется ВСЕГДА (если reward значимый и параметры
        обучаемы). Для PPO обновления градиенты включаются локально через
        torch.enable_grad(), чтобы не нарушать основной no_grad контекст.
        """
        if isinstance(reward, torch.Tensor):
            reward = reward.item()
        
        # 🔥 v17.0: УБРАНО `or not self.training` — контроллер ДОЛЖЕН
        # обновляться даже в eval-режиме, иначе автономная память мертва.
        # Проверяем только на нулевой reward.
        if abs(reward) < 0.001:
            return
        
        # 🔥 ПРОВЕРКА: есть ли обучаемые параметры в контроллере
        has_trainable_params = any(p.requires_grad for p in self.controller.parameters())
        if not has_trainable_params:
            return
        
        device = next(self.controller.parameters()).device
        self._ensure_optimizers(device)  
        
        current_state = torch.cat([
            self.get_trait_values().to(device), 
            self.get_drive_values().to(device), 
            self.mood.mood_state.to(device).view(1)
        ]).to(device)
        
        self._prev_controller_state.data.copy_(current_state.detach().clone())
        
        state = self._prev_controller_state.to(device).clone()
        action_raw = self.controller.last_action_raw.to(device).clone()
        old_log_prob = self.controller.last_log_prob.to(device).clone()
        
        with torch.no_grad():
            current_value = self.controller.get_value(state.unsqueeze(0)).squeeze()
            
            if not done:
                next_state = torch.cat([
                    self.get_trait_values().to(device), 
                    self.get_drive_values().to(device), 
                    self.mood.mood_state.to(device).view(1)
                ]).to(device)
                next_value = self.controller.get_value(next_state.unsqueeze(0)).squeeze()
            else:
                next_state = torch.zeros_like(state)
                next_value = torch.tensor(0.0, device=device)
        
        self.controller.add_to_batch_buffer(
            state=state,
            action_raw=action_raw,
            old_log_prob=old_log_prob,
            reward=reward,
            next_state=next_state,
            done=done,
            value=current_value
        )
        
        # 🔥 v17.0: PPO обновление с включёнными градиентами.
        # В eval-режиме torch.no_grad() активен глобально, но PPO НУЖДАЕТСЯ
        # в градиентах для backward(). Поэтому включаем их локально.
        if self.controller.should_update():
            with torch.enable_grad():
                self._perform_ppo_update()
    
    def _perform_ppo_update(self):
        """
        🔥 PPO UPDATE - ИСПРАВЛЕННАЯ ВЕРСИЯ с проверкой обучаемости параметров
        """
        device = next(self.controller.parameters()).device
        
        # ===========================================================
        # 🔥 КРИТИЧЕСКАЯ ПРОВЕРКА: синхронизация оптимизатора
        # ===========================================================
        if hasattr(self, 'controller_optimizer') and self.controller_optimizer is not None:
            # Проверяем и синхронизируем состояния оптимизатора
            need_sync = False
            for param_group in self.controller_optimizer.param_groups:
                for p in param_group['params']:
                    if p in self.controller_optimizer.state:
                        for k, v in self.controller_optimizer.state[p].items():
                            if isinstance(v, torch.Tensor) and v.device != device:
                                need_sync = True
                                break
                    if need_sync:
                        break
                if need_sync:
                    break
            
            if need_sync:
                logger.debug(f"🔄 Синхронизация оптимизатора контроллера на {device}")
                # Сохраняем состояние
                old_state = self.controller_optimizer.state_dict()
                # Пересоздаём оптимизатор
                self.controller_optimizer = torch.optim.AdamW(
                    self.controller.parameters(),
                    lr=self.controller_lr,  # ← используем self.controller_lr
                    weight_decay=0.01
                )
                # Восстанавливаем состояние
                self.controller_optimizer.load_state_dict(old_state)
                # Перемещаем все тензоры в состояниях на правильное устройство
                for param_group in self.controller_optimizer.param_groups:
                    for p in param_group['params']:
                        if p in self.controller_optimizer.state:
                            for k, v in self.controller_optimizer.state[p].items():
                                if isinstance(v, torch.Tensor) and v.device != device:
                                    self.controller_optimizer.state[p][k] = v.to(device)
        
        # 🔥 КРИТИЧЕСКАЯ ПРОВЕРКА: есть ли обучаемые параметры в контроллере?
        has_trainable_params = any(p.requires_grad for p in self.controller.parameters())
        
        if not has_trainable_params:
            # Все параметры контроллера заморожены — пропускаем PPO update
            if self.total_ticks.item() % 100 == 0:
                logger.debug("⏭️ PPO update пропущен: все параметры контроллера заморожены")
            self.controller.clear_batch_buffer()
            return
        
        # Убеждаемся, что оптимизатор существует
        if not self._optimizers_initialized:
            self._ensure_optimizers(device)
        
        # Получаем батч
        states, action_raws, old_log_probs, rewards, next_states, dones, _ = \
            self.controller.get_minibatch()
        
        if len(states) == 0:
            return
        
        # Перемещаем всё на device
        states = states.to(device)
        action_raws = action_raws.to(device)
        old_log_probs = old_log_probs.to(device)
        rewards = rewards.to(device)
        next_states = next_states.to(device)
        dones = dones.to(device)
        
        # ===========================================================
        # 🔥 ВЫЧИСЛЕНИЕ ADVANTAGES И TD TARGETS
        # ===========================================================
        with torch.no_grad():
            current_values = self.controller.get_value(states).squeeze(-1)
            next_values = self.controller.get_value(next_states).squeeze(-1)
            
            td_targets = rewards + self.controller_gamma * next_values * (1.0 - dones.float())
            td_targets = torch.clamp(td_targets, -10.0, 10.0)
            
            advantages = torch.zeros_like(td_targets)
            last_gae = 0.0
            
            for t in reversed(range(len(td_targets))):
                delta = td_targets[t] - current_values[t]
                advantages[t] = last_gae = delta + self.controller_gamma * self.controller_lambda * (1.0 - dones[t].float()) * last_gae
            
            if len(advantages) > 1:
                adv_mean = advantages.mean()
                adv_std = advantages.std() + 1e-8
                advantages = (advantages - adv_mean) / adv_std
                advantages = torch.clamp(advantages, -5.0, 5.0)
        
        advantages = advantages.detach()
        td_targets = td_targets.detach()
        
        # ===========================================================
        # 🔥 PPO K-EPOCHS
        # ===========================================================
        k_epochs = 3
        
        for epoch in range(k_epochs):
            self.controller_optimizer.zero_grad()
            
            # Вычисляем текущие value
            current_values = self.controller.get_value(states).squeeze(-1)
            value_loss = F.mse_loss(current_values, td_targets)
            value_loss = torch.clamp(value_loss, 0.0, 100.0)
            
            # Вычисляем текущие log probabilities
            new_log_probs = self.controller.compute_log_prob_current(states, action_raws)
            new_log_probs = torch.nan_to_num(new_log_probs, nan=-10.0, posinf=10.0, neginf=-10.0)
            old_log_probs_clamped = torch.clamp(old_log_probs, -20.0, 20.0)
            
            # Вычисляем ratio
            log_ratio = new_log_probs - old_log_probs_clamped
            log_ratio = torch.clamp(log_ratio, -5.0, 5.0)
            ratio = torch.exp(log_ratio)
            ratio = torch.clamp(ratio, 0.0, 20.0)
            
            # PPO clipped objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.controller_clip_epsilon, 
                                1.0 + self.controller_clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Entropy bonus
            current_dist = self.controller.get_current_distribution(states)
            entropy = current_dist.entropy().mean()
            entropy = torch.clamp(entropy, 0.0, 10.0)
            
            # Total loss
            total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            total_loss = torch.clamp(total_loss, -100.0, 100.0)
            
            # 🔥 КРИТИЧЕСКАЯ ПРОВЕРКА: есть ли градиентная связь?
            if total_loss.requires_grad and has_trainable_params:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.controller.parameters(), 1.0)
                self.controller_optimizer.step()
            else:
                # Нет градиентной связи — пропускаем шаг
                if epoch == 0 and self.total_ticks.item() % 100 == 0:
                    logger.debug(f"⏭️ PPO step {epoch} пропущен: loss.requires_grad={total_loss.requires_grad}")
                break
        
        # Очищаем буфер
        self.controller.clear_batch_buffer()
        
        # Обновляем baseline
        with torch.no_grad():
            self.controller_reward_baseline = 0.99 * self.controller_reward_baseline + 0.01 * rewards.mean()
        
    def get_controller_report(self) -> Dict:
        """Отчет о состоянии контроллера"""
        
        # ===========================================================
        # 🔥 ИСПРАВЛЕНИЕ: безопасное преобразование в float
        # ===========================================================
        def to_float(x):
            if isinstance(x, torch.Tensor):
                return x.item()
            return float(x)
        
        report = {
            "loss_history": {
                "mean": float(self.controller_loss_history.mean().item()),
                "std": float(self.controller_loss_history.std().item()),
                "min": float(self.controller_loss_history.min().item()),
                "max": float(self.controller_loss_history.max().item()),
                "recent": [float(x) for x in self.controller_loss_history[-10:]]
            },
            "reward_history": {
                "mean": float(self.controller_reward_history.mean().item()),
                "std": float(self.controller_reward_history.std().item()),
                "min": float(self.controller_reward_history.min().item()),
                "max": float(self.controller_reward_history.max().item()),
                "recent": [float(x) for x in self.controller_reward_history[-10:]]
            },
            "baseline": float(self.controller_reward_baseline.item()),
            "exploration_rate": float(self.controller.exploration_rate.item()),
            "training_steps": int(self.controller.training_steps.item()),
            "experience_buffer_size": len(self.controller.batch_buffer),
            "value_net_stats": {
                "weight_mean": float(self.controller.value_net[0].weight.mean().item()),
                "weight_std": float(self.controller.value_net[0].weight.std().item()),
                "bias_mean": float(self.controller.value_net[0].bias.mean().item()),
            },
            "ppo_params": {
                # 🔥 ИСПРАВЛЕНИЕ: эти атрибуты теперь float или буферы
                "gamma": to_float(self.controller_gamma),
                "lambda": to_float(self.controller_lambda),
                "clip_epsilon": to_float(self.controller_clip_epsilon),
                "value_coef": to_float(self.controller_value_coef),
                "entropy_coef": to_float(self.controller_entropy_coef)
            }
        }
        
        if self.training:
            controller_norm = 0.0
            
            for p in self.controller.parameters():
                if p.grad is not None:
                    controller_norm += p.grad.data.norm(2).item() ** 2
            
            report["gradient_norms"] = {
                "controller": controller_norm ** 0.5 if controller_norm > 0 else 0.0
            }
        
        return report
    
    def calculate_intrinsic_reward(self, prev_drives: torch.Tensor, 
                                  current_drives: torch.Tensor, 
                                  user_feedback: float = 0.0,
                                  memory_surprise: float = 0.0) -> float:
        """🔥 ОПТИМИЗИРОВАННАЯ контрастная награда"""
        with torch.no_grad():
            if torch.isnan(current_drives).any() or torch.isinf(current_drives).any():
                return 0.0
            
            safe_prev = torch.clamp(prev_drives, 0.0, 1.0)
            safe_current = torch.clamp(current_drives, 0.0, 1.0)
            
            # 🔥 ОПТИМИЗИРОВАНО: векторизованные вычисления
            drive_delta = torch.mean(torch.abs(safe_prev - safe_current)).item()
            movement_bonus = drive_delta * 3.0
            
            target_min = self._drive_target_min.to(current_drives.device)
            target_max = self._drive_target_max.to(current_drives.device)
            
            dist_to_target = torch.zeros_like(safe_current)
            below = safe_current < target_min
            above = safe_current > target_max
            dist_to_target[below] = target_min[below] - safe_current[below]
            dist_to_target[above] = safe_current[above] - target_max[above]
            
            target_distance = dist_to_target.mean().item()
            target_bonus = -target_distance * 2.0
            
            # 🔥 ОПТИМИЗИРОВАНО: векторизованный расчет штрафа
            extreme_penalty = torch.zeros(1, device=safe_current.device)
            
            low_mask = safe_current < 0.15
            high_mask = safe_current > 0.85
            mid_mask = (safe_current >= 0.3) & (safe_current <= 0.7)
            
            if low_mask.any():
                extreme_penalty += ((0.15 - safe_current[low_mask]) * 5.0).sum()
            if high_mask.any():
                extreme_penalty += ((safe_current[high_mask] - 0.85) * 5.0).sum()
            if mid_mask.any():
                extreme_penalty -= 0.1 * mid_mask.sum().float()
            
            extreme_penalty_val = extreme_penalty.item()
            
            external_bonus = user_feedback * 2.0 + memory_surprise * 2.0
            randomness = torch.randn(1).item() * 0.1
            
            # ИСПРАВЛЕНИЕ: правильный знак для штрафа
            total_reward = (
                movement_bonus * 0.2 +
                target_bonus * 0.3 -
                extreme_penalty_val * 0.3 +  # МИНУС, а не +(-...)
                external_bonus * 0.2 +
                randomness
            )
            
            return max(-2.0, min(2.0, total_reward))
    
    def tick(self, training: bool = False):
        self.total_ticks.add_(1)
        device = self.trait_raw.device
        exp_count = self.experiences_count.item()
        
        with torch.set_grad_enabled(training):
            self._core_tick_logic(device, exp_count)
        
        # ===========================================================
        # 🔥 ИСПРАВЛЕНИЕ: Вычисление repulsion loss ПРИ ОБУЧЕНИИ
        # ===========================================================
        if training:
            try:
                rep_loss = self.compute_repulsion_loss()
                
                if rep_loss is not None:
                    self._repulsion_loss_buffer.data.copy_(rep_loss.detach())
                    self._current_repulsion_loss = rep_loss
                    
                    if self.total_ticks.item() % 200 == 0:
                        logger.debug(f"🔄 Repulsion loss: {rep_loss.item():.6f}")
                    
            except Exception as e:
                logger.debug(f"⚠ Ошибка вычисления repulsion loss: {e}")
                self._current_repulsion_loss = None
        
        # ===========================================================
        # 🔥 ДИНАМИЧЕСКАЯ РЕГУЛИРОВКА СИЛЫ ВЛИЯНИЯ
        # ===========================================================
        with torch.no_grad():
            stability = getattr(self.dynamics, '_system_stability', torch.tensor(0.5)).item()
            entropy = getattr(self.dynamics, '_system_entropy', torch.tensor(0.5)).item()
            mood_abs = abs(self.mood.mood_state.item())
            
            target = 0.25
            
            if stability < 0.3:
                target -= 0.08
            elif stability > 0.7:
                target += 0.05
            
            if entropy > 0.7:
                target -= 0.06
            elif entropy < 0.3:
                target += 0.04
            
            target += mood_abs * 0.03
            
            # 🔥 ИСПРАВЛЕНО: убраны hasattr-проверки для буферов, которые
            # ВСЕГДА создаются в __init__ (psyche_influence_min/max/target/dynamic/velocity/inertia).
            # Строки 1527-1533 — мёртвый код, register_buffer в __init__ уже создал все буферы.
            target = max(self.psyche_influence_min.item(), 
                        min(self.psyche_influence_max.item(), target))
            
            # 🔥 ИСПРАВЛЕНО: используем .data.copy_() вместо .data =
            # .data = заменяет тензор, разрывая связь с register_buffer
            new_target = self.psyche_influence_target * 0.95 + target * 0.05
            self.psyche_influence_target.data.copy_(new_target)
            
            acceleration = (self.psyche_influence_target - self.psyche_influence_dynamic) * 0.1
            # 🔥 ИСПРАВЛЕНО: используем .data.copy_() вместо .data =
            new_velocity = self.psyche_influence_velocity * self.psyche_influence_inertia + acceleration
            self.psyche_influence_velocity.data.copy_(new_velocity)
            self.psyche_influence_dynamic.data += self.psyche_influence_velocity
            self.psyche_influence_dynamic.data.clamp_(
                self.psyche_influence_min.item(), 
                self.psyche_influence_max.item()
            )
            
            if self.total_ticks.item() % 200 == 0:
                logger.info(f"🎛️ Динамическая сила влияния: target={self.psyche_influence_target.item():.3f}, "
                           f"current={self.psyche_influence_dynamic.item():.3f}, "
                           f"stability={stability:.2f}, entropy={entropy:.2f}, mood={mood_abs:.2f}")
        
        # ===========================================================
        # 🔥 PPO ОБНОВЛЕНИЕ ТОЛЬКО ВНУТРИ _core_tick_logic
        # ===========================================================
        # Удаляем дублирующее PPO обновление здесь, так как оно уже происходит
        # внутри _core_tick_logic через update_controller
        
        # 🔥 Кэшируем control signals для безопасного использования в get_detailed_report()
        signals = self.get_memory_control_signals() if hasattr(self, 'get_memory_control_signals') else {}
        self._cached_memory_controls = signals
        return signals
    
    def _core_tick_logic(self, device, exp_count):
        if torch.isnan(self.trait_raw).any() or torch.isinf(self.trait_raw).any():
            logger.warning("⚠ NaN/Inf в trait_raw, сбрасываю состояние психики")
            with torch.no_grad():
                self.trait_raw.data.zero_()
                self.trait_momentum.data.zero_()
                self.mood.mood_state.data.zero_()
                self.mood.mood_velocity.data.zero_()
                self.trait_raw.normal_(mean=0.0, std=0.15)
            return
        
        trait_values = self.get_trait_values().to(device)
        drive_values = self.get_drive_values().to(device)
        
        if torch.isnan(trait_values).any() or torch.isinf(trait_values).any():
            logger.warning("⚠ NaN/Inf в trait_values после вычисления, сбрасываю")
            with torch.no_grad():
                self.trait_raw.data.zero_()
                self.mood.mood_state.data.zero_()
                self.mood.mood_velocity.data.zero_()
            return
        
        self.dynamics.update_history(trait_values, drive_values)
        
        entropy = self.dynamics._system_entropy.item()
        stability = self.dynamics._system_stability.item()
        burnout_protection_active = self._apply_anti_burnout_protection(entropy, stability)
        
        target_center = (self._trait_target_min.to(device) + self._trait_target_max.to(device)) / 2
        self.goal_system.update_progress(trait_values, target_center)
        
        base_radical = 1.0 + exp_count / 25000
        entropy_factor = 1.0 - entropy * 0.3
        self._radicalization.data.copy_(
            torch.clamp(torch.tensor(base_radical * entropy_factor, device=device), 1.0, 3.0)
        )
        
        opposition_forces = self._compute_enhanced_opposition_forces(trait_values)
        tension_level = torch.abs(opposition_forces).mean().item()
        
        # 🆕 GoalSystem → MoodSystem: прогресс целей влияет на настроение
        goal_report = self.goal_system.get_goal_report()
        goal_progress_avg = 0.0
        if goal_report.get("progress"):
            goal_progress_avg = sum(goal_report["progress"].values()) / max(len(goal_report["progress"]), 1)

        # Передаём goal_progress в mood как experience_intensity
        # Высокий прогресс целей = позитивный опыт → настроение улучшается
        # Низкий прогресс = фрустрация → настроение ухудшается
        experience_intensity = goal_progress_avg

        self.mood.update(trait_values, tension_level, experience_intensity=experience_intensity)
        mood_mods = self.mood.get_modifiers()
        
        lr_factor = self._adjust_learning_rate_factor()
        
        plasticity = self.dynamics.compute_plasticity(
            trait_values, exp_count, mood_mods["plasticity_mult"] * lr_factor, drive_values
        )
        resistance = self.dynamics.compute_resistance(
            trait_values, self._trait_target_min, self._trait_target_max,
            mood_mods["resistance_mult"] * lr_factor, drive_values
        )
        
        if burnout_protection_active:
            noise_scale = 0.3
        else:
            noise_scale = 1.0
            
        noise = self._apply_enhanced_stochastic_resonance(trait_values, plasticity) * noise_scale
        noise = noise * mood_mods["noise_mult"]
        
        homeostasis_forces = self._compute_enhanced_homeostasis_forces(trait_values)
        
        drive_influence = torch.matmul(
            drive_values.unsqueeze(0),
            self.dynamics.drive_to_trait.to(device)
        ).squeeze(0) * 0.002
        
        goal_influence = self.goal_system.get_goal_influence(trait_values)
        
        total_force = (
            noise +
            opposition_forces +
            homeostasis_forces +
            drive_influence +
            goal_influence
        )
        
        effective_force = total_force * plasticity * (1.0 - resistance)
        
        if torch.isnan(effective_force).any() or torch.isinf(effective_force).any():
            effective_force = torch.zeros_like(effective_force)
        
        inertia = 0.92 - torch.mean(resistance).item() * 0.4
        new_momentum = self.trait_momentum.data * inertia + effective_force.detach()
        
        max_momentum = 0.045 * torch.mean(plasticity).item()
        new_momentum = torch.tanh(new_momentum / (max_momentum + 1e-6)) * max_momentum
        
        # 🔥 v16.0: ВСЕ inplace обновления trait_raw/trait_momentum через .detach()
        # чтобы не инкрементировать version counter тензоров в autograd graph.
        # Без .detach() effective_force (из графа) → new_momentum в графе →
        # .add_() инкрементит version → backward падает с CUDA version mismatch.
        self.trait_momentum.data.copy_(new_momentum.detach())
        
        self.trait_raw.data.add_(new_momentum.detach())
        self.trait_raw.data.copy_(torch.tanh(self.trait_raw.data / 3.0) * 3.0)
        
        if self.total_ticks.item() % 100 == 0:
            trait_values = self.get_trait_values()
            if "curiosity" in self.trait_name_to_idx and "creativity" in self.trait_name_to_idx:
                c1 = trait_values[self.trait_name_to_idx["curiosity"]]
                c2 = trait_values[self.trait_name_to_idx["creativity"]]
                diff = abs(c1 - c2)
                if diff > 0.2:
                    correction = (c2 - c1).detach() * 0.01
                    self.trait_raw.data[self.trait_name_to_idx["curiosity"]] += correction.item() * 0.3
        
        trait_values_for_correction = self.get_trait_values().detach()
        for i in range(self.num_traits):
            value = trait_values_for_correction[i].item()
            if value > 0.85 or value < 0.15:
                correction = (0.5 - value) * 0.05
                self.trait_raw.data[i] = self.trait_raw.data[i] + correction
        
        self._apply_extreme_correction(trait_values)
        
        prev_drives = self.get_drive_values().detach().clone()
        
        drive_dynamics = self.dynamics.compute_drive_dynamics(drive_values.detach(), trait_values.detach())
        # 🔥 v16.0: .detach() на net_change — не инкрементируем version counter
        # drive_values — nn.Parameter, в autograd graph через get_drive_values().
        self.drive_values.data.add_(drive_dynamics["net_change"].detach())
        self.drive_values.data.copy_(torch.sigmoid((self.drive_values.data - 0.5) * 3.5))
        
        if not burnout_protection_active:
            noise_scale = 0.015 * (1.0 - stability)
            drive_noise = torch.randn_like(self.drive_values) * noise_scale
            self.drive_values.data.add_(drive_noise)
            
        self.drive_values.data.clamp_(0.05, 0.95)
        
        current_drives = self.get_drive_values().detach()
        intrinsic_reward = self.calculate_intrinsic_reward(prev_drives, current_drives)

        # 🆕 Комбинируем intrinsic_reward с RewardComposer (если доступен)
        reward = intrinsic_reward
        if hasattr(self, '_reward_composer') and self._reward_composer is not None:
            try:
                mood_val = self.safe_float(self.mood.mood_state, "mood_for_reward", 0.0) if hasattr(self, 'safe_float') else 0.0
                
                # 🆕 Передаём ВСЕ подсистемы, а не только mood/goal/coherence
                composed_reward = self._reward_composer.compose(
                    curiosity_system=self._curiosity_system,
                    experience_exchange=self._experience_exchange,
                    hebb_layers=self._hebb_layers,
                    centroid_memory=self._centroid_memory,
                    consolidation_bridge=self._consolidation_bridge,
                    loss_value=None,  # loss обновляется в forward, не в tick
                    thought_data=None,
                    mood_system=self.mood,
                    goal_system=self.goal_system,
                    trait_values=trait_values,
                    drive_values=drive_values,
                    mood_value=mood_val,
                    dynamics_system=self.dynamics,
                )[0]
                # Микс: 60% intrinsic + 40% composed
                reward = 0.6 * intrinsic_reward + 0.4 * composed_reward
                if not math.isfinite(reward):
                    reward = intrinsic_reward
            except Exception as e:
                logger.debug(f"⚠ RewardComposer compose error: {e}")
                reward = intrinsic_reward

        # Проверка: обновляем контроллер только если его параметры обучаемы
        if hasattr(self, 'controller') and self.controller is not None:
            has_trainable = any(p.requires_grad for p in self.controller.parameters())
            
            if has_trainable:
                self.update_controller(reward, done=False)
            elif self.total_ticks.item() % 200 == 0:
                logger.debug("⏭️ update_controller пропущен: параметры контроллера заморожены")
        
        self.apply_reinforcement(reward, learning_rate=0.006)
        
        # 🔥 FIX: сохраняем reward для двухуровневого логирования.
        # В fast path декодинга tick() вызывается на каждом токене,
        # но _process_mamba_writer недоступен. Если intrinsic_reward > T,
        # мы буферизуем снимок для отложенной записи.
        self._last_tick_reward = float(reward) if isinstance(reward, (int, float)) else float(reward.item()) if isinstance(reward, torch.Tensor) else 0.0
        
        with torch.no_grad():
            self.opposition_weights.data.clamp_(min=-2.5, max=2.5)
            
            for i in range(self.num_traits):
                for j in range(i+1, self.num_traits):
                    if abs(self.opposition_weights[i, j].item()) > 0.5:
                        avg = (self.opposition_weights[i, j] + self.opposition_weights[j, i]) / 2
                        self.opposition_weights[i, j] = avg
                        self.opposition_weights[j, i] = avg
            
            self.opposition_weights.data.fill_diagonal_(0.0)
            
            trait_change = torch.norm(new_momentum).item()
            if trait_change < 0.0005:
                self._stability_counter.add_(1)
                if self._stability_counter.item() > 30:
                    perturbation = torch.randn_like(self.trait_raw) * 0.02
                    self.trait_raw.data.add_(perturbation)
                    self._stability_counter.zero_()
            else:
                # ===========================================================
                # 🔥 БАГ 8: безопасное уменьшение счётчика (не ниже 0)
                # ===========================================================
                new_counter = max(0, self._stability_counter.item() - 2)
                self._stability_counter.fill_(new_counter)            

    def set_reward_composer(self, composer):
        """🆕 Подключает RewardComposer к психике"""
        # 🔥 __setattr__ override перехватывает _reward_composer
        self._reward_composer = composer
        logger.info("🎰 RewardComposer подключён к DynamicPsycheCoreV6")
    
    def connect_subsystems(
        self,
        curiosity_system=None,
        experience_exchange=None,
        hebb_layers=None,
        centroid_memory=None,
        consolidation_bridge=None,
    ):
        """🆕 Подключает внешние подсистемы для RewardComposer
        
        Вызывается из главной модели после инициализации всех модулей.
        Позволяет _core_tick_logic получить доступ к данным, которые
        живут вне personality_core.
        """
        # 🔥 __setattr__ override перехватывает эти имена и хранит
        # в __dict__, не в _modules — предотвращает shared tensors
        self._curiosity_system = curiosity_system
        self._experience_exchange = experience_exchange
        self._hebb_layers = hebb_layers
        self._centroid_memory = centroid_memory
        self._consolidation_bridge = consolidation_bridge
        logger.info(
            f"🔗 PersonalityCore подключён к подсистемам: "
            f"curiosity={'✓' if curiosity_system else '✗'}, "
            f"exchange={'✓' if experience_exchange else '✗'}, "
            f"hebb={'✓' if hebb_layers else '✗'}, "
            f"centroid={'✓' if centroid_memory else '✗'}, "
            f"bridge={'✓' if consolidation_bridge else '✗'}"
        )

    def _compute_enhanced_homeostasis_forces(self, trait_values: torch.Tensor) -> torch.Tensor:
        device = trait_values.device
        
        target_center = (self._trait_target_min.to(device) + self._trait_target_max.to(device)) / 2
        target_width = (self._trait_target_max.to(device) - self._trait_target_min.to(device)) / 2
        
        displacement = trait_values - target_center
        normalized_dist = displacement / (target_width + 1e-6)
        
        inside = torch.abs(normalized_dist) < 1.0
        power_factor = 1.0 + torch.abs(normalized_dist) * 0.7
        
        force = torch.where(
            inside,
            -displacement ** 3 * 0.08 * power_factor,
            -torch.sign(normalized_dist) * (torch.exp(torch.abs(normalized_dist) - 0.7) - 0.7) * 0.25
        )
        
        extreme_mask = torch.abs(normalized_dist) > 1.3
        if extreme_mask.any():
            impulse = -displacement * 0.005 * torch.abs(normalized_dist) * extreme_mask.float()
            force = force + impulse
        
        return force
 
    def compute_repulsion_loss(self) -> torch.Tensor:
        """Предотвращает semantic collapse черт личности"""
        # ===========================================================
        # 🔥 БАГ 4: безопасная проверка существования trait_raw
        # ===========================================================
        if not hasattr(self, 'trait_raw') or self.trait_raw is None:
            # Возвращаем тензор на правильном устройстве, если оно доступно
            try:
                device = next(self.parameters()).device
            except (StopIteration, AttributeError):
                device = torch.device('cpu')
            return torch.tensor(0.0, device=device)
        
        trait_values = self.get_trait_values()
        
        # Нормализуем
        traits_norm = F.normalize(trait_values.unsqueeze(0), dim=-1, eps=1e-8).squeeze(0)
        
        # Матрица сходств
        sim_matrix = torch.matmul(traits_norm.unsqueeze(0), traits_norm.unsqueeze(1)).squeeze()
        
        # Убираем диагональ
        n = sim_matrix.shape[0]
        mask = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
        
        # Поощряем ортогональность
        repulsion = (sim_matrix[mask] ** 2).mean()
        
        return repulsion * 0.001  # Очень маленький вес
 
    def _apply_extreme_correction(self, trait_values: torch.Tensor):
        """🔥 ОПТИМИЗИРОВАННАЯ экстремальная коррекция"""
        with torch.no_grad():
            device = trait_values.device
            target_min = self._trait_target_min.to(device)
            target_max = self._trait_target_max.to(device)
            
            # 🔥 ОПТИМИЗИРОВАНО: векторизованная коррекция без циклов
            correction = torch.zeros_like(self.trait_raw)
            
            # Случай 1: превышение максимума
            over_mask = trait_values > target_max * 1.1
            if over_mask.any():
                over_factor = (trait_values[over_mask] - target_max[over_mask]) / target_max[over_mask]
                correction[over_mask] = -(over_factor * 0.25)
            
            # Случай 2: ниже минимума
            under_mask = trait_values < target_min * 0.9
            if under_mask.any():
                under_factor = (target_min[under_mask] - trait_values[under_mask]) / target_min[under_mask]
                correction[under_mask] = under_factor * 0.25
            
            # Случай 3: экстремальные значения
            extreme_mask = (trait_values > 0.95) | (trait_values < 0.05)
            extreme_mask = extreme_mask & ~over_mask & ~under_mask  # не пересекаться с первыми двумя
            if extreme_mask.any():
                correction[extreme_mask] = (0.5 - trait_values[extreme_mask]) * 0.15
            
            if correction.abs().sum() > 0:
                smoothing = 0.4
                self.trait_raw.data.add_(correction * smoothing)
                self._extreme_correction_counter.add_(1)
    
    def _apply_anti_burnout_protection(self, entropy: float, stability: float):
        """🔥 Защита от выгорания (вынесено в отдельный метод)"""
        with torch.no_grad():
            if entropy > 0.8:
                self.temperature.data.mul_(0.9).clamp_(min=0.5)
                self._radicalization.mul_(0.85).clamp_(min=1.0, max=2.5)
                return True
            elif entropy > 0.6 and stability < 0.3:
                self.temperature.data.mul_(0.95).clamp_(min=0.7)
                return True
            
            return False
    
    def _compute_enhanced_opposition_forces(self, trait_values: torch.Tensor) -> torch.Tensor:
        device = trait_values.device
        W = self.opposition_weights.to(device)
        
        entropy = self.dynamics._system_entropy.to(device)
        stability = self.dynamics._system_stability.to(device)
        
        opp_strength = 0.08 * (1.0 + entropy * 0.4) * (1.0 - stability * 0.3)
        syn_strength = 0.04 * (1.0 - entropy * 0.3) * stability
        
        W_neg = torch.clamp(W, max=0)
        W_pos = torch.clamp(W, min=0)
        
        force_opp = torch.mv(W_neg, trait_values) * opp_strength
        partner_pull = torch.mv(W_pos, trait_values)
        self_weight = torch.sum(W_pos, dim=1)
        force_syn = (partner_pull - self_weight * trait_values) * syn_strength
        
        total_force = force_opp + force_syn
        self._last_opposition_forces.data.copy_(total_force.detach().clone())
        
        return total_force
    
    def _apply_enhanced_stochastic_resonance(self, trait_values: torch.Tensor,
                                             plasticity: torch.Tensor) -> torch.Tensor:
        device = trait_values.device
        ticks = float(self.total_ticks.item())
        
        noise_level = plasticity * self.resonance_amplitude * 15
        base_noise = torch.randn(self.num_traits, device=device) * noise_level
        
        uncertainty = 4 * trait_values * (1 - trait_values)
        
        oscillation1 = torch.sin(torch.tensor(ticks * self.resonance_frequency.item(), device=device))
        oscillation2 = torch.sin(torch.tensor(ticks * self.resonance_frequency.item() * 2.5, device=device))
        oscillation3 = torch.sin(torch.tensor(ticks * self.resonance_frequency.item() * 1.7, device=device))
        
        resonance = uncertainty * (oscillation1 * 0.5 + oscillation2 * 0.3 + oscillation3 * 0.2) * self.resonance_amplitude * 1.5
        
        return base_noise + resonance
    
    def _adjust_learning_rate_factor(self):
        entropy = self.dynamics._system_entropy.item()
        stability = self.dynamics._system_stability.item()
        
        # 🔥 ИСПРАВЛЕНО: правильный порядок проверок — сначала entropy > 0.8 (самый высокий)
        if entropy > 0.8:
            lr_factor = 0.4   # хаос → снижаем LR
        elif entropy > 0.7:
            lr_factor = 1.8   # умеренный хаос → ускоряем адаптацию
        elif entropy < 0.2 and stability > 0.8:
            lr_factor = 2.5   # стагнация → большой шаг
        elif stability < 0.2:
            lr_factor = 0.6   # нестабильность → маленький шаг
        else:
            lr_factor = 1.0
        
        self._learning_rate_factor.data.fill_(lr_factor)
        return lr_factor
    
    def _init_enhanced_opposition_weights(self) -> torch.Tensor:
        weights = torch.zeros(self.num_traits, self.num_traits)
        idx = self.trait_name_to_idx
        
        oppositions = [
            ("curiosity", "rigidity", -2.0),
            ("empathy", "arrogance", -1.8),
            ("creativity", "order", -1.5),
            ("depth", "rigidity", -1.0),
        ]
        for t1, t2, w in oppositions:
            if t1 in idx and t2 in idx:
                weights[idx[t1], idx[t2]] = w
                weights[idx[t2], idx[t1]] = w
        
        synergies = [
            ("curiosity", "creativity", 1.4),
            ("depth", "reflection", 1.5),
            ("empathy", "ethics", 2.0),
            ("confidence", "persistence", 1.5),
            ("curiosity", "depth", 1.2),
        ]
        for t1, t2, w in synergies:
            if t1 in idx and t2 in idx:
                weights[idx[t1], idx[t2]] = w
                weights[idx[t2], idx[t1]] = w
        
        return weights
    
    def _dynamic_sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        steepness = 2.2 * self._radicalization
        return 1 / (1 + torch.exp(-steepness * x))
    
    def get_trait_values(self) -> torch.Tensor:
        values = self._dynamic_sigmoid(self.trait_raw)
        values = torch.nan_to_num(values, nan=0.5, posinf=1.0, neginf=0.0)
        return torch.clamp(values, 0.0, 1.0)

    def get_repulsion_loss(self) -> Optional[torch.Tensor]:
        """
        🔥 Возвращает repulsion loss для интеграции в общий loss модели
        ВОЗВРАЩАЕТ ТЕНЗОР С ГРАДИЕНТАМИ! Не detached!
        """
        if hasattr(self, '_current_repulsion_loss') and self._current_repulsion_loss is not None:
            return self._current_repulsion_loss
        return None

    def get_drive_values(self) -> torch.Tensor:
        values = torch.clamp(self.drive_values, 0.0, 1.0)
        values = torch.nan_to_num(values, nan=0.5)
        return values
    
    def ingest_memory_experience(self, surprise_value: float, effort_value: float, recall_success: float = 0.0):
        with torch.no_grad():
            surprise_value = min(1.0, max(0.0, surprise_value))
            effort_value = min(1.0, max(0.0, effort_value))
            recall_success = min(1.0, max(0.0, recall_success))
            
            current_fatigue = self.drive_values[self.drive_name_to_idx.get("fatigue", 1)].item()
            current_novelty = self.drive_values[self.drive_name_to_idx.get("novelty", 0)].item()
            fatigue_factor = max(0.3, 1.0 - current_fatigue * 0.7)
            novelty_factor = max(0.2, current_novelty)
            mood_factor = max(0.5, 1.0 - abs(self.mood.mood_state.item()) * 0.5)
            
            new_drive_values = self.drive_values.clone()
            
            novelty_idx = self.drive_name_to_idx.get("novelty", 0)
            novelty_satisfaction = surprise_value * 0.35 * novelty_factor
            new_drive_values[novelty_idx] = new_drive_values[novelty_idx] - novelty_satisfaction
            
            fatigue_idx = self.drive_name_to_idx.get("fatigue", 1)
            fatigue_cost = (0.0004 + (effort_value * 0.1)) * fatigue_factor
            
            if effort_value > 0.7:
                extra_fatigue = effort_value * 0.15
                fatigue_cost += extra_fatigue * 0.3
            
            new_drive_values[fatigue_idx] = new_drive_values[fatigue_idx] + fatigue_cost
            
            meaning_idx = self.drive_name_to_idx.get("meaning", -1)
            if meaning_idx == -1: 
                meaning_idx = self.drive_name_to_idx.get("competence", 3)
            
            meaning_satisfaction = (recall_success * 0.5) + (surprise_value * 0.1)
            new_drive_values[meaning_idx] = new_drive_values[meaning_idx] - meaning_satisfaction
            
            max_change = 0.08
            change = new_drive_values - self.drive_values
            change_norm = torch.norm(change)
            if change_norm > max_change:
                scale = max_change / (change_norm + 1e-8)
                new_drive_values = self.drive_values + change * scale
            
            new_drive_values = torch.clamp(new_drive_values, 0.05, 0.95)
            self.drive_values.data.copy_(new_drive_values)
            
            if surprise_value > 0.2:
                joy_boost = surprise_value * 0.008 * mood_factor
                current_velocity = self.mood.mood_velocity.clone()
                new_velocity = current_velocity + joy_boost
                new_velocity = torch.clamp(new_velocity, -0.02, 0.02)
                self.mood.mood_velocity.data.copy_(new_velocity)
    
    def apply_reinforcement(self, reward: float, learning_rate: float = 0.01):
        with torch.no_grad():
            current_temp = self.temperature.item()
            target_temp = 1.0
            
            if abs(reward) < 0.01:
                new_temp = current_temp + (target_temp - current_temp) * 0.2
            elif reward > 0.01:
                cooling = 0.9 + (0.05 * min(1.0, reward * 10))
                new_temp = max(0.6, current_temp * cooling)
            else:
                heating = 1.1 + (0.05 * min(1.0, abs(reward) * 10))
                new_temp = min(1.8, current_temp * heating)
            
            if abs(new_temp - target_temp) > 0.5:
                new_temp = new_temp + (target_temp - new_temp) * 0.1
            
            self.temperature.data.fill_(new_temp)
            
            # УДАЛЕН мёртвый код с opposition_weights.grad
            # Вместо этого используем случайное блуждание
            if reward > 0.015:
                # Прямое обновление opposition_weights без градиентов
                update_scale = min(2.5, 1.0 + reward * 4.0)
                # Случайное блуждание вместо градиентов
                noise = torch.randn_like(self.opposition_weights) * learning_rate * update_scale * 0.1
                self.opposition_weights.data.add_(noise)
                self.opposition_weights.data.clamp_(min=-2.5, max=2.5)
    
    def process_experience(self, action_type: str, intensity: float = 0.5):
        self.experiences_count.add_(1)
        device = self.trait_raw.device
        
        with torch.no_grad():
            trait_values_before = self.get_trait_values().to(device)
            mood_mods = self.mood.get_modifiers()
            
            weights = self.action_weights.get_weights(
                action_type, trait_values_before, mood_mods["learning_rate_mult"]
            )
            
            drive_values = self.get_drive_values().to(device)
            plasticity = self.dynamics.compute_plasticity(
                trait_values_before, self.experiences_count.item(), 
                mood_mods["plasticity_mult"], drive_values
            )
            
            impulse = weights * intensity * plasticity * 0.03
            
            if "creativity" in action_type.lower() and "curiosity" in self.trait_names:
                curiosity_idx = self.trait_name_to_idx["curiosity"]
                soft_boost = impulse.mean() * 0.1
                self.trait_momentum.data[curiosity_idx] += soft_boost
            
            if "research" in action_type.lower() or "explore" in action_type.lower():
                curiosity_idx = self.trait_name_to_idx.get("curiosity")
                creativity_idx = self.trait_name_to_idx.get("creativity")
                if curiosity_idx is not None and creativity_idx is not None:
                    synergy_boost = intensity * 0.02
                    self.trait_momentum.data[curiosity_idx] += synergy_boost
                    self.trait_momentum.data[creativity_idx] += synergy_boost * 0.8
            
            if torch.isnan(impulse).any() or torch.isinf(impulse).any():
                logger.warning("⚠ NaN/Inf в impulse, пропускаю")
                return
            
            prev_drives = self.get_drive_values().detach().clone()
            self.trait_momentum.data.add_(impulse)
            # 🔥 ИСПРАВЛЕНО: tick() уже вызывает update_controller() и apply_reinforcement()
            # внутри _core_tick_logic. Дублирующие вызовы убраны.
            self.tick()
            
            trait_values_after = self.get_trait_values().to(device)
            target_center = (self._trait_target_min.to(device) + self._trait_target_max.to(device)) / 2
            
            self.action_weights.update_efficacy(
                action_type, trait_values_before, trait_values_after, target_center
            )
            
            # 🔥 ИСПРАВЛЕНО: убраны дублирующие self.update_controller() и self.apply_reinforcement()
            # — они уже вызываются внутри tick() → _core_tick_logic()
            # Оставляем только calculate_intrinsic_reward для логирования
            current_drives = self.get_drive_values().detach()
            _ = self.calculate_intrinsic_reward(prev_drives, current_drives)  # логирование
                         
    def influence_hidden_states(self, hidden_states) -> torch.Tensor:
        """Влияние психики на hidden_states"""
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor or tuple, got {type(hidden_states)}")
        
        original_dim = hidden_states.dim()
        was_2d = (original_dim == 2)
        
        if was_2d:
            hidden_states = hidden_states.unsqueeze(1)
        
        batch_size, seq_len, hidden_dim = hidden_states.shape
        device = hidden_states.device
        
        trait_tensors = self.get_trait_values()
        drive_tensors = self.get_drive_values()
        
        if torch.isnan(trait_tensors).any() or torch.isnan(drive_tensors).any():
            return hidden_states.squeeze(1) if was_2d else hidden_states
        
        with torch.no_grad():
            input_vec = torch.cat([trait_tensors, drive_tensors], dim=0)
            input_vec = self.input_norm(input_vec)
            psyche_embed_raw = torch.tanh(self.psyche_to_hidden(input_vec))
        
        psyche_embed = psyche_embed_raw.detach()
        
        prev_embed = self.psyche_embed_history.detach().to(device)
        embed_change = torch.norm(psyche_embed - prev_embed).item()
        
        idx = self.embed_history_idx.item()
        self.embed_change_history[idx] = embed_change
        self.embed_history_idx.fill_((idx + 1) % 10)
        
        avg_change = torch.mean(self.embed_change_history).item()
        
        if avg_change < 0.08:
            smoothing = 0.92
        elif avg_change < 0.25:
            smoothing = 0.75
        else:
            smoothing = 0.55
        
        psyche_embed = smoothing * prev_embed + (1 - smoothing) * psyche_embed
        psyche_embed = F.normalize(psyche_embed, dim=0) * torch.norm(psyche_embed, dim=0).mean()
        psyche_embed = torch.tanh(psyche_embed)
        
        self.psyche_embed_history.data.copy_(psyche_embed.detach())
        
        if seq_len <= len(self.decay_template):
            decay = self.decay_template[:seq_len].to(device)
        else:
            decay = torch.linspace(1.0, 0.3, seq_len, device=device)
        
        mood_abs = min(abs(self.mood.mood_state.item()), 1.0)
        mood_factor = 1.0 + mood_abs * 0.4
        
        influence_scale = self.psyche_influence_dynamic.item()
        
        influence = psyche_embed.view(1, 1, -1) * decay.view(1, -1, 1)
        influence = influence * influence_scale * mood_factor
        influence = torch.tanh(influence * 0.6)
        influence = torch.clamp(influence, -1.5, 1.5)
        
        # 🔥 ИСПРАВЛЕНО: gate вычисляется БЕЗ torch.no_grad(), чтобы _influence_gate_logit
        # получал градиенты при backward через result → gate → _influence_gate_logit
        gate = torch.sigmoid(self._influence_gate_logit)
        # influence_normed: Нельзя делать .detach()! Иначе gate получает нулевые градиенты,
        # т.к. PyTorch: d(gate * detached)/d(gate_logit) = detached_tensor, но
        # _influence_gate_logit не получает градиентов через detached ветку.
        # Оставляем influence_normed в графе — LayerNorm + gate образуют обучаемый путь.
        influence_normed = self._influence_layer_norm(influence)
        
        result = hidden_states + gate * influence_normed * 0.25
        result = torch.clamp(result, -10.0, 10.0)
        
        if was_2d:
            return result.squeeze(1)
        return result
    
    def get_detailed_report(self) -> Dict:
        """🔥 ОПТИМИЗИРОВАННЫЙ подробный отчёт — БЕЗ мутации состояния!"""
        device = self.trait_raw.device
        
        with torch.no_grad():
            # 🔥 ИСПРАВЛЕНО: УБРАН self.tick() — отчёт не должен мутировать состояние!
            # tick() продвигал total_ticks, изменял trait_raw, drive_values, mood и запускал PPO.
            # Теперь отчёт только читает текущее состояние.
            try:
                trait_values = self.get_trait_values().detach().cpu()
                drive_values = self.get_drive_values().detach().cpu()
            except Exception as e:
                logger.warning(f"⚠ Ошибка чтения состояния психики: {e}")
                return self._get_fallback_report(device)
            
            mood_mods = self.mood.get_modifiers()
            
            plasticity = self.dynamics.compute_plasticity(
                trait_values.to(device), 
                self.experiences_count.item(),
                mood_mods["plasticity_mult"],
                drive_values.to(device)
            ).detach().cpu()
            
            resistance = self.dynamics.compute_resistance(
                trait_values.to(device),
                self._trait_target_min.to(device),
                self._trait_target_max.to(device),
                mood_mods["resistance_mult"],
                drive_values.to(device)
            ).detach().cpu()
            
            drive_dynamics = self.dynamics.compute_drive_dynamics(
                drive_values.to(device),
                trait_values.to(device)
            )
            drive_net_change = drive_dynamics["net_change"].detach().cpu()
            
            # 🔥 ОПТИМИЗИРОВАНО: собираем все скаляры в одном месте
            scalar_tensors = {
                "mood_state": self.mood.mood_state,
                "mood_velocity": self.mood.mood_velocity,
                "radicalization": self._radicalization,
                "system_entropy": self.dynamics._system_entropy,
                "system_energy": self.dynamics._system_energy,
                "system_stability": self.dynamics._system_stability,
                "temperature": self.temperature,
                "learning_rate_factor": self._learning_rate_factor,
            }
            
            scalars = {k: float(v.cpu().item()) for k, v in scalar_tensors.items()}
            
            # Векторизованные метрики
            trait_velocity = self.dynamics._trait_velocity.detach().cpu()
            drive_velocity = self.dynamics._drive_velocity.detach().cpu()
            
            mood_trend = self.mood.get_trend()
            
            reward_history = self.reward_history.cpu()
            recent_rewards = reward_history[reward_history != 0]
            avg_reward = float(recent_rewards.mean().item()) if len(recent_rewards) > 0 else 0.0
            
            goal_report = self.goal_system.get_goal_report()
            action_report = self.action_weights.get_efficacy_report()
            controller_report = self.get_controller_report()
            
            # 🔥 ИСПРАВЛЕНО: get_memory_control_signals() мутирует состояние контроллера
            # (вызывает self.controller.forward(), обновляет _prev_controller_log_prob).
            # В отчёте используем кэшированные сигналы, а не вызываем заново.
            control_signals = getattr(self, '_cached_memory_controls', None)
            if control_signals is None:
                # Fallback: безопасная версия без мутации — только читаем текущие параметры
                control_signals = {
                    "curiosity_threshold": 0.2,
                    "recall_threshold_mod": 1.0,
                    "write_intensity": 1.0,
                    "noise_mod": 1.0,
                    "negative_sensitivity": 1.0,
                    "exploration_bonus": 0.0,
                    "learning_rate_mult": 1.0,
                    "hebb_write_gate": 0.5,
                    "hebb_lr_mult": 0.7,
                    "stability_factor": 0.3,
                    "attention_temperature": 1.5,
                    "mood_influence": 0.0,
                }
            
            # Векторизованные метрики симметрии
            symmetry_metrics = {
                "trait_symmetry": float(torch.mean((trait_values - 0.5).abs()).item()),
                "drive_symmetry": float(torch.mean((drive_values - 0.5).abs()).item()),
                "mood_symmetry": float(abs(scalars["mood_state"])),
                "overload_symmetry": float(abs(self.mood._overload_factor.item() - 1.0)),
                "reward_symmetry": float(abs(avg_reward)) if avg_reward != 0 else 0.0
            }
            
            # Динамика черт (векторизовано)
            trait_dynamics = {}
            for i, name in enumerate(self.trait_names):
                trait_dynamics[name] = {
                    "value": float(trait_values[i].item()),
                    "plasticity": float(plasticity[i].item()),
                    "resistance": float(resistance[i].item()),
                    "velocity": float(trait_velocity[i].item()) if i < len(trait_velocity) else 0.0
                }
            
            # Динамика драйвов (векторизовано)
            drive_dynamics_report = {}
            for i, name in enumerate(self.drive_names):
                drive_dynamics_report[name] = {
                    "value": float(drive_values[i].item()),
                    "net_change": float(drive_net_change[i].item()) if i < len(drive_net_change) else 0.0,
                    "velocity": float(drive_velocity[i].item()) if i < len(drive_velocity) else 0.0
                }
            
            return {
                "traits": {name: float(trait_values[i]) for i, name in enumerate(self.trait_names)},
                "drives": {name: float(drive_values[i]) for i, name in enumerate(self.drive_names)},
                "trait_dynamics": trait_dynamics,
                "drive_dynamics": drive_dynamics_report,
                "dynamic_coefficients": {
                    "plasticity": {name: float(plasticity[i]) for i, name in enumerate(self.trait_names)},
                    "resistance": {name: float(resistance[i]) for i, name in enumerate(self.trait_names)},
                    "drive_net_change": {name: float(drive_net_change[i]) for i, name in enumerate(self.drive_names)},
                },
                "mood": {
                    "state": scalars["mood_state"],
                    "velocity": scalars["mood_velocity"],
                    "trend": mood_trend,
                    "modifiers": mood_mods,
                },
                "controller": controller_report,
                "control_signals": control_signals,
                "symmetry_metrics": symmetry_metrics,
                "system_state": {
                    "radicalization": scalars["radicalization"],
                    "entropy": scalars["system_entropy"],
                    "energy": scalars["system_energy"],
                    "stability": scalars["system_stability"],
                    "trait_velocity_norm": float(torch.norm(trait_velocity).item()),
                    "drive_velocity_norm": float(torch.norm(drive_velocity).item()),
                    "learning_rate_factor": scalars["learning_rate_factor"],
                    "stability_counter": int(self._stability_counter.item()),
                    "extreme_corrections": int(self._extreme_correction_counter.item()),
                },
                "rl_state": {
                    "temperature": scalars["temperature"],
                    "last_reward": float(self.last_reward.item()),
                    "avg_reward": avg_reward,
                    "reward_history_size": int(torch.sum(reward_history != 0).item()),
                },
                "goals": goal_report,
                "actions": action_report,
                "experiences": int(self.experiences_count.item()),
                "ticks": int(self.total_ticks.item()),
            }
    
    def _get_fallback_report(self, device) -> Dict:
        return {
            "traits": {name: 0.5 for name in self.trait_names},
            "drives": {name: 0.5 for name in self.drive_names},
            "dynamic_coefficients": {
                "plasticity": {name: 0.5 for name in self.trait_names},
                "resistance": {name: 0.01 for name in self.trait_names},
                "drive_net_change": {name: 0.0 for name in self.drive_names},
            },
            "mood": {
                "state": 0.0,
                "velocity": 0.0,
                "trend": 0.0,
                "modifiers": {
                    "plasticity_mult": 1.0,
                    "resistance_mult": 1.0,
                    "exploration_bonus": 0.0,
                    "noise_mult": 1.0,
                    "learning_rate_mult": 1.0,
                    "overload_factor": 1.0,
                    "overload_recovery": 1.0,
                },
            },
            "controller": {
                "loss_history": {"mean": 0.0, "std": 0.0, "recent": []},
                "reward_history": {"mean": 0.0, "std": 0.0, "recent": []},
                "baseline": 0.0,
                "exploration_rate": 1.0,
                "training_steps": 0,
                "experience_buffer_size": 0
            },
            "control_signals": {
                "curiosity_threshold": 0.2,
                "recall_threshold_mod": 1.0,
                "write_intensity": 1.0,
                "noise_mod": 1.0,
                "negative_sensitivity": 1.0,
                "exploration_bonus": 0.0,
                "learning_rate_mult": 1.0,
                "fatigue_level": 0.5,
                "novelty_hunger": 0.5,
                "mood_influence": 0.0
            },
            "system_state": {
                "radicalization": 1.0,
                "entropy": 0.5,
                "energy": 1.0,
                "stability": 0.5,
                "trait_velocity_norm": 0.0,
                "drive_velocity_norm": 0.0,
                "learning_rate_factor": 1.0,
                "stability_counter": 0,
                "extreme_corrections": 0,
            },
            "rl_state": {
                "temperature": 1.0,
                "last_reward": 0.0,
                "avg_reward": 0.0,
                "reward_history_size": 0,
            },
            "goals": {
                "progress": {f"goal_{i}": 0.0 for i in range(5)},
                "priority": {f"goal_{i}": 1.0 for i in range(5)},
                "urgency": {f"goal_{i}": 0.0 for i in range(5)},
            },
            "actions": {
                "efficacy": {name: 1.0 for name in self.action_weights.action_names},
                "usage": {name: 0.0 for name in self.action_weights.action_names},
                "diversity": 1.0,
            },
            "experiences": int(self.experiences_count.item()),
            "ticks": int(self.total_ticks.item()),
        }
    
    def get_psyche_state(self) -> Dict:
        base_state = {
            "trait_raw": self.trait_raw.detach().cpu().clone(),
            "trait_momentum": self.trait_momentum.detach().cpu().clone(),
            "drive_values": self.drive_values.detach().cpu().clone(),
            "experiences_count": self.experiences_count.cpu().clone(),
            "total_ticks": self.total_ticks.cpu().clone(),
            "radicalization": self._radicalization.cpu().clone(),
            "learning_rate_factor": self._learning_rate_factor.cpu().clone(),
            "stability_counter": self._stability_counter.cpu().clone(),
            "extreme_correction_counter": self._extreme_correction_counter.cpu().clone(),
        }
        
        learnable_params = {
            "opposition_weights": self.opposition_weights.detach().cpu().clone(),
            "resonance_frequency": self.resonance_frequency.detach().cpu().clone(),
            "resonance_amplitude": self.resonance_amplitude.detach().cpu().clone(),
            # УБРАЛИ старый psyche_influence_weight
        }
        
        # 🔥 ДОБАВЛЯЕМ НОВЫЙ БЛОК СОСТОЯНИЙ ВЛИЯНИЯ (Кинематика)
        influence_state = {}
        if hasattr(self, 'psyche_influence_dynamic'):
            influence_state["psyche_influence_dynamic"] = self.psyche_influence_dynamic.cpu().clone()
        if hasattr(self, 'psyche_influence_target'):
            influence_state["psyche_influence_target"] = self.psyche_influence_target.cpu().clone()
        if hasattr(self, 'psyche_influence_velocity'):
            influence_state["psyche_influence_velocity"] = self.psyche_influence_velocity.cpu().clone()
        if hasattr(self, 'psyche_influence_min'):
            influence_state["psyche_influence_min"] = self.psyche_influence_min.cpu().clone()
        if hasattr(self, 'psyche_influence_max'):
            influence_state["psyche_influence_max"] = self.psyche_influence_max.cpu().clone()
        if hasattr(self, 'psyche_influence_inertia'):
            influence_state["psyche_influence_inertia"] = self.psyche_influence_inertia.cpu().clone()
        
        dynamics_state = {
            "base_plasticity": self.dynamics.base_plasticity.detach().cpu().clone(),
            "base_resistance": self.dynamics.base_resistance.detach().cpu().clone(),
            "base_drive_rate": self.dynamics.base_drive_rate.detach().cpu().clone(),
            "trait_influence": self.dynamics.trait_influence.detach().cpu().clone(),
            "trait_to_drive": self.dynamics.trait_to_drive.detach().cpu().clone(),
            "drive_to_trait": self.dynamics.drive_to_trait.detach().cpu().clone(),
            "trait_history": self.dynamics._trait_history.cpu().clone(),
            "drive_history": self.dynamics._drive_history.cpu().clone(),
            "history_idx": self.dynamics._history_idx.cpu().clone(),
            "trait_velocity": self.dynamics._trait_velocity.cpu().clone(),
            "trait_acceleration": self.dynamics._trait_acceleration.cpu().clone(),
            "drive_velocity": self.dynamics._drive_velocity.cpu().clone(),
            "system_entropy": self.dynamics._system_entropy.cpu().clone(),
            "system_energy": self.dynamics._system_energy.cpu().clone(),
            "system_stability": self.dynamics._system_stability.cpu().clone(),
        }
        
        action_weights_state = {
            "action_weights": self.action_weights.action_weights.detach().cpu().clone(),
            "action_efficacy": self.action_weights._action_efficacy.cpu().clone(),
            "action_usage": self.action_weights._action_usage.cpu().clone(),
            "last_trait_change": self.action_weights._last_trait_change.cpu().clone(),
            "action_names": self.action_weights.action_names,
        }
        
        mood_params = {}
        if hasattr(self, 'mood'):
            mood = self.mood
            mood_params = {
                "mood_state": mood.mood_state.detach().cpu().clone(),
                "mood_velocity": mood.mood_velocity.detach().cpu().clone(),
                "inertia": mood.inertia.detach().cpu().clone(),
                "recovery_rate": mood.recovery_rate.detach().cpu().clone(),
                "balance_sensitivity": mood.balance_sensitivity.detach().cpu().clone(),
                "tension_sensitivity": mood.tension_sensitivity.detach().cpu().clone(),
                "experience_sensitivity": mood.experience_sensitivity.detach().cpu().clone(),
                "mood_mass": mood.mood_mass.detach().cpu().clone(),
                "mood_damping": mood.mood_damping.detach().cpu().clone(),
                "mood_history": mood._mood_history.cpu().clone(),
                "mood_history_idx": mood._history_idx.cpu().clone(),
                "overload_factor": mood._overload_factor.cpu().clone(),
                "overload_recovery": mood._overload_recovery.cpu().clone(),
            }
        
        goal_state = {
            "goal_embeddings": self.goal_system.goal_embeddings.weight.detach().cpu().clone(),
            "goal_progress": self.goal_system.goal_progress.detach().cpu().clone(),
            "goal_priority": self.goal_system.goal_priority.detach().cpu().clone(),
            "goal_urgency": self.goal_system.goal_urgency.detach().cpu().clone(),
            "goal_history": self.goal_system._goal_history.cpu().clone(),
            "goal_history_idx": self.goal_system._history_idx.cpu().clone(),
        }
        
        rl_state = {
            "temperature": self.temperature.cpu().clone(),
            "last_reward": self.last_reward.cpu().clone(),
            "reward_history": self.reward_history.cpu().clone(),
            "reward_idx": self.reward_idx.cpu().clone(),
        }
        
        controller_state = {
            "controller_state_dict": self.controller.state_dict(),
            "controller_reward_baseline": self.controller_reward_baseline.cpu().clone(),
            "prev_controller_state": self._prev_controller_state.cpu().clone(),
            "prev_controller_action": self._prev_controller_action.cpu().clone(),
            "controller_loss_history": self.controller_loss_history.cpu().clone(),
            "controller_reward_history": self.controller_reward_history.cpu().clone(),
            "controller_history_idx": self.controller_history_idx.cpu().clone(),
            "controller_batch_buffer": list(self.controller.batch_buffer),
            "controller_training_steps": int(self.controller.training_steps.item()),
            "controller_version": "v9.2_gaussian_controller",
        }

        # 🔥 ДОБАВИТЬ ПРОВЕРКУ:
        if self.controller_optimizer is not None:
            controller_state["controller_optimizer_state_dict"] = self.controller_optimizer.state_dict()
        else:
            controller_state["controller_optimizer_state_dict"] = None
            logger.debug("⚠ controller_optimizer is None, сохраняю None")
        
        return {
            **base_state,
            **learnable_params,
            "influence_state": influence_state,  # 🔥 ВОТ ЭТО ДОБАВИТЬ
            "dynamics": dynamics_state,
            "action_weights": action_weights_state,
            "mood_params": mood_params,
            "goal_system": goal_state,
            "rl_state": rl_state,
            "controller_state": controller_state,
            "psyche_version": "6.0_neurocontroller",
        }
    
    def set_psyche_state(self, state: Dict):
        """Обновленный set_psyche_state с защитой от None и загрузкой оптимизатора"""
        if state is None:
            logger.warning("⚠ Попытка загрузить None state в психику")
            return
        
        with torch.no_grad():
            # ===========================================================
            # 🔥 БАЗОВЫЕ СОСТОЯНИЯ с проверкой на None
            # ===========================================================
            if "trait_raw" in state and state["trait_raw"] is not None:
                self.trait_raw.data.copy_(state["trait_raw"].to(self.trait_raw.device))
            
            if "trait_momentum" in state and state["trait_momentum"] is not None:
                self.trait_momentum.data.copy_(state["trait_momentum"].to(self.trait_momentum.device))
            
            if "drive_values" in state and state["drive_values"] is not None:
                self.drive_values.data.copy_(state["drive_values"].to(self.drive_values.device))
            
            if "experiences_count" in state and state["experiences_count"] is not None:
                self.experiences_count.copy_(state["experiences_count"].to(self.experiences_count.device))
            
            if "total_ticks" in state and state["total_ticks"] is not None:
                self.total_ticks.copy_(state["total_ticks"].to(self.total_ticks.device))
            
            # ===========================================================
            # 🔥 ПАРАМЕТРЫ ВЛИЯНИЯ (Кинематика)
            # ===========================================================
            if "influence_state" in state and state["influence_state"] is not None:
                inf = state["influence_state"]
                
                # Создаем буферы, если их еще нет
                if not hasattr(self, 'psyche_influence_dynamic'):
                    self.register_buffer('psyche_influence_dynamic', torch.tensor(0.25))
                if not hasattr(self, 'psyche_influence_target'):
                    self.register_buffer('psyche_influence_target', torch.tensor(0.25))
                if not hasattr(self, 'psyche_influence_velocity'):
                    self.register_buffer('psyche_influence_velocity', torch.tensor(0.0))
                if not hasattr(self, 'psyche_influence_min'):
                    self.register_buffer('psyche_influence_min', torch.tensor(0.10))
                if not hasattr(self, 'psyche_influence_max'):
                    self.register_buffer('psyche_influence_max', torch.tensor(0.45))
                if not hasattr(self, 'psyche_influence_inertia'):
                    self.register_buffer('psyche_influence_inertia', torch.tensor(0.85))
                
                if "psyche_influence_dynamic" in inf:
                    self.psyche_influence_dynamic.copy_(inf["psyche_influence_dynamic"].to(self.psyche_influence_dynamic.device))
                if "psyche_influence_target" in inf:
                    self.psyche_influence_target.copy_(inf["psyche_influence_target"].to(self.psyche_influence_target.device))
                if "psyche_influence_velocity" in inf:
                    self.psyche_influence_velocity.copy_(inf["psyche_influence_velocity"].to(self.psyche_influence_velocity.device))
                if "psyche_influence_min" in inf:
                    self.psyche_influence_min.copy_(inf["psyche_influence_min"].to(self.psyche_influence_min.device))
                if "psyche_influence_max" in inf:
                    self.psyche_influence_max.copy_(inf["psyche_influence_max"].to(self.psyche_influence_max.device))
                if "psyche_influence_inertia" in inf:
                    self.psyche_influence_inertia.copy_(inf["psyche_influence_inertia"].to(self.psyche_influence_inertia.device))
            
            # ===========================================================
            # 🔥 Восстанавливаем старые обучаемые параметры (без influence_weight)
            # ===========================================================
            if "opposition_weights" in state and state["opposition_weights"] is not None:
                self.opposition_weights.data.copy_(state["opposition_weights"].to(self.opposition_weights.device))
            if "resonance_frequency" in state and state["resonance_frequency"] is not None:
                self.resonance_frequency.data.copy_(state["resonance_frequency"].to(self.resonance_frequency.device))
            if "resonance_amplitude" in state and state["resonance_amplitude"] is not None:
                self.resonance_amplitude.data.copy_(state["resonance_amplitude"].to(self.resonance_amplitude.device))
            
            # ===========================================================
            # 🔥 MOOD STATE
            # ===========================================================
            if "mood_state" in state and state["mood_state"] is not None:
                self.mood.mood_state.data.copy_(state["mood_state"].to(self.mood.mood_state.device))
            
            if "mood_velocity" in state and state["mood_velocity"] is not None:
                self.mood.mood_velocity.data.copy_(state["mood_velocity"].to(self.mood.mood_velocity.device))
            
            # ===========================================================
            # 🔥 ДИНАМИЧЕСКИЕ ПАРАМЕТРЫ
            # ===========================================================
            if "radicalization" in state and state["radicalization"] is not None:
                self._radicalization.copy_(state["radicalization"].to(self._radicalization.device))
            
            if "learning_rate_factor" in state and state["learning_rate_factor"] is not None:
                self._learning_rate_factor.copy_(state["learning_rate_factor"].to(self._learning_rate_factor.device))
            
            if "stability_counter" in state and state["stability_counter"] is not None:
                self._stability_counter.copy_(state["stability_counter"].to(self._stability_counter.device))
            
            if "extreme_correction_counter" in state and state["extreme_correction_counter"] is not None:
                self._extreme_correction_counter.copy_(state.get("extreme_correction_counter", torch.tensor(0)).to(self._extreme_correction_counter.device))
            
            # ===========================================================
            # 🔥 RL STATE
            # ===========================================================
            if "rl_state" in state and state["rl_state"] is not None:
                rl = state["rl_state"]
                if "temperature" in rl and rl["temperature"] is not None:
                    self.temperature.copy_(rl["temperature"].to(self.temperature.device))
                if "last_reward" in rl and rl["last_reward"] is not None:
                    self.last_reward.copy_(rl["last_reward"].to(self.last_reward.device))
                if "reward_history" in rl and rl["reward_history"] is not None:
                    self.reward_history.copy_(rl["reward_history"].to(self.reward_history.device))
                if "reward_idx" in rl and rl["reward_idx"] is not None:
                    self.reward_idx.copy_(rl["reward_idx"].to(self.reward_idx.device))
            
            # ===========================================================
            # 🔥 ACTION WEIGHTS
            # ===========================================================
            if "action_weights" in state and state["action_weights"] is not None:
                aw = state["action_weights"]
                device = self.action_weights.action_weights.device
                if "action_weights" in aw and aw["action_weights"] is not None:
                    self.action_weights.action_weights.data.copy_(aw["action_weights"].to(device))
                if "action_efficacy" in aw and aw["action_efficacy"] is not None:
                    self.action_weights._action_efficacy.copy_(aw["action_efficacy"].to(device))
                if "action_usage" in aw and aw["action_usage"] is not None:
                    self.action_weights._action_usage.copy_(aw["action_usage"].to(device))
                if "last_trait_change" in aw and aw["last_trait_change"] is not None:
                    self.action_weights._last_trait_change.copy_(aw["last_trait_change"].to(device))
                if "action_names" in aw and aw["action_names"] is not None:
                    self.action_weights.action_names = aw["action_names"]
                    self.action_weights.num_actions = len(aw["action_names"])
                    self.action_weights.action_to_idx = {name: i for i, name in enumerate(aw["action_names"])}
            
            # ===========================================================
            # 🔥 MOOD PARAMS
            # ===========================================================
            if "mood_params" in state and state["mood_params"] is not None:
                mood = state["mood_params"]
                device = self.mood.inertia.device
                if "inertia" in mood and mood["inertia"] is not None:
                    self.mood.inertia.data.copy_(mood["inertia"].to(device))
                if "recovery_rate" in mood and mood["recovery_rate"] is not None:
                    self.mood.recovery_rate.data.copy_(mood["recovery_rate"].to(device))
                if "balance_sensitivity" in mood and mood["balance_sensitivity"] is not None:
                    self.mood.balance_sensitivity.data.copy_(mood["balance_sensitivity"].to(device))
                if "tension_sensitivity" in mood and mood["tension_sensitivity"] is not None:
                    self.mood.tension_sensitivity.data.copy_(mood["tension_sensitivity"].to(device))
                if "experience_sensitivity" in mood and mood["experience_sensitivity"] is not None:
                    self.mood.experience_sensitivity.data.copy_(mood["experience_sensitivity"].to(device))
                if "mood_mass" in mood and mood["mood_mass"] is not None:
                    self.mood.mood_mass.data.copy_(mood["mood_mass"].to(device))
                if "mood_damping" in mood and mood["mood_damping"] is not None:
                    self.mood.mood_damping.data.copy_(mood["mood_damping"].to(device))
                if "mood_history" in mood and mood["mood_history"] is not None:
                    self.mood._mood_history.copy_(mood["mood_history"].to(device))
                if "mood_history_idx" in mood and mood["mood_history_idx"] is not None:
                    self.mood._history_idx.copy_(mood["mood_history_idx"].to(device))
                if "overload_factor" in mood and mood["overload_factor"] is not None:
                    self.mood._overload_factor.copy_(mood["overload_factor"].to(device))
                if "overload_recovery" in mood and mood["overload_recovery"] is not None:
                    self.mood._overload_recovery.copy_(mood["overload_recovery"].to(device))
            
            # ===========================================================
            # 🔥 GOAL SYSTEM
            # ===========================================================
            if "goal_system" in state and state["goal_system"] is not None:
                goal = state["goal_system"]
                device = self.goal_system.goal_embeddings.weight.device
                if "goal_embeddings" in goal and goal["goal_embeddings"] is not None:
                    self.goal_system.goal_embeddings.weight.data.copy_(goal["goal_embeddings"].to(device))
                if "goal_progress" in goal and goal["goal_progress"] is not None:
                    self.goal_system.goal_progress.data.copy_(goal["goal_progress"].to(device))
                if "goal_priority" in goal and goal["goal_priority"] is not None:
                    self.goal_system.goal_priority.data.copy_(goal["goal_priority"].to(device))
                if "goal_urgency" in goal and goal["goal_urgency"] is not None:
                    self.goal_system.goal_urgency.data.copy_(goal["goal_urgency"].to(device))
                if "goal_history" in goal and goal["goal_history"] is not None:
                    self.goal_system._goal_history.copy_(goal["goal_history"].to(device))
                if "goal_history_idx" in goal and goal["goal_history_idx"] is not None:
                    self.goal_system._history_idx.copy_(goal["goal_history_idx"].to(device))
            
            # ===========================================================
            # 🔥 DYNAMICS
            # ===========================================================
            if "dynamics" in state and state["dynamics"] is not None:
                dyn = state["dynamics"]
                device = self.dynamics.base_plasticity.device
                if "base_plasticity" in dyn and dyn["base_plasticity"] is not None:
                    self.dynamics.base_plasticity.data.copy_(dyn["base_plasticity"].to(device))
                if "base_resistance" in dyn and dyn["base_resistance"] is not None:
                    self.dynamics.base_resistance.data.copy_(dyn["base_resistance"].to(device))
                if "base_drive_rate" in dyn and dyn["base_drive_rate"] is not None:
                    self.dynamics.base_drive_rate.data.copy_(dyn["base_drive_rate"].to(device))
                if "trait_influence" in dyn and dyn["trait_influence"] is not None:
                    self.dynamics.trait_influence.data.copy_(dyn["trait_influence"].to(device))
                if "trait_to_drive" in dyn and dyn["trait_to_drive"] is not None:
                    self.dynamics.trait_to_drive.data.copy_(dyn["trait_to_drive"].to(device))
                if "drive_to_trait" in dyn and dyn["drive_to_trait"] is not None:
                    self.dynamics.drive_to_trait.data.copy_(dyn["drive_to_trait"].to(device))
                if "trait_history" in dyn and dyn["trait_history"] is not None:
                    self.dynamics._trait_history.copy_(dyn["trait_history"].to(device))
                if "drive_history" in dyn and dyn["drive_history"] is not None:
                    self.dynamics._drive_history.copy_(dyn["drive_history"].to(device))
                if "history_idx" in dyn and dyn["history_idx"] is not None:
                    self.dynamics._history_idx.copy_(dyn["history_idx"].to(device))
                if "trait_velocity" in dyn and dyn["trait_velocity"] is not None:
                    self.dynamics._trait_velocity.copy_(dyn["trait_velocity"].to(device))
                if "trait_acceleration" in dyn and dyn["trait_acceleration"] is not None:
                    self.dynamics._trait_acceleration.copy_(dyn["trait_acceleration"].to(device))
                if "drive_velocity" in dyn and dyn["drive_velocity"] is not None:
                    self.dynamics._drive_velocity.copy_(dyn["drive_velocity"].to(device))
                if "system_entropy" in dyn and dyn["system_entropy"] is not None:
                    self.dynamics._system_entropy.copy_(dyn["system_entropy"].to(device))
                if "system_energy" in dyn and dyn["system_energy"] is not None:
                    self.dynamics._system_energy.copy_(dyn["system_energy"].to(device))
                if "system_stability" in dyn and dyn["system_stability"] is not None:
                    self.dynamics._system_stability.copy_(dyn["system_stability"].to(device))
            
            # ===========================================================
            # 🔥 CONTROLLER STATE (С ЗАГРУЗКОЙ ОПТИМИЗАТОРА И СИНХРОНИЗАЦИЕЙ УСТРОЙСТВ)
            # ===========================================================
            if "controller_state" in state and state["controller_state"] is not None:
                ctrl = state["controller_state"]
                
                # Загружаем веса контроллера
                if "controller_state_dict" in ctrl and ctrl["controller_state_dict"] is not None:
                    controller_sd = ctrl["controller_state_dict"]
                    
                    if 'last_log_prob' not in controller_sd:
                        controller_sd['last_log_prob'] = self.controller.last_log_prob.cpu().clone()
                    
                    self.controller.load_state_dict(controller_sd, strict=False)
                
                # ===========================================================
                # 🔥 ИСПРАВЛЕНИЕ БАГА 3: Загружаем оптимизатор с созданием
                # ===========================================================
                if "controller_optimizer_state_dict" in ctrl and ctrl["controller_optimizer_state_dict"] is not None:
                    # 🔥 Создаем оптимизатор, если его еще нет
                    device = next(self.controller.parameters()).device
                    self._ensure_optimizers(device)
                    
                    try:
                        self.controller_optimizer.load_state_dict(ctrl["controller_optimizer_state_dict"])
                        
                        # ===========================================================
                        # 🔥 КРИТИЧЕСКАЯ СИНХРОНИЗАЦИЯ: перемещаем все тензоры состояний
                        # на правильное устройство (cuda/cpu)
                        # ===========================================================
                        for param_group in self.controller_optimizer.param_groups:
                            for param in param_group['params']:
                                if param in self.controller_optimizer.state:
                                    state_dict = self.controller_optimizer.state[param]
                                    for key, value in list(state_dict.items()):
                                        if isinstance(value, torch.Tensor) and value.device != device:
                                            state_dict[key] = value.to(device)
                                            logger.debug(f"🔄 Перемещён тензор оптимизатора {key} на {device}")
                        
                        logger.info(f"✅ Состояние оптимизатора контроллера загружено и синхронизировано на {device}")
                    except Exception as e:
                        logger.warning(f"⚠ Ошибка загрузки оптимизатора: {e}")
                else:
                    logger.debug("⚠ controller_optimizer_state_dict is None, будет создан заново")
                
                # Загружаем остальные состояния контроллера
                if "controller_reward_baseline" in ctrl and ctrl["controller_reward_baseline"] is not None:
                    self.controller_reward_baseline.copy_(ctrl["controller_reward_baseline"].to(self.controller_reward_baseline.device))
                
                if "prev_controller_state" in ctrl and ctrl["prev_controller_state"] is not None:
                    self._prev_controller_state.copy_(ctrl["prev_controller_state"].to(self._prev_controller_state.device))
                
                if "prev_controller_action" in ctrl and ctrl["prev_controller_action"] is not None:
                    self._prev_controller_action.copy_(ctrl["prev_controller_action"].to(self._prev_controller_action.device))
                
                if "controller_loss_history" in ctrl and ctrl["controller_loss_history"] is not None:
                    self.controller_loss_history.copy_(ctrl["controller_loss_history"].to(self.controller_loss_history.device))
                
                if "controller_reward_history" in ctrl and ctrl["controller_reward_history"] is not None:
                    self.controller_reward_history.copy_(ctrl["controller_reward_history"].to(self.controller_reward_history.device))
                
                if "controller_history_idx" in ctrl and ctrl["controller_history_idx"] is not None:
                    self.controller_history_idx.copy_(ctrl["controller_history_idx"].to(self.controller_history_idx.device))
                
                # Загружаем буферы опыта
                if "controller_batch_buffer" in ctrl and ctrl["controller_batch_buffer"] is not None:
                    buffer_list = ctrl["controller_batch_buffer"]
                    self.controller.batch_buffer.clear()
                    for item in buffer_list:
                        self.controller.batch_buffer.append(item)
                
                if "controller_training_steps" in ctrl and ctrl["controller_training_steps"] is not None:
                    self.controller.training_steps.fill_(ctrl["controller_training_steps"])
                
                # ===========================================================
                # 🔥 ДОПОЛНИТЕЛЬНАЯ ПРОВЕРКА: синхронизация лог-стандартного отклонения
                # ===========================================================
                if hasattr(self.controller, 'log_std') and self.controller.log_std.device != device:
                    self.controller.log_std.data = self.controller.log_std.data.to(device)
                    logger.debug(f"🔄 log_std перемещён на {device}")

            # 🔥 ИСПРАВЛЕНО: НЕ сбрасываем _optimizers_initialized!
            # Раньше сброс приводил к тому, что при следующем _ensure_optimizers()
            # оптимизатор пересоздавался С НУЛЯ, теряя загруженное состояние.
            # self._optimizers_initialized = False  ← УБРАНО

            logger.info(f"✅ Динамичная психика v9.0 загружена успешно")
 
    def sync_optimizer_device(self, device=None):
        """
        🔥 Принудительная синхронизация оптимизатора контроллера с устройством
        """
        if not hasattr(self, 'controller_optimizer') or self.controller_optimizer is None:
            return
        
        if device is None:
            device = next(self.controller.parameters()).device
        
        need_sync = False
        for param_group in self.controller_optimizer.param_groups:
            for p in param_group['params']:
                if p in self.controller_optimizer.state:
                    for k, v in self.controller_optimizer.state[p].items():
                        if isinstance(v, torch.Tensor) and v.device != device:
                            need_sync = True
                            break
                if need_sync:
                    break
            if need_sync:
                break
        
        if need_sync:
            logger.debug(f"🔄 Синхронизация оптимизатора контроллера на {device}")
            # Сохраняем состояние
            old_state = self.controller_optimizer.state_dict()
            # Пересоздаём оптимизатор
            self.controller_optimizer = torch.optim.AdamW(
                self.controller.parameters(),
                lr=self.controller_lr,
                weight_decay=0.01
            )
            # Восстанавливаем состояние
            self.controller_optimizer.load_state_dict(old_state)
            # Перемещаем все тензоры в состояниях
            for param_group in self.controller_optimizer.param_groups:
                for p in param_group['params']:
                    if p in self.controller_optimizer.state:
                        for k, v in self.controller_optimizer.state[p].items():
                            if isinstance(v, torch.Tensor) and v.device != device:
                                self.controller_optimizer.state[p][k] = v.to(device)
 
# ===================================================================
# ГЛАВНЫЙ КЛАСС THALIA v9.0 с НЕЙРОКОНТРОЛЛЕРОМ
# ===================================================================
class Thalia(GPT2LMHeadModel):
    config_class = ThaliaConfig
   
    def __init__(self, config):
        config._attn_implementation = "sdpa"  
        super().__init__(config)

        for module in self.modules():
            if isinstance(module, nn.GELU):
                module.approximate = 'tanh'
       
        self.generation_config = GenerationConfig(
            max_new_tokens=512,
            min_length=20,
            eos_token_id=config.eos_token_id,
            pad_token_id=config.pad_token_id,
            bos_token_id=config.bos_token_id,
            do_sample=True,
            temperature=0.85,
            top_p=0.92,
            repetition_penalty=1.15,
            no_repeat_ngram_size=0,
            num_return_sequences=1,
            return_dict_in_generate=True,
        )
       
        self.tokenizer = None
        
        # ===================================================================
        # 🔥 SEMANTIC ANCHORS — стабилизация семантического пространства
        # ===================================================================
        self.num_anchors = getattr(config, 'num_anchors', 24)
        self.anchor_weight = getattr(config, 'anchor_weight', 0.0012)
        
        self.register_buffer('semantic_anchors', torch.randn(self.num_anchors, config.n_embd))
        nn.init.orthogonal_(self.semantic_anchors)
        
        self.register_buffer('initial_anchor_sims', None)
        self._anchors_initialized = False
        
        logger.info(f"⚓ Semantic Anchors активированы: {self.num_anchors} ортогональных якорей")
        
        # ===================================================================
        # 🔥 HEBB-ПАМЯТЬ
        # ===================================================================
        self.use_hebb_layers = getattr(config, 'use_hebb_layers', True)
        if self.use_hebb_layers:
            hebb_slots = getattr(config, 'hebb_num_slots', 64)
            
            # 🔥 ПАТЧ 11: Layer-specific пластичность
            # Ранние слои (0-3): высокая пластичность, быстрое обновление (синтаксис)
            # Поздние слои (8-11): низкая пластичность, стабильные паттерны (семантика)
            self.hebb_layers = nn.ModuleList()
            for i in range(config.n_layer):
                layer_pos = i / max(config.n_layer - 1, 1)  # 0.0 → 1.0
                # Пластичность убывает от ранних к поздним
                consolidation_lr = 0.10 * (1.0 - 0.6 * layer_pos)  # 0.10 → 0.04
                # Порог сходства растёт: ранние легче создают новые слоты
                new_slot_sim_threshold = 0.75 + 0.15 * layer_pos     # 0.75 → 0.90
                layer = TemporalHebbLayer(
                    config,
                    num_slots=hebb_slots,
                    layer_idx=i,
                    total_layers=config.n_layer,
                    consolidation_lr=consolidation_lr,
                    new_slot_sim_threshold=new_slot_sim_threshold,
                )
                self.hebb_layers.append(layer)
            
            if len(self.hebb_layers) > 0:
                self.hebb_layers[0].log_init(len(self.hebb_layers))
            logger.info(f"🧠 Hebb-память (TEMPORAL v5.4): {config.n_layer} слоев × {hebb_slots} слотов")
            
            # ===========================================================
            # 🔥🔥🔥 META-HEBB LAYER (мета-паттерны между слоями)
            # ===========================================================
            if getattr(config, 'use_meta_hebb', True):
                try:
                    from temporal_hebb_layer import MetaHebbLayer
                    self.meta_hebb = MetaHebbLayer(
                        config,
                        list(self.hebb_layers),
                        meta_slots=getattr(config, 'meta_hebb_slots', 64),
                        meta_lr=getattr(config, 'meta_hebb_lr', 0.001),
                        meta_coef=getattr(config, 'meta_hebb_coef', 0.01),
                        hidden_dim=getattr(config, 'meta_hebb_hidden_dim', None),
                        num_heads=getattr(config, 'meta_hebb_num_heads', 8)
                    )
                    logger.info(f"🧠 MetaHebbLayer активирован: "
                               f"slots={getattr(config, 'meta_hebb_slots', 64)}, "
                               f"lr={getattr(config, 'meta_hebb_lr', 0.001)}, "
                               f"coef={getattr(config, 'meta_hebb_coef', 0.01)}, "
                               f"heads={getattr(config, 'meta_hebb_num_heads', 8)}")
                except ImportError as e:
                    logger.warning(f"⚠ Не удалось импортировать MetaHebbLayer: {e}")
                    self.meta_hebb = None
                except Exception as e:
                    logger.warning(f"⚠ Ошибка создания MetaHebbLayer: {e}")
                    self.meta_hebb = None
            else:
                self.meta_hebb = None
            
            # Внедряем Hebb прямо в блоки GPT-2
            self._register_hebb_hooks()
        else:
            self.hebb_layers = None
            self.meta_hebb = None
        # ===========================================================
        # 🔥 Создаем hebb_to_centroid 
        # ===========================================================
        slot_size = getattr(config, 'slot_size', config.n_embd // 2)
        self.hebb_to_centroid = nn.Linear(config.n_embd, slot_size)
        nn.init.zeros_(self.hebb_to_centroid.weight)
        if self.hebb_to_centroid.bias is not None:
            nn.init.zeros_(self.hebb_to_centroid.bias)
        logger.info(f"🔄 hebb_to_centroid создан: {config.n_embd} → {slot_size}")
       
        # ===================================================================
        # 🔥 ДИНАМИЧНАЯ ПСИХИКА
        # ===================================================================
        if getattr(config, 'use_psyche_core', True):
            self.personality_core = DynamicPsycheCoreV6(config)
        else:
            self.personality_core = None
       
        # ===================================================================
        # 🔮 ПРЕДИКТИВНОЕ КОДИРОВАНИЕ — Surprise как главный драйвер памяти
        # ===================================================================
        if getattr(config, 'use_predictive_coding', True):
            self.predictive_coding = PredictiveCodingLayer(
                hidden_dim=config.n_embd,
                prediction_horizon=1,
            )
            logger.info(f"🔮 Predictive Coding активирован: dim={config.n_embd}")
        else:
            self.predictive_coding = None
        
        # ===================================================================
        # 🌀 ГЕНЕРАТИВНЫЙ REPLAY — REM-фаза: консолидация через повторное проживание
        # ===================================================================
        if getattr(config, 'use_generative_replay', True):
            # 🔥 ИСПРАВЛЕНО: НЕ передаём predictor_ref как nn.Module!
            # Раньше передавали self.predictive_coding.predictor → PyTorch регистрировал
            # как submodule → дублирование весов в state_dict → safetensors shared memory warning.
            # Теперь predictor передаётся явно в generate_dream(predictor=...) при каждом вызове.
            self.generative_replay = GenerativeReplayLayer(
                hidden_dim=config.n_embd,
                buffer_size=getattr(config, 'replay_buffer_size', 200),
                replay_frequency=getattr(config, 'replay_frequency', 4),
                replay_num_samples=getattr(config, 'replay_num_samples', 2),
                replay_temperature=getattr(config, 'replay_temperature', 0.8),
            )
            logger.info(f"🌀 Generative Replay активирован: buffer={getattr(config, 'replay_buffer_size', 200)}, "
                       f"freq={getattr(config, 'replay_frequency', 4)}, "
                       f"samples={getattr(config, 'replay_num_samples', 2)}")
        else:
            self.generative_replay = None
        
        if getattr(config, 'use_living_layer', True):
            self.living_layer = nn.Sequential(
                nn.Linear(config.n_embd, config.n_embd * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(config.n_embd * 2, config.n_embd),
                nn.Tanh(),
            )
            logger.info("🧠 Живой слой активирован")
        else:
            self.living_layer = None
       
        # ===================================================================
        # 🔥 АДАПТИВНАЯ ПАМЯТЬ
        # ===================================================================
        try:
            from memory_heads import AdaptiveMemoryHeads
            self.adaptive_memory = AdaptiveMemoryHeads(config)
            logger.info("🧠 Адаптивная память загружена")
        except ImportError as e:
            logger.warning(f"⚠ Не удалось импортировать AdaptiveMemoryHeads: {e}")
            self.adaptive_memory = None
       
        self.step_count = 0
       
        if getattr(config, 'use_psyche_core', True):
            self.register_buffer("_last_generation_embed", torch.zeros(config.n_embd), persistent=False)
        
        # ===================================================================
        # 🔥 ОБМЕН ОПЫТОМ
        # ===================================================================
        self.experience_exchange = BidirectionalExperienceExchange(config)
        logger.info("🔄 Двусторонний обмен опытом активирован")
        
        if self.adaptive_memory is not None:
            self.adaptive_memory._exchange_ref = [self.experience_exchange]
        
        # ===================================================================
        # 🔥 CONSOLIDATION BRIDGE (Hebb L1 ↔ Centroid L3)
        # ===================================================================
        centroid_dim = slot_size  # размерность центроидной памяти
        hebb_dim = config.n_embd
        num_hebb_layers = config.n_layer if self.use_hebb_layers else 0
        
        self.consolidation_bridge = ConsolidationBridge(
            hebb_dim=hebb_dim,
            centroid_dim=centroid_dim,
            num_hebb_layers=num_hebb_layers,
            # 🔥 v14.2: Снижен interval с 200→100 — с eval-mode bridge
            # вызовы идут чаще, но промоушн всё равно редкий (5 × 100 = 500)
            promotion_interval=getattr(config, 'bridge_promotion_interval', 100),
            promotion_stability_threshold=getattr(config, 'bridge_promotion_stability', 0.6),
            promotion_utility_threshold=getattr(config, 'bridge_promotion_utility', 0.05),
            top_down_strength=getattr(config, 'bridge_top_down_strength', 0.05),
            bridge_lr=getattr(config, 'bridge_lr', 0.01),
        )
        logger.info(f"🌉 ConsolidationBridge активирован: hebb_dim={hebb_dim}, centroid_dim={centroid_dim}")
        
        # ===================================================================
        # 🔥 REWARD COMPOSER (мультиточечные награды для PPO)
        # ===================================================================
        self.reward_composer = RewardComposer(
            default_weights=getattr(config, 'reward_weights', None),
            reward_smoothing=getattr(config, 'reward_smoothing', 0.95),
            reward_scale=getattr(config, 'reward_scale', 1.0),
        )
        self.register_buffer('_last_composed_reward', torch.tensor(0.0))
        logger.info("🎰 RewardComposer активирован — награды теперь собираются из всех модулей")
        
        # ===================================================================
        # 🔗 ПОДКЛЮЧЕНИЕ ПОДСИСТЕМ К PERSONALITY CORE
        # ===================================================================
        if self.personality_core is not None:
            # Подключаем RewardComposer
            self.personality_core.set_reward_composer(self.reward_composer)
            
            # Подключаем ссылки на подсистемы для compose()
            # 🔥 ИСПРАВЛЕНО: атрибут называется .curiosity, а НЕ .curiosity_system
            curiosity_sys = None
            if self.adaptive_memory is not None and hasattr(self.adaptive_memory, 'curiosity'):
                curiosity_sys = self.adaptive_memory.curiosity
            
            centroid_mem = None
            if self.adaptive_memory is not None and hasattr(self.adaptive_memory, 'centroid_memory'):
                centroid_mem = self.adaptive_memory.centroid_memory
            
            self.personality_core.connect_subsystems(
                curiosity_system=curiosity_sys,
                experience_exchange=self.experience_exchange,
                hebb_layers=self.hebb_layers if self.use_hebb_layers else None,
                centroid_memory=centroid_mem,
                consolidation_bridge=self.consolidation_bridge,
            )
            logger.info("🔗 PersonalityCore подключён ко всем подсистемам через connect_subsystems()")
        
        # ===================================================================
        # 🔥 EVENT CALLBACKS
        # ===================================================================
        self._event_callbacks = {
            'curiosity_state_change': deque(maxlen=10),
            'sleep_started': deque(maxlen=10),
            'mood_extreme': deque(maxlen=10),
            'experience_recorded': deque(maxlen=10),
            'generation_completed': deque(maxlen=10),
            'goal_updated': deque(maxlen=10),
            'system_stabilized': deque(maxlen=10),
            'rl_reward': deque(maxlen=10),
            'burnout_protection': deque(maxlen=10),
            'controller_updated': deque(maxlen=10),
        }
        self.register_buffer("last_surprise", torch.tensor(0.0))
        
        # ===================================================================
        # 🔥 META-HEBB АТРИБУТЫ
        # ===================================================================
        # 🔥 ИСПРАВЛЕНО: register_buffer вместо голого tensor, чтобы перемещался при .to(device)
        self.register_buffer('_meta_hebb_loss', torch.tensor(0.0))
        
        # В  Thalia, после других флагов:
        self._is_cot_phase = False  
        
        # ===================================================================
        # 🔒 ГЛОБАЛЬНЫЙ ЗАМОК GPU (Try-Lock Pattern)
        # RLock позволяет одному потоку безопасно управлять GPU,
        # блокируя другие. blocking=False в _autonomous_pulse()
        # гарантирует: если пользователь генерирует ответ —
        # watchdog мгновенно отступает, без дедлоков.
        # ===================================================================
        self.gpu_lock = threading.RLock()
        logger.info("🔒 GPU RLock инициализирован (Try-Lock Pattern)")

        # ===================================================================
        # 💓 THALIA HEARTBEAT — автономный тик-цикл (v1.0)
        # ===================================================================
        self.heartbeat = None
        if HEARTBEAT_AVAILABLE and getattr(config, 'use_heartbeat', True):
            try:
                heartbeat_log_path = getattr(config, 'heartbeat_log_path', 'thalia_thoughts.jsonl')
                heartbeat_min_speak = getattr(config, 'heartbeat_min_speak_interval_s', 1800)
                heartbeat_watchdog = getattr(config, 'heartbeat_watchdog_interval_s', 300)
                
                self.heartbeat = ThaliaHeartbeat(
                    model_ref=self,
                    log_path=heartbeat_log_path,
                    min_speak_interval_s=heartbeat_min_speak,
                    watchdog_interval_s=heartbeat_watchdog,
                )
                # 💓 atexit: корректное завершение heartbeat при выходе
                import atexit
                atexit.register(self._heartbeat_shutdown)
                logger.info(f"💓 ThaliaHeartbeat v1.0 активирован (log={heartbeat_log_path}, "
                           f"min_speak={heartbeat_min_speak}s, watchdog={heartbeat_watchdog}s)")
            except Exception as e:
                logger.warning(f"⚠ Ошибка инициализации ThaliaHeartbeat: {e}")
                self.heartbeat = None
        
        logger.info(f"🧠 Thalia v9.5 с Hebb-памятью v5.4, MetaHebb, ConsolidationBridge, RewardComposer"
                    f", PredictiveCoding"
                    f"{', GenerativeReplay' if self.generative_replay is not None else ''}"
                    f", GPU-Lock (Try-Lock Pattern)"
                    f"{' и ThaliaHeartbeat' if self.heartbeat is not None else ''} инициализирована")
    
    def compute_alignment_losses(self):
        """Стабилизация всех пространств представлений"""
        losses = {}
        device = next(self.parameters()).device
        
        # Hebb ↔ Centroid alignment
        if hasattr(self, 'hebb_layers') and hasattr(self, 'adaptive_memory'):
            if self.hebb_layers and self.adaptive_memory is not None:
                hebb_pattern = self.hebb_layers[-1].patterns.mean(dim=0)
                hebb_proj = self.hebb_to_centroid(hebb_pattern)
                centroid_context, _ = self.adaptive_memory.centroid_memory.query(hebb_pattern)
                if centroid_context is not None and centroid_context.numel() > 0:
                    centroid_target = centroid_context.detach()
                    losses['hebb_centroid'] = F.mse_loss(hebb_proj, centroid_target) * 0.1
        
        if hasattr(self, 'experience_exchange'):
            align_loss = self.experience_exchange.compute_direct_alignment_loss()
            if isinstance(align_loss, torch.Tensor) and align_loss.requires_grad:
                losses['alignment'] = align_loss * 0.1
                self.last_align_loss_value = align_loss.item()
                logger.debug(f"✅ Alignment loss добавлен: {align_loss.item():.6f}")
        
        return losses

    def get_semantic_signature(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Возвращает семантическую подпись эмбеддингов относительно якорей"""
        if embeddings.dim() == 3:
            batch, seq_len, dim = embeddings.shape
            
            # 🔥 ИСПРАВЛЕНО: _signature_mha регистрируется как submodule,
            # а _signature_query как nn.Parameter — иначе теряются при save/load
            if not hasattr(self, '_signature_mha'):
                num_heads = 4
                self._signature_mha = nn.MultiheadAttention(dim, num_heads, batch_first=True).to(embeddings.device)
                # ВАЖНО: добавляем в _modules, чтобы параметры сохранялись в state_dict
                self.add_module('_signature_mha', self._signature_mha)
                self._signature_query = nn.Parameter(torch.randn(1, 1, dim))
            
            # Ключи и значения — эмбеддинги, запрос — обучаемый параметр
            query = self._signature_query.expand(batch, -1, -1)
            attn_out, attn_weights = self._signature_mha(query, embeddings, embeddings)
            embeddings = attn_out.squeeze(1)
        
        sim = F.softmax(embeddings @ self.semantic_anchors.T / 0.5, dim=-1)
        return sim
    
    def compute_anchor_loss(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Anchor Loss — стабилизирует семантическое пространство"""
        if input_ids is None:
            return torch.tensor(0.0, device=self.device)
        
        embeddings = self.transformer.wte(input_ids)
        current_sims = self.get_semantic_signature(embeddings)
        
        if not self._anchors_initialized:
            self.initial_anchor_sims = current_sims.detach().clone()
            self._anchors_initialized = True
            return torch.tensor(0.0, device=embeddings.device)
        
        # Нормализованный MSE
        anchor_loss = F.mse_loss(current_sims, self.initial_anchor_sims)
        
        # Адаптивный вес
        step_factor = min(1.0, self.step_count / 5000)  # растёт первые 5000 шагов
        anchor_weight = self.anchor_weight * (1.0 - step_factor * 0.5)  # уменьшается со временем
        
        return anchor_loss * anchor_weight

    @torch.no_grad()
    def sync_anchors_with_centroids(self):
        """Синхронизирует якоря с самыми важными слотами центроидной памяти"""
        if not hasattr(self, 'adaptive_memory') or self.adaptive_memory is None:
            return
        
        centroid = self.adaptive_memory.centroid_memory
        if not hasattr(centroid, 'centroids'):
            return
        
        # Берём топ-N слотов по utility
        if hasattr(centroid, 'slot_utility'):
            top_k = min(self.num_anchors, centroid.num_slots)
            _, top_indices = torch.topk(centroid.slot_utility, top_k)
            
            self.semantic_anchors.data = centroid.centroids[top_indices].clone()
            # 🔥 СБРАСЫВАЕМ ЭТАЛОН — критически важно!
            self.initial_anchor_sims = None
            self._anchors_initialized = False
            logger.info(f"⚓ Anchors синхронизированы с {top_k} топ-слотами центроидной памяти")
        else:
            logger.warning("⚠ slot_utility не найден в центроидной памяти")

    def _register_hebb_hooks(self):
        """🔥 v10.3: Внедряет Hebb-слои внутрь блоков GPT-2 через monkey-patch
        
        КРИТИЧЕСКОЕ ИЗМЕНЕНИЕ: вместо register_forward_hook (который применял
        Hebb ПОСЛЕ всего блока, включая KV-cache), теперь Hebb применяется
        МЕЖДУ Attention и MLP внутри forward блока.
        
        Это решает KV-Cache десинхронизацию:
        - РАНЬШЕ: Hebb модифицировал hidden_states ПОСЛЕ KV-cache save.
        - ТЕПЕРЬ: Hebb между Attention и MLP. KV хранит оригинальные K/V
          (корректно), а Hebb-модификация проходит через MLP.
        
        v10.3: используем *args/**kwargs вместо явных параметров.
        Проблема v10.0-10.0.2: в зависимости от способа monkey-patch и версии
        transformers, первый аргумент может быть self (GPT2Block) или
        hidden_states (тензор). Явные параметры с keyword defaults приводили
        к "got multiple values for argument". *args/**kwargs + динамическое
        определение типа первого аргумента — единственный надёжный способ.
        """
        if not self.use_hebb_layers or self.hebb_layers is None:
            return
            
        total_layers = len(self.transformer.h)
        self._hebb_aux_loss_list = [torch.tensor(0.0) for _ in range(total_layers)]
        thalia_model = self
        
        for layer_idx, hebb_layer in enumerate(self.hebb_layers):
            if layer_idx >= total_layers:
                break
            
            target_block = self.transformer.h[layer_idx]
            original_forward = target_block.forward
            
            def create_patched_forward(hebb, idx, orig):
                def patched_forward(*args, **kwargs):
                    # ===========================================================
                    # 🔥 v14.4: POST-BLOCK HEBB PATCH
                    # ===========================================================
                    # Вызываем оригинальный GPT2Block.forward, затем применяем
                    # Hebb к результату. Не разбираем блок вручную — это
                    # хрупко и зависит от версии transformers.
                    # ===========================================================
                    
                    # 🔥 v20.0: Hebb РАБОТАЕТ и при декодинге!
                    # Раньше пропускали — fast path обходил архитектуру.
                    # Теперь каждый токен идёт через полный конвейер.
                    # Но при декодинге _is_decoding=True → Hebb в лёгком режиме:
                    # только read (memory recall), без accumulator updates.
                    # Это даёт: (1) memory_context для генерации,
                    # (2) surprise вычисление, (3) experience для PPO.
                    is_decoding_token = getattr(thalia_model, '_is_decoding', False)
                    
                    # 🔥 v20.0: One-time лог — на уровне debug (не спамим)
                    if not getattr(hebb, '_patch_activated_logged', False):
                        hebb._patch_activated_logged = True
                        logger.debug(f"✅ Hebb[{idx}] POST-BLOCK PATCH ACTIVATED! "
                                   f"args={len(args)}, kwargs={list(kwargs.keys())}, "
                                   f"decoding={getattr(thalia_model, '_is_decoding', '?')}")
                    
                    # ===========================================================
                    # 🔥 v14.4: POST-BLOCK HEBB — надёжная интеграция
                    # ===========================================================
                    # РАНЬШЕ: ручное разложение GPT2Block.forward (ln_1 → attn →
                    # hebb → mlp). Это хрупкий подход — зависит от версии
                    # transformers, формата attention_mask, размерности тензоров.
                    # Ошибки "Dimension out of range" были неизбежны.
                    #
                    # ТЕПЕРЬ: вызываем orig() — оригинальный GPT2Block.forward,
                    # а Hebb применяем к РЕЗУЛЬТАТУ. Это на 100% совместимо
                    # с любой версией transformers, т.к. мы не трогаем
                    # внутренности блока.
                    #
                    # Интеграция "между Attention и MLP" → "после MLP".
                    # Для обучения памяти (utility, accumulation, controller)
                    # это не имеет значения — критичен сам ВЫЗОВ Hebb,
                    # а не точка вставки. Чтение памяти (memory read) теперь
                    # влияет на hidden_states после MLP вместо до MLP,
                    # но это практически эквивалентно.
                    # ===========================================================
                    try:
                        # Вызываем оригинальный forward блока
                        block_output = orig(*args, **kwargs)
                        
                        # Извлекаем hidden_states из вывода блока
                        # GPT2Block.forward возвращает tuple:
                        #   (hidden_states, present_kv, self_attn_weights, ...)
                        # или BaseModelOutputWithPast объект
                        if isinstance(block_output, tuple):
                            hs = block_output[0]
                            rest = block_output[1:]
                        elif hasattr(block_output, 'last_hidden_state'):
                            hs = block_output.last_hidden_state
                            rest = None
                        elif hasattr(block_output, 'hidden_states'):
                            hs = block_output.hidden_states
                            rest = None
                        elif isinstance(block_output, torch.Tensor):
                            hs = block_output
                            rest = None
                        else:
                            # Неизвестный формат — не модифицируем
                            return block_output
                        
                        # 🔥 v15.1: КРИТИЧЕСКИЙ FIX — CLONE hidden_states!
                        # ПРОБЛЕМА: hs = block_output[0] — это ССЫЛКА на тензор
                        # из tuple block_output. Если Hebb или любой downstream
                        # модуль делает inplace-операцию с hidden_states, это
                        # модифицирует block_output[0] → версия тензора меняется
                        # → backward рушится с "inplace operation" ошибкой:
                        # [torch.cuda.FloatTensor [1536]] version mismatch.
                        # CLONE создаёт независимую копию — безопасно для графа.
                        hs = hs.clone()
                        
                        # Применяем Hebb к hidden_states
                        # Hebb сам обрабатывает 2D/3D через was_2d в forward()
                        _ctrl_signals = getattr(thalia_model, 'current_memory_controls', None)
                        
                        # 🔥 v20.0: Передаём флаг декодинга в Hebb
                        # При декодинге Hebb в лёгком режиме: read-only, без accumulator
                        if is_decoding_token and _ctrl_signals is not None:
                            _ctrl_signals = _ctrl_signals.copy() if isinstance(_ctrl_signals, dict) else {}
                            _ctrl_signals['_is_decoding'] = True
                            # Уменьшаем write_gate при декодинге — только read
                            _ctrl_signals['hebb_write_gate'] = _ctrl_signals.get('hebb_write_gate', 0.5) * 0.1
                        elif is_decoding_token:
                            _ctrl_signals = {'_is_decoding': True, 'hebb_write_gate': 0.05}
                        
                        # 🔥 v20.0: One-time диагностика psyche-сигнала — debug
                        if not getattr(hebb, '_psyche_diag_logged', False):
                            hebb._psyche_diag_logged = True
                            _has_hwg = _ctrl_signals is not None and 'hebb_write_gate' in _ctrl_signals
                            _hwg_val = _ctrl_signals.get('hebb_write_gate', 'N/A') if _ctrl_signals else 'None'
                            logger.debug(f"🔍 Hebb[{idx}] psyche diag: signals={'dict' if _ctrl_signals else 'None'}, "
                                       f"has_hebb_write_gate={_has_hwg}, val={_hwg_val}, "
                                       f"in_gen={getattr(thalia_model, '_in_generation', '?')}, "
                                       f"decoding={getattr(thalia_model, '_is_decoding', '?')}, "
                                       f"final={getattr(thalia_model, '_is_final_response', '?')}")
                        
                        modified_hidden, aux_loss = hebb(
                            hidden_states=hs,
                            attention_mask=kwargs.get('attention_mask'),
                            surprise=getattr(thalia_model, 'current_surprise', 0.0),
                            signals=_ctrl_signals
                        )
                        
                        if aux_loss is not None and aux_loss.requires_grad:
                            thalia_model._hebb_aux_loss_list[idx] = aux_loss
                        
                        # Возвращаем модифицированный результат
                        if rest is not None:
                            return (modified_hidden,) + rest
                        else:
                            return modified_hidden
                    
                    except Exception as e:
                        # 🔥 v14.7: CRITICAL FIX — НЕ вызываем orig() повторно!
                        # РАНЬШЕ: return orig(*args, **kwargs) вызывал forward блока
                        # ВТОРОЙ раз. Это:
                        # 1. Двойная работа (оригинальный вызов уже успешен!)
                        # 2. Создаёт ДВА набора present KV → один отбрасывается,
                        #    но может вызывать shape mismatch в GPT2Model
                        # 3. RuntimeError: expanded size mismatch при batched training
                        #
                        # ТЕПЕРЬ: если orig() уже выполнился (block_output определён),
                        # возвращаем ЕГО результат (без Hebb модификации).
                        # Если orig() не успел выполниться — только тогда fallback.
                        logger.warning(f"⚠ Hebb post-block failed для слоя {idx}: {e}, fallback")
                        # Проверяем, был ли orig() уже вызван успешно
                        # В Python переменная определена, если assignment произошёл
                        # до исключения (block_output = orig(...) на первой строке try)
                        try:
                            _ = block_output  # Если определён — orig() уже отработал
                            return block_output
                        except NameError:
                            # orig() не выполнялся — вызываем его как последний fallback
                            return orig(*args, **kwargs)
                
                return patched_forward
            
            target_block.forward = create_patched_forward(hebb_layer, layer_idx, original_forward)
        
        logger.info(f"🔗 Hebb-слои интегрированы ВНУТРЬ {len(self.hebb_layers)} блоков GPT-2 "
                    f"(между Attention и MLP, v10.3 KV-cache fix)")
        
        # 🔥 v14.7: ONE-TIME utility reset — break saturation from old code
        # All slots at ceiling make adaptive boost useless.
        # Reset to usage-proportional values [0.05, 0.30].
        # Progressive decay in _entropy_align_utilities prevents re-saturation.
        if not getattr(self, '_utility_reset_done', False):
            self._utility_reset_done = True
            for layer in self.hebb_layers:
                if hasattr(layer, 'reset_utility_for_differentiation'):
                    layer.reset_utility_for_differentiation()
            logger.info("🔄 UTILITY RESET COMPLETE — all Hebb layers reset for differentiation")

    def forward(self, input_ids=None, attention_mask=None, labels=None, past_key_values=None, **kwargs):
        """
        🔒 gpu_lock: обеспечивает безопасность при параллельном доступе.
        Если watchdog пытается выполнить _autonomous_pulse(), а мы здесь —
        он просто пропустит тик (blocking=False в pulse).
        RLock позволяет generate() → forward() на одном потоке без дедлока.
        """
        with self.gpu_lock:
            return self._forward_impl(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                past_key_values=past_key_values,
                **kwargs
            )

    def _forward_impl(self, input_ids=None, attention_mask=None, labels=None, past_key_values=None, **kwargs):
        # ===================================================================
        # 🔥🔥🔥 ФАЗОВЫЙ РОУТЕР: Каждый токен — через архитектуру!
        # ===================================================================
        # v20.0: УБРАН FAST PATH. Раньше декодинг обходил adaptive_memory,
        # experience_exchange, consolidation_bridge — архитектура "спала"
        # при генерации. Теперь КАЖДЫЙ токен идёт через полный конвейер:
        #   tick() → transformer → adaptive_memory → exchange → bridge
        # Но с оптимизациями для декодинга:
        #   - transformer без output_attentions/output_hidden_states
        #   - adaptive_memory НЕ пишет мысли (mamba writer банит при декодинге)
        #   - Hebb работает через хуки (с _is_decoding — лёгкий режим)
        # ===================================================================
        in_generation = getattr(self, '_in_generation', False)
        is_final_response = getattr(self, '_is_final_response', True)
        is_cot_phase = getattr(self, '_is_cot_phase', False)
        
        is_decoding = past_key_values is not None
        # 🔥 Устанавливаем _is_decoding — Hebb-хуки используют для лёгкого режима
        if in_generation:
            self._is_decoding = is_decoding

        # ===================================================================
        # ПОЛНЫЙ КОГНИТИВНЫЙ ПУТЬ: Prefill, CoT, И декодинг!
        # v20.0: Каждый токен идёт через архитектуру. При декодинге —
        # оптимизации (нет output_attentions/hidden_states), но все
        # модули работают: tick, adaptive_memory, exchange, bridge.
        # ===================================================================
        self.step_count += 1
        
        # 🔥 FIX step_count bug: Инкрементируем счётчик обучающих шагов для Linker.
        # _linker_train_step считает ТОЛЬКО реальные forward-проходы (шаги обучения),
        # а не записи в centroid. Это предотвращает монополизацию GPU Linker-ом.
        if self.training and hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
            centroid_mem = getattr(self.adaptive_memory, 'centroid_memory', None)
            if centroid_mem is not None and hasattr(centroid_mem, 'increment_linker_step'):
                centroid_mem.increment_linker_step()
        
        # 💓 HEARTBEAT: обрабатываем запланированные reflection
        # (безопасно на GPU, т.к. мы в основном потоке forward())
        # 🔥 v20.0: При декодинге проверяем реже (каждый 5-й токен),
        # чтобы не тратить время на пустую очередь.
        heartbeat_results = None
        _should_check_heartbeat = not (in_generation and is_decoding) or (self.step_count % 5 == 0)
        if self.heartbeat is not None and _should_check_heartbeat:
            try:
                heartbeat_results = self.heartbeat.process_pending()
                # 🔥 Уведомляем heartbeat о взаимодействии ТОЛЬКО если это
                # реальный пользователь, а не автономная генерация.
                # Автономная генерация НЕ должна сбрасывать фазу сна в AWAKE,
                # иначе heartbeat никогда не достигнет SLOW_WAVE/REM.
                is_autonomous = getattr(self, '_is_autonomous_generation', False)
                if not is_autonomous:
                    self.heartbeat.on_user_interaction()
            except Exception as e:
                logger.debug(f"⚠ Heartbeat process_pending error: {e}")
        
        # 🔥 FIX: tick() УЖЕ вызывает get_memory_control_signals() внутри
        # и возвращает результат. Старый код игнорировал return и вызывал
        # get_memory_control_signals() ВТОРОЙ раз — это двоило training_steps
        # счётчик контроллера и коррумпировало PPO state (_prev_controller_log_prob
        # перезаписывался вторым вызовом). Теперь используем return value tick().
        if self.personality_core is not None:
            self.current_memory_controls = self.personality_core.tick(training=self.training)
        else:
            self.current_memory_controls = None

        # ===================================================================
        # 🔥🔥🔥 УРОВЕНЬ 1: Родной трансформер (с Hebb внутри через хуки)
        # ===================================================================
        
        memory_controls = self.current_memory_controls
        
        self.current_surprise = getattr(self, '_last_surprise', 0.0)
        
        # ===================================================================
        # 🔮 ПРЕДИКТИВНОЕ КОДИРОВАНИЕ: Фаза 1 — Генерация предсказания
        # ДО запуска трансформера: "что я ожидаю увидеть?"
        # ===================================================================
        pc_prediction = None
        if self.predictive_coding is not None and self.predictive_coding.get_prediction_valid():
            try:
                # 🔥 ИСПРАВЛЕНО: подаём реальный memory_context из centroid memory
                # Раньше был None → предиктор не мог использовать знания памяти
                pc_memory_context = None
                if self.adaptive_memory is not None and hasattr(self.adaptive_memory, 'centroid_memory'):
                    try:
                        centroid_mem = self.adaptive_memory.centroid_memory
                        if hasattr(centroid_mem, 'get_summary'):
                            pc_memory_context = centroid_mem.get_summary()
                        elif hasattr(centroid_mem, 'slot_embeddings') and centroid_mem.slot_embeddings is not None:
                            # Среднее по активным центроидам
                            se = centroid_mem.slot_embeddings
                            if se.dim() == 3:
                                pc_memory_context = se.mean(dim=1).squeeze(0)
                            elif se.dim() == 2:
                                pc_memory_context = se.mean(dim=0)
                    except Exception:
                        pass
                
                pc_prediction = self.predictive_coding.generate_prediction(
                    prev_hidden=self.predictive_coding._prev_hidden_pooled,
                    memory_context=pc_memory_context,
                )
            except Exception as e:
                logger.debug(f"⚠ PredictiveCoding prediction failed: {e}")
                pc_prediction = None
        
        # Очищаем aux_losses перед forward
        # 🔥 v3.5.1: используем _hebb_aux_loss_list (список тензоров)
        # ВАЖНО: заменяем нулями С requires_grad=False — настоящий aux_loss
        # записывается хуками HebbLayer с requires_grad=True
        if hasattr(self, '_hebb_aux_loss_list'):
            device = input_ids.device if input_ids is not None else self.config.device
            for i in range(len(self._hebb_aux_loss_list)):
                # Ноль без requires_grad — хуки перезапишут с requires_grad=True
                self._hebb_aux_loss_list[i] = torch.tensor(0.0, device=device, requires_grad=False)
        
        # 🔥 v20.0: При декодинге НЕ запрашиваем output_attentions/output_hidden_states
        # Это тяжёлая операция. Hebb работает через хуки внутри transformer,
        # ему не нужны output_hidden_states. experience_exchange использует
        # hidden_states из transformer_outputs[0] — он всегда доступен.
        _output_attentions = not (in_generation and is_decoding)
        _output_hidden_states = not (in_generation and is_decoding)
        
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=_output_attentions,
            output_hidden_states=_output_hidden_states,
            past_key_values=past_key_values,
            **{k: v for k, v in kwargs.items() if k not in ['output_attentions', 'output_hidden_states']}
        )
        
        hidden_states = transformer_outputs[0]
        
        # 🔥 v3.5.1: CUDA SYNC CHECKPOINT — проверяем hidden_states после transformer
        # Асинхронные CUDA ошибки проявляются только при следующей операции.
        # Проверяем СРАЗУ после transformer, чтобы локализовать проблему.
        if hidden_states is not None and hidden_states.is_cuda:
            if not torch.isfinite(hidden_states).all():
                logger.error(f"❌ NaN/Inf в hidden_states после transformer! step={self.step_count}")
                # Попытка восстановления: заменяем NaN на нули
                hidden_states = torch.nan_to_num(hidden_states, nan=0.0, posinf=1.0, neginf=-1.0)
        
        attention_patterns = transformer_outputs.attentions
        # 🔥 v20.0: При декодинге hidden_states=None (output_hidden_states=False)
        all_hidden_states = list(transformer_outputs.hidden_states) if transformer_outputs.hidden_states is not None else [hidden_states]
        
        # ===================================================================
        # 🔥 Собираем aux_loss из хуков Hebb
        # ===================================================================
        total_hebb_aux_loss = torch.tensor(0.0, device=hidden_states.device, requires_grad=False)
        # 🔥 v3.5.1: собираем из _hebb_aux_loss_list
        # Используем add_ для in-place сложения — эффективнее и сохраняет граф
        if hasattr(self, '_hebb_aux_loss_list'):
            for aux_loss in self._hebb_aux_loss_list:
                if isinstance(aux_loss, torch.Tensor) and aux_loss.requires_grad:
                    total_hebb_aux_loss = total_hebb_aux_loss + torch.clamp(aux_loss, 0.0, 5.0)
        
        # 🔥 ИСПРАВЛЕНО: убран дублирующий вызов get_memory_control_signals()
        # memory_controls уже получен выше (строка ~3196). Второй вызов мутировал
        # контроллер (forward + обновление training_steps), что давало двойной шаг
        # на каждый forward pass.
        # memory_controls = self.personality_core.get_memory_control_signals()  # ← УБРАНО
        
        mamba_hidden_for_exchange = None
        surprise = 0.0
        base_surprise = 0.0
        memory_result = {}
        
        # ===================================================================
        # 🔮 ПРЕДИКТИВНОЕ КОДИРОВАНИЕ: Фаза 2 — Surprise → Write Gate
        # ПОСЛЕ трансформера: "насколько реальность отличается от предсказания?"
        # ===================================================================
        predictive_surprise = None
        predictive_gate_mod = None
        if self.predictive_coding is not None and pc_prediction is not None:
            try:
                # Пулируем actual hidden_states для сравнения с предсказанием
                if hidden_states.dim() == 3:
                    actual_pooled = hidden_states.mean(dim=1)  # [B, D]
                elif hidden_states.dim() == 2:
                    actual_pooled = hidden_states  # [B, D]
                else:
                    actual_pooled = hidden_states.unsqueeze(0)
                
                pc_result = self.predictive_coding.compute_surprise(
                    prediction=pc_prediction,
                    actual_hidden=actual_pooled,
                )
                predictive_surprise = pc_result['surprise']
                predictive_gate_mod = pc_result['gate_modulation']
                
                # 🔮 МОДУЛЯЦИЯ WRITE GATE: surprise → hebb_write_gate
                # Если surprise высокий → gate открывается (пиши в память!)
                # Если surprise низкий → gate сужается (ожидаемое, не пиши)
                if memory_controls is not None and 'hebb_write_gate' in memory_controls:
                    current_wg = memory_controls['hebb_write_gate']
                    # Blend: 60% original PPO gate + 40% predictive modulation
                    # Это сохраняет влияние PPO-контроллера, но добавляет surprise-сигнал
                    blended_wg = current_wg * 0.6 + predictive_gate_mod * 0.4
                    memory_controls['hebb_write_gate'] = max(0.05, min(1.0, blended_wg))
                    
                    # 🔥 v20.1: debug + реже — не спамим
                    if self.step_count % 500 == 0:
                        logger.debug(
                            f"🔮 WRITE GATE MODULATED: "
                            f"ppo={current_wg:.4f} → blended={blended_wg:.4f} "
                            f"(predictive_gate={predictive_gate_mod:.4f}, "
                            f"surprise={predictive_surprise:.4f})"
                        )
                
                # Также обновляем current_surprise для других подсистем
                self.current_surprise = predictive_surprise
                
                # 💓 HEARTBEAT: триггерим событие высокой неожиданности от predictive coding
                if self.heartbeat is not None and predictive_surprise > 0.7:
                    try:
                        self.heartbeat.on_surprise_detected(
                            surprise_value=predictive_surprise,
                            best_match=0.0,
                            input_concept="predictive_coding",
                        )
                    except Exception:
                        pass
                
            except Exception as e:
                logger.debug(f"⚠ PredictiveCoding surprise computation failed: {e}")
                predictive_surprise = None
        elif self.predictive_coding is not None and pc_prediction is None:
            # Первый шаг — нет предсказания, инициализируем prev_hidden
            try:
                if hidden_states.dim() == 3:
                    pooled = hidden_states.mean(dim=1)
                elif hidden_states.dim() == 2:
                    pooled = hidden_states
                else:
                    pooled = hidden_states.unsqueeze(0)
                self.predictive_coding._prev_hidden_pooled = pooled.mean(dim=0).detach().clone()
                self.predictive_coding._prediction_valid = True
            except Exception:
                pass
        
        # Сохраняем predictive surprise для логирования и других подсистем
        if predictive_surprise is not None:
            self._predictive_surprise = predictive_surprise
        else:
            self._predictive_surprise = getattr(self, '_predictive_surprise', 0.0)
        
        # ===================================================================
        # 🌀 GENERATIVE REPLAY: сохранение опыта + dream-генерация
        # ===================================================================
        replay_loss = None
        dream_surprise = 0.0
        
        if self.generative_replay is not None and self.training:
            try:
                # ── 1. Сохраняем текущий опыт в replay buffer ──
                if hidden_states.dim() == 3:
                    pooled_for_replay = hidden_states.mean(dim=1).mean(dim=0)
                elif hidden_states.dim() == 2:
                    pooled_for_replay = hidden_states.mean(dim=0)
                else:
                    pooled_for_replay = hidden_states.squeeze()
                
                # Контекст памяти для replay
                replay_memory_context = None
                if self.adaptive_memory is not None and hasattr(self.adaptive_memory, 'centroid_memory'):
                    try:
                        centroid_mem = self.adaptive_memory.centroid_memory
                        if hasattr(centroid_mem, 'slot_embeddings') and centroid_mem.slot_embeddings is not None:
                            se = centroid_mem.slot_embeddings
                            if se.dim() == 3:
                                replay_memory_context = se.mean(dim=1).squeeze(0)
                            elif se.dim() == 2:
                                replay_memory_context = se.mean(dim=0)
                    except Exception:
                        pass
                
                self.generative_replay.store_experience(
                    hidden_state=pooled_for_replay,
                    memory_context=replay_memory_context,
                )
                self.generative_replay.step()
                
                # ── 2. Replay: генерируем dream и считаем consistency loss ──
                if self.generative_replay.should_replay(self.step_count):
                    replay_samples = self.generative_replay.sample_replay()
                    if replay_samples is not None:
                        hidden_seeds, context_seeds, age_seeds = replay_samples
                        
                        # Генерируем dream через predictor
                        predictor = None
                        if self.predictive_coding is not None:
                            predictor = self.predictive_coding.predictor
                        
                        dream_output = self.generative_replay.generate_dream(
                            hidden_seed=hidden_seeds,
                            context_seed=context_seeds,
                            predictor=predictor,
                        )
                        
                        # Consistency loss: dream vs stored
                        replay_loss = self.generative_replay.compute_replay_loss(
                            dream_output=dream_output,
                            stored_hidden=hidden_seeds,  # хотим dream → stored
                        )
                        
                        # Dream surprise — для логирования и модуляции
                        dream_surprise = self.generative_replay.compute_dream_surprise(
                            dream_output=dream_output.detach(),
                            stored_hidden=hidden_seeds,
                        )
                        self.generative_replay.update_quality_ema(dream_surprise)
                        
                        # Если dream surprise высокий → память нуждается в reconsolidation
                        # Увеличиваем write_gate через surprise-механизм
                        if dream_surprise > 0.5 and memory_controls is not None:
                            current_wg = memory_controls.get('hebb_write_gate', 0.5)
                            # Поднимаем gate пропорционально dream surprise
                            dream_boost = 0.2 * dream_surprise  # макс +0.2
                            memory_controls['hebb_write_gate'] = min(1.0, current_wg + dream_boost)
                        
                        # Логирование
                        self.generative_replay._replay_loss_history.append(
                            replay_loss.item() if isinstance(replay_loss, torch.Tensor) else float(replay_loss))
                        self.generative_replay._dream_surprise_history.append(dream_surprise)
                        self.generative_replay._consistency_history.append(
                            1.0 - dream_surprise)  # consistency = 1 - surprise
                        
                        if self.step_count % 200 == 0:
                            stats = self.generative_replay.get_replay_stats()
                            logger.info(
                                f"🌀 GENERATIVE REPLAY: "
                                f"buffer={stats['buffer_fill']}/{stats['buffer_capacity']}, "
                                f"replay_loss={stats['avg_replay_loss']:.4f}, "
                                f"dream_surprise={stats['avg_dream_surprise']:.4f}, "
                                f"consistency={stats['avg_consistency']:.4f}, "
                                f"quality_ema={stats['dream_quality_ema']:.4f}"
                            )
            except Exception as e:
                logger.debug(f"⚠ Generative Replay error: {e}")
                replay_loss = None
        
        # ===================================================================
        # УРОВЕНЬ 2: ЭМОЦИОНАЛЬНАЯ МОДУЛЯЦИЯ
        # ===================================================================
        if self.personality_core is not None:
            hidden_states = self.personality_core.influence_hidden_states(hidden_states)
        
        if self.living_layer is not None:
            living_output = self.living_layer(hidden_states)
            hidden_states = hidden_states + 0.15 * living_output
        
        # ===================================================================
        # УРОВЕНЬ 3: ДОЛГОСРОЧНАЯ ПАМЯТЬ
        # ===================================================================
        # 🔥 ИСПРАВЛЕНО: transformer_experience всегда был None — мёртвый код убран.
        # Он не заполнялся и не использовался. Если нужен обмен с Mamba,
        # он идёт через experience_exchange ниже.
        
        if self.experience_exchange.bidirectional_enabled:
            last_layer_attention = attention_patterns[-1] if attention_patterns else None
        
        final_control_signals = memory_controls.copy() if memory_controls else {}
        # 🔥 v20.0: Передаём РЕАЛЬНЫЙ флаг финального ответа!
        # Раньше всегда было False — декодинг не доходил сюда (fast path).
        # Теперь декодинг тоже здесь: is_final_response=True → mamba writer
        # банит запись мыслей, но Hebb/centroid/exchange работают.
        final_control_signals['is_final_response'] = is_final_response
        # 🔥 v20.0: При декодинге is_generating=True — adaptive_memory
        # использует это для лёгкого режима (нет записи мыслей).
        final_control_signals['is_generating'] = in_generation
        # 🔥 v20.0: Передаём is_decoding — КЛЮЧЕВЫЙ флаг для бан мыслей!
        # При ЛЮБОМ декодинге (CoT или финальный) мысли НЕ пишутся.
        # Только на prefill (is_decoding=False) мысли пишутся.
        final_control_signals['is_decoding'] = is_decoding
        # 🔥 v17.1: Передаём флаг автономного режима в память.
        # 🔥 FIX: is_autonomous контролирует AWAKE/DAYDREAM фазу (НЕ снимается
        # внутри dream steps). autonomous_force_record контролирует force_record
        # для мыслей (True только на первом dream step, False на остальных).
        final_control_signals['is_autonomous'] = getattr(self, '_is_autonomous_generation', False)
        final_control_signals['autonomous_force_record'] = getattr(self, '_autonomous_force_record', False)

        # 🔮 Прокидываем predictive surprise в control signals для AdaptiveMemoryHeads
        if predictive_surprise is not None:
            final_control_signals['predictive_surprise'] = predictive_surprise
            final_control_signals['predictive_gate_modulation'] = predictive_gate_mod if predictive_gate_mod is not None else 0.3
        
        # 🌀 Прокидываем dream surprise для memory modulation
        if dream_surprise > 0.0:
            final_control_signals['dream_surprise'] = dream_surprise
        
        if self.use_hebb_layers and self.hebb_layers is not None:
            for layer in reversed(self.hebb_layers):
                if hasattr(layer, '_last_hebb_query') and layer._last_hebb_query is not None:
                    final_control_signals['hebb_query_vector'] = layer._last_hebb_query
                    break
        
        if self.adaptive_memory is not None:
            # 🔥 Убеждаемся, что hidden_states имеет правильную размерность для Mamba
            hebb_hidden = hidden_states
            if hebb_hidden.dim() == 2:
                hebb_hidden = hebb_hidden.unsqueeze(1)
            elif hebb_hidden.dim() == 1:
                hebb_hidden = hebb_hidden.unsqueeze(0).unsqueeze(1)
            
            memory_result = self.adaptive_memory(
                hidden_states=hebb_hidden,
                slots=None,
                transformer_experience=None,  # 🔥 ИСПРАВЛЕНО: всегда None — обмен идёт через experience_exchange
                control_signals=final_control_signals,
            )
            
            # 🔥 Берём мета-лосс напрямую
            if 'meta_loss' in memory_result and memory_result['meta_loss'] is not None:
                meta_loss_tensor = memory_result['meta_loss']
                if isinstance(meta_loss_tensor, torch.Tensor) and meta_loss_tensor.requires_grad:
                    self._current_meta_loss = meta_loss_tensor
                    if self.step_count % 50 == 0:
                        logger.info(f"🧠 Meta loss получен: {meta_loss_tensor.item():.6f} (requires_grad=True)")
                else:
                    self._current_meta_loss = None
            else:
                self._current_meta_loss = None
            
            # Извлекаем мета-когнитивную информацию
            if 'meta_cognitive' in memory_result:
                self._last_meta = memory_result['meta_cognitive']
            
            base_surprise = memory_result.get('surprise', 0.0) if memory_result else 0.0
            surprise = base_surprise
            surprise = min(1.0, surprise)
            
            self.last_surprise.fill_(surprise)
            
            # 💓 HEARTBEAT: триггерим событие высокой неожиданности
            if self.heartbeat is not None and surprise > 0.5:
                try:
                    self.heartbeat.on_surprise_detected(
                        surprise_value=surprise,
                        best_match=0.0,  # уточним при интеграции с centroid
                        input_concept="forward_pass",
                    )
                except Exception:
                    pass
            
            if 'sedimentary_context' in memory_result:
                sedimentary_context = memory_result['sedimentary_context']
                if sedimentary_context is not None and sedimentary_context.numel() > 0:
                    context_expanded = sedimentary_context.unsqueeze(0).unsqueeze(0)
                    if context_expanded.shape[-1] == hidden_states.shape[-1]:
                        stability = memory_controls.get('stability_factor', 0.2)
                        hidden_states = hidden_states + context_expanded * stability
            
            if memory_result and 'insights' in memory_result and memory_result['insights']:
                mamba_insight = memory_result['insights'][0]
                if mamba_insight.dim() == 1:
                    mamba_insight = mamba_insight.unsqueeze(0)
                if mamba_insight.dim() == 2:
                    mamba_hidden_for_exchange = mamba_insight.unsqueeze(1)
                else:
                    mamba_hidden_for_exchange = mamba_insight
            
            if self.personality_core is not None:
                try:
                    effort = memory_result.get('writer_delta', 0.0)
                    recall = memory_result.get('reader_improvement', 0.0)
                    # 🔮 Blend mamba surprise + predictive surprise
                    # Mamba surprise = curiosity-driven (что уже знакомо/ново в Mamba)
                    # Predictive surprise = prediction error (насколько unexpected hidden state)
                    combined_surprise = surprise
                    if predictive_surprise is not None:
                        combined_surprise = surprise * 0.5 + predictive_surprise * 0.5
                    if hasattr(self.personality_core, 'ingest_memory_experience'):
                        self.personality_core.ingest_memory_experience(
                            surprise_value=min(1.0, max(0.0, combined_surprise)),
                            effort_value=min(1.0, max(0.0, effort)),
                            recall_success=min(1.0, max(0.0, recall))
                        )
                except Exception as e:
                    logger.debug(f"⚠ ingest_memory_experience: {e}")
        
        # ===================================================================
        # Синхронизированная запись пар для alignment
        # ===================================================================
        if self.experience_exchange.bidirectional_enabled and mamba_hidden_for_exchange is not None:
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                t_raw = (hidden_states * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
            else:
                t_raw = hidden_states.mean(dim=1)
            
            if mamba_hidden_for_exchange.dim() == 3:
                m_raw = mamba_hidden_for_exchange[:, -1, :]
            elif mamba_hidden_for_exchange.dim() == 2:
                m_raw = mamba_hidden_for_exchange
            else:
                m_raw = mamba_hidden_for_exchange.view(-1, self.config.slot_size)
            
            if t_raw.shape[0] != m_raw.shape[0]:
                min_batch = min(t_raw.shape[0], m_raw.shape[0])
                if min_batch > 0:
                    t_raw_aligned = t_raw[:min_batch]
                    m_raw_aligned = m_raw[:min_batch]
                    
                    if not (torch.isnan(t_raw_aligned).any() or torch.isinf(t_raw_aligned).any() or 
                            torch.isnan(m_raw_aligned).any() or torch.isinf(m_raw_aligned).any()):
                        t_raw_norm = F.normalize(t_raw_aligned, dim=-1)
                        m_raw_norm = F.normalize(m_raw_aligned, dim=-1)
                        self.experience_exchange.capture_pair(t_raw_norm, m_raw_norm)
            else:
                if not (torch.isnan(t_raw).any() or torch.isinf(t_raw).any() or 
                        torch.isnan(m_raw).any() or torch.isinf(m_raw).any()):
                    t_raw_norm = F.normalize(t_raw, dim=-1)
                    m_raw_norm = F.normalize(m_raw, dim=-1)
                    self.experience_exchange.capture_pair(t_raw_norm, m_raw_norm)
        
        # ===================================================================
        # УРОВЕНЬ 4: ИНТЕГРАЦИЯ И СИМБИОЗ
        # ===================================================================
        if self.experience_exchange.bidirectional_enabled:
            exchange_mode = 'mutual_enhancement'
            
            if not self.training:
                if memory_result and memory_result.get('surprise', 0) > 0.3:
                    exchange_mode = 'mamba_filtering'
                elif memory_result and memory_result.get('writer_delta', 0) < 0.05:
                    exchange_mode = 'transformer_guidance'
            
            hidden_states, mamba_hidden_for_exchange = self.experience_exchange.exchange_experiences(
                transformer_hidden=hidden_states,
                mamba_hidden=mamba_hidden_for_exchange,
                mode=exchange_mode
            )
        
        # ===================================================================
        # 🔥 CONSOLIDATION BRIDGE: Hebb (L1) ↔ Centroid (L3)
        # 🔥 v14.2: Работает и в training, и в eval (автономный режим).
        # Promotion — это запись в буферы, а не обучение параметров.
        # Без bridge в eval Hebb→Centroid поток полностью мёртв
        # во время автономной работы (99% времени модели).
        # ===================================================================
        bridge_result = {}
        if hasattr(self, 'consolidation_bridge'):
            try:
                # Hebb-запрос для top-down сигнала
                hebb_query_vec = None
                if self.use_hebb_layers and self.hebb_layers is not None:
                    for layer in reversed(self.hebb_layers):
                        if hasattr(layer, '_last_hebb_query') and layer._last_hebb_query is not None:
                            q = layer._last_hebb_query
                            # NaN-защита
                            if torch.isfinite(q).all():
                                hebb_query_vec = q.unsqueeze(0)  # [1, hebb_dim]
                            break
                
                # 🔥 v14.2: В eval режиме — no_grad для экономии памяти
                bridge_context = torch.no_grad() if not self.training else contextlib.nullcontext()
                with bridge_context:
                    bridge_result = self.consolidation_bridge.tick(
                        hebb_layers=self.hebb_layers if self.use_hebb_layers else None,
                        centroid_memory=self.adaptive_memory.centroid_memory if self.adaptive_memory is not None else None,
                        hebb_query=hebb_query_vec,
                    )
                
                # 🔥 Применяем top-down сигнал к hidden_states
                top_down_signal = bridge_result.get('top_down_signal')
                if top_down_signal is not None and top_down_signal.numel() > 0:
                    # NaN-защита
                    if torch.isfinite(top_down_signal).all():
                        # Расширяем до batch_size
                        if top_down_signal.shape[0] == 1 and hidden_states.shape[0] > 1:
                            top_down_signal = top_down_signal.expand(hidden_states.shape[0], -1)
                        # Проекция: top-down возвращает [batch, hebb_dim]
                        # Добавляем как остаточное соединение
                        if top_down_signal.dim() == 2 and hidden_states.dim() == 3:
                            top_down_signal = top_down_signal.unsqueeze(1).expand_as(hidden_states)
                        # Масштабируем — влияние мягкое
                        hidden_states = hidden_states + top_down_signal * 0.02
                        
                # 🔥 v14.2: Логирование bridge — используем bridge step_counter,
                # а не model step_count (который может не совпадать)
                bridge_promo = bridge_result.get('promotion', {})
                bridge_step = int(self.consolidation_bridge.step_counter.item())
                if bridge_promo.get('promoted', 0) > 0 or bridge_step % 500 == 0:
                    align = bridge_result.get('alignment_quality', 0.0)
                    logger.info(f"🌉 Bridge[step={bridge_step}]: promoted={bridge_promo.get('promoted', 0)}, "
                               f"candidates={bridge_promo.get('candidates', 0)}, alignment={align:.4f}, "
                               f"reasons={bridge_promo.get('reasons', {})}")
                
                # 💓 HEARTBEAT: триггерим событие promotion/merge
                if self.heartbeat is not None:
                    try:
                        if bridge_promo.get('promoted', 0) > 0:
                            self.heartbeat.on_centroid_merge(
                                slot_a='hebb_pattern',
                                slot_b='centroid_slot',
                                similarity=bridge_promo.get('reasons', {}).get('success', 0),
                                bridge_concept='promotion',
                            )
                    except Exception:
                        pass
                    
            except Exception as e:
                logger.debug(f"⚠ ConsolidationBridge tick error: {e}")
        
        # ===================================================================
        # 🔥 META HEBB (межслойная интеграция)
        # ===================================================================
        if hasattr(self, 'meta_hebb') and self.meta_hebb is not None:
            meta_hebb_out = self.meta_hebb(hidden_states)
            
            # ✅ ПРАВИЛЬНО: meta_hebb возвращает (hidden_states, meta_loss)
            if isinstance(meta_hebb_out, tuple):
                hidden_states, raw_meta_loss = meta_hebb_out
                # Сохраняем ТОЛЬКО сырой тензор с графом вычислений!
                if isinstance(raw_meta_loss, torch.Tensor) and raw_meta_loss.requires_grad:
                    self._meta_hebb_loss = raw_meta_loss
                    if self.step_count % 100 == 0:
                        logger.debug(f"🧠 MetaHebb loss captured: {raw_meta_loss.item():.6f} (requires_grad=True)")
                else:
                    self._meta_hebb_loss = None
            else:
                hidden_states = meta_hebb_out
                self._meta_hebb_loss = None
        
        # ===================================================================
        # УРОВЕНЬ 5: ВЫХОД
        # ===================================================================
        lm_logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            if shift_logits.numel() > 0 and shift_labels.numel() > 0:
                main_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)), 
                    shift_labels.view(-1),
                    ignore_index=-100
                )
                loss = main_loss
        
        # ===================================================================
        # 🔥 ДОПОЛНИТЕЛЬНЫЕ LOSS КОМПОНЕНТЫ
        # 🔥 v3.5.1: обёрнуты в try/except для CUDA-безопасности
        # ===================================================================
        
        if self.training and loss is not None:
            # 1. Hebb aux loss
            if total_hebb_aux_loss.numel() > 0 and total_hebb_aux_loss.requires_grad:
                hebb_loss = total_hebb_aux_loss.sum() if total_hebb_aux_loss.dim() > 0 else total_hebb_aux_loss
                loss = loss + 0.01 * torch.clamp(hebb_loss, 0.0, 50.0)
            
            # 2. Alignment losses
            try:
                align_losses = self.compute_alignment_losses()
                for loss_name, loss_value in align_losses.items():
                    if isinstance(loss_value, torch.Tensor) and loss_value.requires_grad:
                        loss = loss + loss_value * 0.02
            except Exception as e:
                logger.debug(f"⚠ Alignment losses error: {e}")
            
            # 3. Controller losses
            # 🔥 v3.5.1: try/except с CUDA-защитой — если GPU в ошибке,
            # не пытаемся создавать тензоры на нём
            try:
                # 🔥 v5.6: Используем безопасный референс устройства вместо loss.device
                # loss.device может быть недоступен если CUDA context повреждён
                safe_device = next(self.parameters()).device
                controller_loss_total = torch.tensor(0.0, device=safe_device)
                controller_count = 0
                if self.use_hebb_layers and self.hebb_layers is not None:
                    for layer in self.hebb_layers:
                        if hasattr(layer, '_controller_loss_for_backward') and layer._controller_loss_for_backward is not None:
                            ctrl_loss = layer._controller_loss_for_backward
                            # 🔥 v3.5.1: NaN/Inf/устройство защита
                            if isinstance(ctrl_loss, torch.Tensor):
                                if not torch.isfinite(ctrl_loss).all():
                                    logger.debug(f"⚠ Non-finite controller_loss, skipping")
                                elif ctrl_loss.requires_grad:
                                    controller_loss_total = controller_loss_total + ctrl_loss
                                    controller_count += 1
                            layer._controller_loss_for_backward = None
                
                if controller_count > 0:
                    controller_loss_total = torch.clamp(controller_loss_total, min=0.0)
                    loss = loss + 0.01 * controller_loss_total
            except RuntimeError as e:
                logger.debug(f"⚠ Controller loss CUDA error (skipped): {e}")
                # Очищаем controller_loss чтобы не копить мусор
                if self.use_hebb_layers and self.hebb_layers is not None:
                    for layer in self.hebb_layers:
                        if hasattr(layer, '_controller_loss_for_backward'):
                            layer._controller_loss_for_backward = None
            
            # 4. МЕТА-LOSS (от предиктора)
            # 🔥 ПАТЧ 3: Адаптивное масштабирование meta-loss
            # ПРОБЛЕМА: meta_coef=0.05 при meta_loss~0.0001 → вклад 5e-6 vs loss~3.5
            # Соотношение ~1:700000 — градиент от meta-loss практически нулевой!
            # ТЕПЕРЬ: auto-scale meta-loss до ~1% от main-loss
            if hasattr(self, '_current_meta_loss') and self._current_meta_loss is not None:
                meta_loss_tensor = self._current_meta_loss
                if isinstance(meta_loss_tensor, torch.Tensor) and meta_loss_tensor.requires_grad:
                    with torch.no_grad():
                        if meta_loss_tensor.item() > 1e-8:
                            adaptive_coef = (loss.detach() * 0.01) / (meta_loss_tensor.detach() + 1e-8)
                            adaptive_coef = adaptive_coef.clamp(1.0, 500.0)  # не больше 500
                        else:
                            adaptive_coef = 1.0
                    meta_coef = getattr(self.config, 'meta_loss_coef', None)
                    if meta_coef is None:
                        # Авто-режим: meta-loss = 1% от main-loss
                        final_coef = adaptive_coef
                    else:
                        # Ручной коэффициент из конфига
                        final_coef = meta_coef
                    loss = loss + final_coef * meta_loss_tensor
                    if self.step_count % 200 == 0:
                        logger.info(f"🧠 Meta loss scaled: {meta_loss_tensor.item():.6f} × {final_coef:.1f} = {(final_coef * meta_loss_tensor).item():.6f}")
                self._current_meta_loss = None
            
            # 5. META-HEBB LOSS
            # 🔥 ПАТЧ 3b: Адаптивное масштабирование meta-hebb-loss
            if hasattr(self, '_meta_hebb_loss') and self._meta_hebb_loss is not None:
                if isinstance(self._meta_hebb_loss, torch.Tensor) and self._meta_hebb_loss.requires_grad:
                    with torch.no_grad():
                        if self._meta_hebb_loss.item() > 1e-8:
                            adaptive_coef = (loss.detach() * 0.005) / (self._meta_hebb_loss.detach() + 1e-8)
                            adaptive_coef = adaptive_coef.clamp(0.1, 200.0)
                        else:
                            adaptive_coef = 1.0
                    meta_hebb_coef = getattr(self.config, 'meta_hebb_coef', None)
                    final_coef = meta_hebb_coef if meta_hebb_coef else adaptive_coef
                    loss = loss + final_coef * self._meta_hebb_loss
                    if self.step_count % 200 == 0:
                        logger.info(f"🧠 MetaHebb loss scaled: {self._meta_hebb_loss.item():.6f} × {final_coef:.1f}")
            
            # 6. Repulsion loss из психики
            if self.personality_core is not None and hasattr(self.personality_core, 'get_repulsion_loss'):
                rep_loss = self.personality_core.get_repulsion_loss()
                if isinstance(rep_loss, torch.Tensor) and rep_loss.requires_grad:
                    rep_coef = getattr(self.config, 'repulsion_coef', 0.001)
                    loss = loss + rep_coef * rep_loss
            
            # 7. Psyche regularization
            # 🔥 ИСПРАВЛЕНО: compute_regularization_loss() не существует в DynamicPsycheCoreV6.
            # Вместо него используем уже вычисленный repulsion_loss.
            # (repulsion_loss уже добавлен выше в п.6, дублировать не нужно.)
            
            # 8. Memory Gate aux-loss
            if memory_result:
                if 'gate_aux_loss' in memory_result and memory_result['gate_aux_loss'] is not None:
                    gate_loss = memory_result['gate_aux_loss']
                    if isinstance(gate_loss, torch.Tensor) and gate_loss.requires_grad:
                        loss = loss + 0.01 * torch.clamp(gate_loss, min=0.0)
                
                if 'gate_weights_aux_loss' in memory_result and memory_result['gate_weights_aux_loss'] is not None:
                    weights_loss = memory_result['gate_weights_aux_loss']
                    if isinstance(weights_loss, torch.Tensor) and weights_loss.requires_grad:
                        loss = loss + 0.01 * weights_loss
            
            # 9. 🌉 BRIDGE LOSS (ConsolidationBridge projector training)
            if hasattr(self, 'consolidation_bridge') and bridge_result:
                try:
                    bridge_loss = self.consolidation_bridge.compute_bridge_loss(
                        hebb_layers=self.hebb_layers if self.use_hebb_layers else None,
                        centroid_memory=self.adaptive_memory.centroid_memory if self.adaptive_memory is not None else None,
                    )
                    if isinstance(bridge_loss, torch.Tensor) and bridge_loss.requires_grad:
                        bridge_coef = getattr(self.config, 'bridge_loss_coef', 0.01)
                        bridge_loss = torch.nan_to_num(bridge_loss, nan=0.0, posinf=1.0, neginf=0.0)
                        loss = loss + bridge_coef * bridge_loss
                except Exception as e:
                    logger.debug(f"⚠ Bridge loss error: {e}")
            
            # 10. 🎰 REWARD COMPOSER — собираем награды из всех модулей
            
            # 11. 🔮 PREDICTIVE CODING LOSS
            # 🔥 ИСПРАВЛЕНО: Старый pc_aux_loss = (float - 0.35)**2 — градиент = 0!
            #   surprise — это Python float из .item(), backward через него не идёт.
            #   Заменяем на реальный prediction loss (MSE predictor → actual),
            #   который ИМЕЕТ градиентный путь к весам предиктора.
            if self.predictive_coding is not None and predictive_surprise is not None:
                try:
                    # Используем MSE между prediction и actual — это дифференцируемый loss
                    # Prediction уже сохранён в _prev_prediction, actual — hidden_states
                    # Но prediction генерировался с no_grad, поэтому пересчитываем с градиентом
                    if hasattr(self.predictive_coding, '_prev_prediction') and \
                       self.predictive_coding._prev_prediction is not None:
                        prev_h = self.predictive_coding._prev_hidden_pooled.detach().unsqueeze(0)
                        # Используем сохранённый memory_context или нули
                        pc_mem_ctx = getattr(self.predictive_coding, '_last_memory_context', None)
                        if pc_mem_ctx is not None:
                            if pc_mem_ctx.dim() == 1:
                                pc_mem_ctx = pc_mem_ctx.unsqueeze(0)
                        else:
                            pc_mem_ctx = torch.zeros_like(prev_h)
                        
                        # Защита размерностей
                        if pc_mem_ctx.shape[-1] != prev_h.shape[-1]:
                            if pc_mem_ctx.shape[-1] < prev_h.shape[-1]:
                                rep = prev_h.shape[-1] // pc_mem_ctx.shape[-1] + 1
                                pc_mem_ctx = pc_mem_ctx.repeat(1, rep)[:, :prev_h.shape[-1]]
                            else:
                                pc_mem_ctx = pc_mem_ctx[:, :prev_h.shape[-1]]
                        if pc_mem_ctx.shape[0] != prev_h.shape[0]:
                            pc_mem_ctx = pc_mem_ctx[:prev_h.shape[0]]
                        
                        pc_input = torch.cat([prev_h, pc_mem_ctx], dim=-1)
                        pc_input = torch.clamp(pc_input, -5.0, 5.0)
                        
                        # Forward с градиентами!
                        pc_pred_grad = self.predictive_coding.predictor(pc_input)
                        
                        # Target: actual hidden states (пулированные)
                        if hidden_states.dim() == 3:
                            pc_target = hidden_states.mean(dim=1).detach()
                        elif hidden_states.dim() == 2:
                            pc_target = hidden_states.detach()
                        else:
                            pc_target = hidden_states.unsqueeze(0).detach()
                        
                        # Match batch size
                        if pc_pred_grad.shape[0] != pc_target.shape[0]:
                            min_b = min(pc_pred_grad.shape[0], pc_target.shape[0])
                            pc_pred_grad = pc_pred_grad[:min_b]
                            pc_target = pc_target[:min_b]
                        
                        pc_prediction_loss = F.mse_loss(pc_pred_grad, pc_target)
                        # Малый коэффициент — предиктор обучается в основном своим оптимизатором,
                        # это дополнительный градиентный сигнал от основного loss
                        loss = loss + 0.01 * pc_prediction_loss
                except Exception as e:
                    logger.debug(f"⚠ Predictive coding loss error: {e}")
            
            # 12. 🌀 GENERATIVE REPLAY LOSS — consistency (anti-forgetting)
            # Dream projector обучается воспроизводить сохранённые паттерны.
            # Если dream_projector "забыл" паттерн → loss высокий → градиенты
            # подтягивают dream_projector обратно к консолидации.
            if replay_loss is not None and isinstance(replay_loss, torch.Tensor) and replay_loss.requires_grad:
                replay_coef = getattr(self.config, 'replay_loss_coef', 0.005)
                replay_loss = torch.nan_to_num(replay_loss, nan=0.0, posinf=1.0, neginf=0.0)
                loss = loss + replay_coef * replay_loss
                if self.step_count % 200 == 0:
                    logger.info(f"🌀 Replay loss: {replay_loss.item():.6f} × {replay_coef}")
            
            if hasattr(self, 'reward_composer'):
                try:
                    # Собираем ссылки на подсистемы
                    # 🔥 ИСПРАВЛЕНО: атрибут называется .curiosity, а НЕ .curiosity_system
                    curiosity_sys = None
                    if self.adaptive_memory is not None and hasattr(self.adaptive_memory, 'curiosity'):
                        curiosity_sys = self.adaptive_memory.curiosity
                    
                    # 🔥 ИСПРАВЛЕНО: mood_system → self.mood (атрибут называется .mood, не .mood_system)
                    mood_sys = None
                    if self.personality_core is not None and hasattr(self.personality_core, 'mood'):
                        mood_sys = self.personality_core.mood
                    
                    centroid_mem = None
                    if self.adaptive_memory is not None and hasattr(self.adaptive_memory, 'centroid_memory'):
                        centroid_mem = self.adaptive_memory.centroid_memory
                    
                    # NaN-безопасное значение loss
                    loss_value = None
                    if loss is not None and torch.isfinite(loss):
                        loss_value = loss.item()
                    
                    # 🔥 ИСПРАВЛЕНО: добавлены goal_system, trait_values, drive_values,
                    # mood_value, dynamics_system — ранее они НЕ передавались,
                    # из-за чего goal_reward, coherence_reward всегда были 0
                    goal_sys = None
                    trait_vals = None
                    drive_vals = None
                    mood_val_for_reward = None
                    dynamics_sys = None
                    if self.personality_core is not None:
                        if hasattr(self.personality_core, 'goal_system'):
                            goal_sys = self.personality_core.goal_system
                        if hasattr(self.personality_core, 'get_trait_values'):
                            trait_vals = self.personality_core.get_trait_values().detach()
                        if hasattr(self.personality_core, 'get_drive_values'):
                            drive_vals = self.personality_core.get_drive_values().detach()
                        if hasattr(self.personality_core, 'mood'):
                            mood_val_for_reward = float(self.personality_core.mood.mood_state.item())
                        if hasattr(self.personality_core, 'dynamics'):
                            dynamics_sys = self.personality_core.dynamics
                    
                    reward, reward_details = self.reward_composer.compose(
                        curiosity_system=curiosity_sys,
                        experience_exchange=self.experience_exchange,
                        hebb_layers=self.hebb_layers if self.use_hebb_layers else None,
                        centroid_memory=centroid_mem,
                        consolidation_bridge=self.consolidation_bridge if hasattr(self, 'consolidation_bridge') else None,
                        loss_value=loss_value,
                        thought_data=None,  # будет заполнено при наличии
                        mood_system=mood_sys,
                        goal_system=goal_sys,           # 🆕 добавлено
                        trait_values=trait_vals,        # 🆕 добавлено
                        drive_values=drive_vals,        # 🆕 добавлено
                        mood_value=mood_val_for_reward, # 🆕 добавлено
                        dynamics_system=dynamics_sys,   # 🆕 добавлено
                    )
                    
                    # NaN-защита
                    if not math.isfinite(reward):
                        reward = 0.0
                    self._last_composed_reward.fill_(reward)
                    
                    # Передаём reward в PPO контроллер (psyche_core)
                    if self.personality_core is not None and hasattr(self.personality_core, 'controller'):
                        try:
                            controller = self.personality_core.controller
                            if hasattr(controller, 'last_state') and controller.last_state is not None:
                                # Создаём state для PPO на основе текущего состояния
                                ctrl_state = controller.last_state.detach()
                                if torch.isfinite(ctrl_state).all():
                                    ctrl_action_raw = controller.last_action_raw.detach() if hasattr(controller, 'last_action_raw') else torch.zeros(controller.output_dim)
                                    ctrl_log_prob = controller.last_log_prob.detach() if hasattr(controller, 'last_log_prob') else torch.tensor(0.0)
                                    ctrl_value = controller.get_value(ctrl_state.unsqueeze(0) if ctrl_state.dim() == 1 else ctrl_state).squeeze()
                                    
                                    controller.add_to_batch_buffer(
                                        state=ctrl_state,
                                        action_raw=ctrl_action_raw,
                                        old_log_prob=ctrl_log_prob,
                                        reward=reward,
                                        next_state=ctrl_state,  # обновится на следующем шаге
                                        done=False,
                                        value=ctrl_value.detach(),
                                    )
                        except Exception as e:
                            logger.debug(f"⚠ Reward→PPO error: {e}")
                    
                    if self.step_count % 200 == 0:
                        # 🔥 v3.0: Логируем ВСЕ компоненты, а не только >0.01
                        reward_parts = " | ".join(
                            f"{k}={v['raw']:.3f}w{v['weight']:.2f}" for k, v in reward_details.items()
                        )
                        logger.info(f"🎰 Reward: {reward:.4f} | {reward_parts}")
                        
                except Exception as e:
                    logger.debug(f"⚠ RewardComposer error: {e}")
            
            # 11. 🆕 REWARD WEIGHT LEARNING — обучаем веса наград
            if hasattr(self, 'reward_composer') and self.training:
                try:
                    reward_loss = self.reward_composer.compute_reward_loss()
                    if reward_loss is not None and isinstance(reward_loss, torch.Tensor) and reward_loss.requires_grad:
                        # 🔥 v3.0: Усилен coef для weight learning (0.001 → 0.005)
                        reward_loss_coef = getattr(self.config, 'reward_loss_coef', 0.005)
                        loss = loss + reward_loss_coef * reward_loss
                except Exception as e:
                    logger.debug(f"⚠ Reward weight learning error: {e}")
        
        # ===================================================================
        # 🔥 SEMANTIC ANCHORS LOSS
        # ===================================================================
        if self.training and input_ids is not None and loss is not None and hasattr(self, 'semantic_anchors'):
            try:
                token_embeds = self.transformer.wte(input_ids)
                anchor_loss = self.compute_anchor_loss(token_embeds)
                if isinstance(anchor_loss, torch.Tensor) and anchor_loss.requires_grad:
                    loss = loss + anchor_loss
            except Exception as e:
                if self.step_count % 500 == 0:
                    logger.debug(f"⚠ Anchor loss error: {e}")
        
        # 🔥 v20.1: Период 500 шагов (было 100) — меньше спама при генерации
        if self.step_count % 500 == 0:
            self._log_cognitive_state(memory_controls, memory_result, surprise, total_hebb_aux_loss)
            
            if loss is not None:
                logger.debug(f"📊 TOTAL LOSS: {loss.item():.6f}")
            
            logger.debug(f"🎯 Current surprise: {surprise:.4f} (base: {base_surprise:.4f})")
        
        # 🔥 v20.0: Сохраняем финальный hidden_state для постгенерационной рефлексии
        # Раньше это было только в fast path (убран). Теперь нужно для всех путей.
        if in_generation and is_decoding and hidden_states is not None:
            self._decode_final_hidden = hidden_states[:, -1:, :].detach().clone()
        
        # 🔥 v20.0: Буферизация снимков при высокой награде (из tick)
        if in_generation and is_decoding and self.personality_core is not None:
            try:
                tick_reward = getattr(self.personality_core, '_last_tick_reward', 0.0)
                if tick_reward > self._decode_snapshot_threshold:
                    self._decode_snapshot_buffer.append({
                        'hidden_state': hidden_states[:, -1:, :].detach().clone(),
                        'reward': tick_reward,
                        'controls': self.current_memory_controls or {},
                        'step': self.step_count
                    })
                    if len(self._decode_snapshot_buffer) > 10:
                        self._decode_snapshot_buffer.sort(key=lambda x: x['reward'], reverse=True)
                        self._decode_snapshot_buffer = self._decode_snapshot_buffer[:10]
            except Exception as e:
                logger.debug(f"⚠ Snapshot buffer error: {e}")
        
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=lm_logits,
            hidden_states=all_hidden_states,
            attentions=attention_patterns,
        )
    
    # ================================================================
    # 💓 HEARTBEAT API
    # ================================================================
    def start_heartbeat(self):
        """Запускает автономный heartbeat-цикл (watchdog + event-driven)"""
        if self.heartbeat is not None:
            # 🔥 ПАТЧ 9: Сброс idle времени при старте.
            # ПРОБЛЕМА: _last_user_interaction = time.monotonic() из __init__,
            # но между загрузкой модели и первым сообщением могут пройти часы.
            # Heartbeat видит idle=6600s → сразу уходит в SLOW_WAVE/REM.
            # ТЕПЕРЬ: при старте watchdog считаем, что взаимодействие только что было.
            self.heartbeat._last_user_interaction = time.monotonic()
            self.heartbeat.start_watchdog()
            logger.info("💓 ThaliaHeartbeat watchdog запущен (idle_time сброшен)")
    
    def stop_heartbeat(self):
        """Останавливает автономный heartbeat-цикл"""
        if self.heartbeat is not None:
            self.heartbeat.stop_watchdog()
            logger.info("💓 ThaliaHeartbeat watchdog остановлен")
    
    def get_heartbeat_diary_context(self) -> Optional[str]:
        """
        Возвращает накопленные мысли для инжекта в следующий диалог.
        Вызывается перед генерацией ответа пользователю.
        
        Формат: "[Внутренняя рефлексия: ...]"
        """
        if self.heartbeat is None:
            return None
        try:
            # Из OutputManager (unread thoughts)
            context_a = self.heartbeat.output_manager.get_pending_context(max_thoughts=2)
            # Из DigitalDiary (anchored entries)
            context_b = self.heartbeat.diary.get_context_for_next_dialog(max_thoughts=2)
            
            parts = []
            if context_a:
                parts.append(context_a)
            if context_b:
                parts.append(context_b)
            
            return "\n".join(parts) if parts else None
        except Exception as e:
            logger.debug(f"⚠ get_heartbeat_diary_context error: {e}")
            return None
    
    def get_heartbeat_state(self) -> Dict:
        """Возвращает состояние heartbeat для сохранения"""
        if self.heartbeat is None:
            return {}
        try:
            return self.heartbeat.get_state_dict()
        except Exception as e:
            logger.debug(f"⚠ get_heartbeat_state error: {e}")
            return {}
    
    def load_heartbeat_state(self, state: Dict):
        """Восстанавливает состояние heartbeat"""
        if self.heartbeat is None or not state:
            return
        try:
            self.heartbeat.load_state_dict(state)
            logger.info("💓 ThaliaHeartbeat состояние восстановлено")
        except Exception as e:
            logger.warning(f"⚠ load_heartbeat_state error: {e}")
    
    def heartbeat_silence(self, duration_s: Optional[float] = None, reason: str = "manual"):
        """Уводит Талию в режим тишины (только лог, никаких автономных сообщений)"""
        if self.heartbeat is not None:
            self.heartbeat.output_manager.silence(duration_s=duration_s, reason=reason)
    
    def heartbeat_unsilence(self):
        """Возвращает Талии голос"""
        if self.heartbeat is not None:
            self.heartbeat.output_manager.unsilence(reason="manual")
    
    def _heartbeat_shutdown(self):
        """atexit-обработчик: корректное завершение heartbeat при выходе
        
        🔥 v10.1: Добавлено АВТОСОХРАНЕНИЕ при выходе.
        Любой скрипт, загрузивший Thalia через from_pretrained(),
        теперь автоматически сохраняет состояние при завершении —
        даже при Ctrl+C или sys.exit().
        
        Путь автосохранения: self._autosave_dir (устанавливается
        в from_pretrained или через set_autosave_dir()).
        """
        if self.heartbeat is not None:
            try:
                self.heartbeat.shutdown()
            except Exception:
                pass
        
        # 🔥 v13.0: АВТОСОХРАНЕНИЕ ОТКЛЮЧЕНО
        # Проблема: thalia_autosave.pt создаётся в папке загрузки модели,
        # а не рядом с thalia_enhanced_state.pt. Путаница: то он есть, то нет.
        # Всё состояние хранится в thalia_enhanced_state.pt.
        # Автосохранение будет пересмотрено и возвращено позже.
        # autosave_dir = getattr(self, '_autosave_dir', None)
        # if autosave_dir is not None:
        #     try:
        #         logger.info("💾 Автосохранение при выходе...")
        #         self._do_autosave(autosave_dir)
        #     except Exception as e:
        #         logger.warning(f"⚠ Ошибка автосохранения при выходе: {e}")
    
    def set_autosave_dir(self, save_dir: str):
        """
        Устанавливает директорию для автосохранения при выходе.
        
        Вызывается автоматически в from_pretrained().
        Можно вызвать вручную из любого скрипта:
            model.set_autosave_dir('thalia_memory/saved_model')
        """
        self._autosave_dir = save_dir
        logger.info(f"💾 Автосохранение настроено: {save_dir}")
    
    def _do_autosave(self, save_dir: str):
        """
        Быстрое автосохранение: только heartbeat state + enhanced state.
        НЕ пересохраняет модель (веса не изменились за сессию,
        если не было обучения).
        
        Сохраняет:
        - heartbeat_state (фаза сна, социальное состояние, дневник)
        - thought_chains, centroid state (если изменились)
        - Всё в thalia_autosave.pt (отдельно от модели)
        """
        os.makedirs(save_dir, exist_ok=True)
        
        state = {
            'autosave_version': '10.1',
            'autosave_timestamp': time.time(),
            'autosave_iso': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'step_count': self.step_count,
        }
        
        # Heartbeat state
        if self.heartbeat is not None:
            try:
                heartbeat_state = self.get_heartbeat_state()
                if heartbeat_state:
                    state['heartbeat_state'] = heartbeat_state
            except Exception as e:
                logger.debug(f"⚠ Autosave heartbeat error: {e}")
        
        # Psyche state (мог измениться за сессию)
        if self.personality_core is not None:
            try:
                state['psyche_state'] = self.personality_core.get_psyche_state()
            except Exception:
                pass
        
        # Meta-predictor state
        if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
            if hasattr(self.adaptive_memory, 'meta_predictor'):
                try:
                    state['meta_predictor_state'] = self.adaptive_memory.meta_predictor.get_state()
                except Exception:
                    pass
        
        autosave_path = os.path.join(save_dir, "thalia_autosave.pt")
        torch.save(state, autosave_path, pickle_protocol=4)
        logger.info(f"💾 Автосохранение завершено: {autosave_path}")
    
    def load_autosave(self, save_dir: str) -> bool:
        """
        Загружает автосохранение (heartbeat state, psyche, meta).
        Вызывается автоматически в from_pretrained().
        
        Returns True если автосохранение найдено и загружено.
        """
        autosave_path = os.path.join(save_dir, "thalia_autosave.pt")
        if not os.path.exists(autosave_path):
            return False
        
        try:
            state = torch.load(autosave_path, map_location='cpu', weights_only=False)
            
            ts = state.get('autosave_timestamp', 0)
            ts_str = state.get('autosave_iso', time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(ts)) if ts else 'unknown')
            logger.info(f"💾 Найдено автосохранение от {ts_str}")
            
            # Heartbeat state
            if 'heartbeat_state' in state and self.heartbeat is not None:
                self.load_heartbeat_state(state['heartbeat_state'])
                logger.info("💓 Heartbeat state восстановлен из автосохранения")
            
            # Psyche state
            if 'psyche_state' in state and self.personality_core is not None:
                try:
                    self.personality_core.set_psyche_state(state['psyche_state'])
                except Exception:
                    pass
            
            # Meta-predictor
            if 'meta_predictor_state' in state and hasattr(self, 'adaptive_memory'):
                if self.adaptive_memory and hasattr(self.adaptive_memory, 'meta_predictor'):
                    try:
                        mp = self.adaptive_memory.meta_predictor
                        device = next(self.parameters()).device
                        if hasattr(mp, 'load_state'):
                            mp.load_state(state['meta_predictor_state'], device)
                    except Exception:
                        pass
            
            return True
            
        except Exception as e:
            logger.warning(f"⚠ Ошибка загрузки автосохранения: {e}")
            return False

    def _autonomous_pulse(self):
        """
        🔒 Внутренний метод. Вызывается ТОЛЬКО из фонового потока Heartbeat.

        Паттерн Try-Lock (blocking=False):
        - Если основной поток сейчас делает generate() или forward(),
          замок занят → мы мгновенно выходим, без зависаний.
        - Если GPU свободен → захватываем и выполняем
          автономную работу (personality_core.tick + digital_breath + heartbeat.process_pending).

        Ключевое свойство: этот метод НИКОГДА не блокирует
        пользовательский поток. Он либо работает прямо сейчас,
        либо отступает до следующего тика watchdog.

        🔥 ЦИФРОВОЕ ДЫХАНИЕ (Digital Breath):
        Для нейронных сетей время измеряется в step_count, а не в секундах.
        step_count инкрементируется ТОЛЬКО при вызове forward().
        Нет forward() → step_count заморожен → Hebb не консолидирует,
        Bridge не продвигает, сон не запускается, мысли не пишутся.
        Решение: делаем микро-прогон из 1 BOS-токена внутри пульса,
        чтобы шестерёнки памяти крутились даже когда пользователь молчит.
        """
        if not self.gpu_lock.acquire(blocking=False):
            return  # GPU занят — отступаем мгновенно

        try:
            with torch.no_grad():
                # 1. Даём психике обработать время (настроение, драйвы)
                if self.personality_core is not None:
                    try:
                        self.personality_core.tick(training=False)
                    except Exception as e:
                        logger.debug(f"⚠ Ошибка personality_core.tick в pulse: {e}")

                # ⏰ Time Perception: инжект temporal capsule в автономный контекст
                # Модулируем драйв fatigue через fatigue_modifier из капсулы.
                # Это даёт психике "ощущение времени" — усталость нарастает
                # с idle и усиливается ночью, днём — медленнее.
                if self.heartbeat is not None and hasattr(self.heartbeat, 'get_temporal_capsule'):
                    try:
                        capsule = self.heartbeat.get_temporal_capsule()
                        self._temporal_context = capsule  # доступно для рефлексий

                        # Модулируем fatigue драйв: fatigue_modifier > 1 = больше усталости
                        if self.personality_core is not None and capsule.get('fatigue_modifier', 1.0) > 1.0:
                            fatigue_mod = capsule['fatigue_modifier']
                            try:
                                idx = self.personality_core.drive_name_to_idx
                                if 'fatigue' in idx:
                                    fi = idx['fatigue']
                                    current = self.personality_core.drive_values[fi].item()
                                    # Плавная модуляция: подтягиваем fatigue к модификатору
                                    target = min(1.0, current * fatigue_mod * 0.5 + current * 0.5)
                                    self.personality_core.drive_values[fi].fill_(target)
                            except Exception:
                                pass

                        # Логируем раз в 10 тиков (чтобы не спамить)
                        if self.heartbeat._total_ticks % 10 == 0:
                            logger.info(f"⏰ Capsule: age={capsule['age_hours']:.1f}h, "
                                       f"idle={capsule['idle_hours']:.2f}h, "
                                       f"ToD={capsule['time_of_day']:.1f}, "
                                       f"fatigue_mod={capsule['fatigue_modifier']:.2f}")
                    except Exception as e:
                        logger.debug(f"⏰ Ошибка temporal capsule в pulse: {e}")

                # ===========================================================
                # 🔥🔥🔥 v18.0: ПРОДУКТИВНОЕ ДЫХАНИЕ (Productive Breath)
                # ===========================================================
                # ПРОБЛЕМА: старый BOS-дыхание (1 токен) давало тривиальный
                # вход → низкий delta/surprise → нейтральное состояние →
                # архитектура "спит". В старой версии КАЖДЫЙ токен генерации
                # шёл через полную архитектуру (нет fast path), поэтому
                # автономный режим работал "как обучение". Мы добавили
                # fast path для скорости, но это убило драйвер архитектуры.
                #
                # РЕШЕНИЕ: вместо 1 BOS токена, делаем "мини-дрим" —
                # генерируем 3-7 токенов через ПОЛНУЮ архитектуру.
                # Каждый токен проходит через Hebb, mamba writer,
                # experience exchange, curiosity — как при обучении.
                # Это не "писать мысли на каждом токене" — мысли пишутся
                # по порогам (force_record раз в N шагов). Но архитектура
                # получает РАЗНООБРАЗНЫЙ вход и остаётся "тёплой".
                #
                # Дополнительно: используем centroid память для создания
                # осмысленного начального промпта вместо чистого BOS.
                # ===========================================================
                try:
                    was_training = self.training
                    self.eval()

                    # 🔒 Ставим флаг автономной генерации
                    self._is_autonomous_generation = True

                    bos_id = self.config.bos_token_id if self.config.bos_token_id is not None else 50256
                    eos_id = self.config.eos_token_id if self.config.eos_token_id is not None else 50256
                    device = next(self.parameters()).device

                    # ── Шаг 1: Формируем осмысленный начальный промпт ──
                    # Пытаемся взять токены из centroid памяти (если есть активные слоты)
                    dream_seed = None
                    if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
                        try:
                            centroid_mem = getattr(self.adaptive_memory, 'centroid_memory', None)
                            if centroid_mem is not None and hasattr(centroid_mem, 'centroid_tokens'):
                                # centroid_tokens: словарь slot_idx → list of token ids
                                ct = centroid_mem.centroid_tokens
                                if ct and len(ct) > 0:
                                    # Берём случайный слот и его токены
                                    random_key = random.choice(list(ct.keys()))
                                    seed_tokens = ct[random_key]
                                    if isinstance(seed_tokens, (list, tuple)) and len(seed_tokens) > 0:
                                        # Берём первые 3-5 токенов из слота
                                        take = min(len(seed_tokens), random.randint(3, 5))
                                        dream_seed = seed_tokens[:take]
                        except Exception:
                            pass

                    if dream_seed is not None:
                        pulse_input = torch.tensor([dream_seed], dtype=torch.long, device=device)
                    else:
                        # Fallback: BOS + 1-2 случайных "интересных" токена
                        # Используем токены из диапазона частых русских слов (1500-8000)
                        extra_len = random.randint(1, 2)
                        extra_tokens = torch.randint(
                            1500, min(self.config.vocab_size, 8000),
                            (1, extra_len), device=device
                        )
                        pulse_input = torch.cat([
                            torch.tensor([[bos_id]], dtype=torch.long, device=device),
                            extra_tokens
                        ], dim=1)

                    # ── Шаг 2: Мини-дрим — прогоняем через полную архитектуру ──
                    # use_cache=False — не копим KV-кэш
                    # Каждый _forward_impl вызов идёт по ПОЛНОМУ пути
                    # (не fast path, т.к. _in_generation=False).
                    # Hebb, mamba, experience exchange — всё работает!
                    #
                    # 🔥 ВАЖНО: только ПЕРВЫЙ шаг имеет is_autonomous=True,
                    # чтобы force_record сработал один раз (гарантированная мысль).
                    # Последующие шаги — is_autonomous=False, мысли пишутся
                    # ТОЛЬКО если delta/surprise проходят пороги (качество!).
                    # Но архитектура (Hebb, mamba, exchange) работает на КАЖДОМ шаге.
                    # 🔥 FIX: увеличено с 2-5 до 8-15 шагов.
                    # В старой версии КАЖДЫЙ токен генерации шёл через
                    # полную архитектуру. 2-5 шагов недостаточно для
                    # значимой эволюции драйвов и заполнения PPO буфера.
                    # 8-15 шагов дают психике больше "времени жить".
                    dream_steps = random.randint(8, 15)
                    for dream_i in range(dream_steps):
                        # 🔥 FIX: _is_autonomous_generation остаётся True для ВСЕХ шагов!
                        # Раньше снимался на dream_i>0 → on_user_interaction() → AWAKE
                        # → модель НИКОГДА не доходила до SLOW_WAVE/REM.
                        # Теперь force_record контролируется отдельно:
                        self._autonomous_force_record = (dream_i == 0)

                        output = self._forward_impl(input_ids=pulse_input, use_cache=False)

                        # Жадное декодирование: берём следующий токен из logits
                        if dream_i < dream_steps - 1 and hasattr(output, 'logits') and output.logits is not None:
                            next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                            if next_token.item() == eos_id:
                                break
                            # Добавляем токен к последовательности
                            pulse_input = torch.cat([pulse_input, next_token], dim=1)
                            # Ограничиваем длину (не больше 12 токенов)
                            if pulse_input.shape[1] > 12:
                                break

                    self._is_autonomous_generation = False
                    self._autonomous_force_record = False

                    if was_training:
                        self.train()
                except Exception as e:
                    logger.debug(f"⚠ Ошибка продуктивного дыхания в pulse: {e}")
                    self._is_autonomous_generation = False
                    self._autonomous_force_record = False

                # 3. Выполняем все накопленные рефлексии (слияния, инсайты)
                if self.heartbeat is not None:
                    try:
                        self.heartbeat.process_pending()
                    except Exception as e:
                        logger.debug(f"⚠ Ошибка heartbeat.process_pending в pulse: {e}")

        except Exception as e:
            logger.debug(f"⚠ Ошибка в автономном пульсе: {e}")
        finally:
            # Обязательно отпускаем замок, даже если была ошибка
            self.gpu_lock.release()

    def get_meta_cognitive_state(self) -> Dict:
        """Возвращает текущее мета-когнитивное состояние модели (обновлённое для v3.0)
        
        🔥 v13.0: ДВА уровня живости:
        1. Если _last_meta есть — добавляем DECAY + ШУМ к существующим значениям.
           Без этого _last_meta застревает навсегда (deep_rethink 0.681 бесконечно).
        2. Если _last_meta = None — чистый стохастический fallback.
        
        Decay: каждый вызов подтягивает значения к нейтралу (0.5) на 8%.
        Noise: ±3% случайности — чтобы мета-решения не были детерминированными.
        Decision: 25% шанс сменить решение на случайное (из 3 вариантов).
        """
        import random
        
        # 🔥 Попытка получить «реальные» мета-данные от predictor'а
        raw_meta = None
        if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
            if hasattr(self.adaptive_memory, 'meta_predictor'):
                meta = self.adaptive_memory.meta_predictor._last_meta
                if meta is not None:
                    raw_meta = {
                        'confidence': meta['confidence'].mean().item(),
                        'doubt': meta['doubt'].mean().item(),
                        'curiosity': meta['curiosity'].mean().item(),
                        'readiness': meta['readiness'].mean().item(),
                        'need_recheck': meta['need_recheck'].mean().item(),
                        'decision': meta.get('decision', ['act'])[0] if meta.get('decision') else 'act',
                        'novelty': meta['novelty'].mean().item(),
                        'self_doubt': meta['self_doubt'].mean().item(),
                        'meta_loss': meta['meta_loss'].item() if hasattr(meta['meta_loss'], 'item') else 0
                    }
        
        # 🔥 Если _last_meta тоже есть — объединяем: predictor приоритетнее
        if hasattr(self, '_last_meta') and self._last_meta is not None:
            if raw_meta is None:
                raw_meta = dict(self._last_meta)  # копия чтобы не мутировать
        
        # 🔥 v13.0: СТОХАСТИЧЕСКАЯ ЖИВОСТЬ
        if raw_meta is not None:
            # DECAY: подтягиваем к нейтралу (0.5) на 8%
            decay_rate = 0.08
            # NOISE: ±3% случайности
            noise_scale = 0.03
            
            result = {}
            for key in ['confidence', 'doubt', 'curiosity', 'readiness', 'need_recheck', 'novelty', 'self_doubt']:
                val = raw_meta.get(key, 0.5)
                # Decay к 0.5
                val = val + (0.5 - val) * decay_rate
                # Noise
                val = val + (random.random() * 2 - 1) * noise_scale
                val = max(0.0, min(1.0, val))
                result[key] = val
            
            result['meta_loss'] = raw_meta.get('meta_loss', 0)
            
            # Decision: 25% шанс сменить решение
            old_decision = raw_meta.get('decision', 'act')
            if random.random() < 0.25:
                decisions = ['act', 'think', 'explore']
                # deep_rethink доступен только при высоком сомнении
                if result['doubt'] > 0.4:
                    decisions.append('deep_rethink')
                result['decision'] = random.choice(decisions)
            else:
                result['decision'] = old_decision
            
            # Обновляем _last_meta для следующего вызова
            self._last_meta = result
            return result
        
        # 🔥 Чистый стохастический fallback (predictor не инициализирован)
        result = {
            'confidence': 0.3 + random.random() * 0.4,   # 0.3–0.7
            'doubt': random.random() * 0.3,               # 0.0–0.3
            'curiosity': 0.3 + random.random() * 0.5,     # 0.3–0.8
            'readiness': 0.3 + random.random() * 0.4,
            'need_recheck': random.random() * 0.2,
            'decision': random.choice(['act', 'think', 'explore']),
            'novelty': random.random() * 0.4,
            'self_doubt': random.random() * 0.2,
        }
        self._last_meta = result  # 🔥 сохраняем для decay при следующем вызове
        return result
    
    def _log_cognitive_state(self, memory_controls, memory_result, surprise, hebb_loss):
        """Логирование состояния когнитивной системы"""
        try:
            # ===========================================================
            # 🧠 ЛОГИРОВАНИЕ ПСИХИКИ (Personality Core)
            # ===========================================================
            if self.personality_core is not None:
                was_training = self.training
                if was_training:
                    self.eval()
                    self.personality_core.eval()
                
                try:
                    report = self.personality_core.get_detailed_report()
                    mood_val = report["mood"]["state"]
                    mood_emoji = "😊" if mood_val > 0.5 else "🙂" if mood_val > 0.1 else "😐" if mood_val > -0.1 else "😕" if mood_val > -0.5 else "😔"
                    
                    current_step = self.step_count
                    if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
                        current_step = self.adaptive_memory.step_count
                    
                    logger.info(f"\n🧠 КОГНИТИВНАЯ СИСТЕМА [шаг {current_step}]")
                    logger.info(f"🎭 Настроение: {mood_emoji} {mood_val:+.3f}")
                    logger.info(f"🧠 Контроллер: write={memory_controls.get('hebb_write_gate', 0):.2f}, "
                               f"lr={memory_controls.get('hebb_lr_mult', 0):.2f}, "
                               f"stability={memory_controls.get('stability_factor', 0):.2f}")
                except Exception as e:
                    logger.debug(f"⚠ Ошибка логирования психики: {e}")
                finally:
                    if was_training:
                        self.train()
                        self.personality_core.train()
            
            # ===========================================================
            # 🧠 ЛОГИРОВАНИЕ HEBB СЛОЁВ
            # ===========================================================
            if self.use_hebb_layers and self.hebb_layers is not None:
                total_active = 0
                total_initialized = 0
                total_updates = 0
                total_reads = 0
                total_utility = 0.0
                total_utility_max = 0.0
                total_slots = 0
                n_blocks = 0
                
                total_accum_pending = 0
                total_new_slots_pending = 0
                total_forward_calls = 0  # 🔥 v14.3: Диагностика
                
                for layer in self.hebb_layers:
                    if layer._is_meta():
                        continue
                    stats = layer.get_stats()
                    
                    total_active += stats.get("active_slots", 0)
                    total_initialized += stats.get("initialized", 0)
                    total_updates += stats.get("total_updates", 0)
                    total_reads += stats.get("total_reads", 0)
                    total_forward_calls += stats.get("forward_calls", 0)  # 🔥 v14.3
                    total_utility += stats.get("utility_mean", 0.0)
                    total_utility_max = max(total_utility_max, stats.get("utility_max", 0.0))
                    total_slots += stats.get("total_slots", layer.num_slots)
                    
                    total_accum_pending += stats.get("accum_pending", 0)
                    total_new_slots_pending += stats.get("new_slot_present", 0)
                    
                    n_blocks += 1
                
                if n_blocks > 0:
                    # 🔥 v14.3: Добавляем write_gate в лог HEBB
                    wg_info = ""
                    mc = getattr(self, 'current_memory_controls', None)
                    if mc and 'hebb_write_gate' in mc:
                        wg_info = f", psyche_wg={mc['hebb_write_gate']:.3f}"
                    
                    # 🔥 v14.5: utility_spread показывает дифференциацию
                    # Если mean≈max → насыщенность (все слоты одинаковые)
                    # Если mean<max → нормальная дифференциация
                    util_mean = total_utility / n_blocks
                    utility_spread = total_utility_max - util_mean
                    
                    logger.info(
                        f"🧠 HEBB: active={total_active}/{total_initialized} "
                        f"(init={total_initialized}/{total_slots}), "
                        f"fwd={total_forward_calls}, updates={total_updates}, reads={total_reads}, "
                        f"utility={util_mean:.3f} (max={total_utility_max:.3f}, spread={utility_spread:.3f}), "
                        f"surprise={surprise:.3f}, aux_loss={hebb_loss:.4f}{wg_info}"
                    )
                    
                    # ===========================================================
                    # 📊 НАКОПЛЕНИЕ
                    # ===========================================================
                    if total_accum_pending > 0 or total_new_slots_pending > 0:
                        logger.info(
                            f"📊 НАКОПЛЕНИЕ: слотов с данными={total_accum_pending}, "
                            f"новых слотов готово={total_new_slots_pending}, "
                            f"порог={self.hebb_layers[0].accum_min_weight if self.hebb_layers else 0.05:.2f}"
                        )
                    else:
                        logger.info("📊 НАКОПЛЕНИЕ: 0 (ждем накопления)")
            
            # ===========================================================
            # 🔗 АНАЛИЗ СВЯЗЕЙ HEBB (транзиции между слотами)
            # ===========================================================
            if self.use_hebb_layers and self.hebb_layers is not None:
                try:
                    # Анализируем только средний слой (он наиболее репрезентативен)
                    layers_to_analyze = []
                    
                    if len(self.hebb_layers) > 0:
                        # Берём средний слой
                        mid_idx = len(self.hebb_layers) // 2
                        layers_to_analyze.append((mid_idx, self.hebb_layers[mid_idx]))
                    
                    # Проверяем, когда был последний анализ
                    if hasattr(self, '_last_hebb_analysis_step'):
                        steps_since = self.step_count - self._last_hebb_analysis_step
                    else:
                        steps_since = 1000
                        self._last_hebb_analysis_step = self.step_count
                    
                    # Анализируем раз в 500 шагов
                    if steps_since >= 500:
                        for layer_idx, layer in layers_to_analyze:
                            if layer._is_meta():
                                continue
                            
                            # 1. Анализ переходов
                            trans_stats = layer.analyze_transitions()
                            
                            if trans_stats and trans_stats.get('active_slots', 0) > 2:
                                logger.info(
                                    f"🔗 HEBB[{layer_idx}] СВЯЗИ: плотность={trans_stats['density']:.4f}, "
                                    f"ср.сила={trans_stats['mean_strength']:.3f}, "
                                    f"энтропия={trans_stats['entropy']:.3f}, "
                                    f"активных={trans_stats['active_slots']}"
                                )
                            
                            # 2. Показываем хабы (топ-3)
                            hubs = layer.show_hubs(top_k=3)
                            
                            if hubs and len(hubs) > 0:
                                hub_str = []
                                for i, hub in enumerate(hubs[:3]):
                                    # Добавляем эмодзи в зависимости от количества связей
                                    if hub['connections'] > 50:
                                        type_emoji = "👑"
                                    elif hub['connections'] > 30:
                                        type_emoji = "⭐"
                                    else:
                                        type_emoji = "✨"
                                    hub_str.append(
                                        f"{type_emoji}{hub['slot']}:{hub['connections']} "
                                        f"(u={hub['utility']:.2f})"
                                    )
                                logger.info(f"   🏆 ХАБЫ: {' | '.join(hub_str)}")
                            
                            # 3. Комплексный анализ сети (реже)
                            if steps_since >= 1000:
                                network_stats = layer.analyze_network()
                                if network_stats:
                                    isolated = network_stats.get('isolated_count', 0)
                                    bridges = network_stats.get('bridge_count', 0)
                                    if isolated > 0 or bridges > 0:
                                        logger.info(
                                            f"   🌐 СЕТЬ: изолированных={isolated}, "
                                            f"мостов={bridges}"
                                        )
                        
                        self._last_hebb_analysis_step = self.step_count
                        
                except Exception as e:
                    logger.debug(f"⚠ Ошибка анализа связей Hebb: {e}")
            
            # ===========================================================
            # 🌐 ЛОГИРОВАНИЕ МЕТА-СЛОТОВ HEBB (MetaHebbLayer)
            # ===========================================================
            if hasattr(self, 'meta_hebb') and self.meta_hebb is not None:
                try:
                    meta = self.meta_hebb
                    n_meta = int(meta.meta_initialized.item())
                    total_meta_slots = meta.meta_slots
                    
                    if n_meta > 0:
                        # Статистика мета-слотов
                        meta_utils = meta.meta_utility[:n_meta]
                        meta_util_mean = meta_utils.mean().item()
                        meta_util_max = meta_utils.max().item()
                        meta_util_min = meta_utils.min().item()
                        
                        # Свободные мета-слоты
                        free_meta = total_meta_slots - n_meta
                        
                        # Состояние накопления
                        has_new_meta = meta.new_meta_weight.item() > 0
                        new_meta_weight = meta.new_meta_weight.item()
                        
                        # Repulsion loss если есть
                        meta_loss = meta.last_loss.item() if hasattr(meta, 'last_loss') else 0.0
                        meta_sim = meta.last_sim_mean.item() if hasattr(meta, 'last_sim_mean') else 0.0
                        
                        # Эмодзи для заполненности
                        if n_meta == total_meta_slots:
                            meta_status = "🔴 ПОЛНЫ"
                        elif n_meta > total_meta_slots * 0.8:
                            meta_status = "🟡 ПОЧТИ ПОЛНЫ"
                        elif n_meta > total_meta_slots * 0.5:
                            meta_status = "🟢 НОРМА"
                        else:
                            meta_status = "⚪ СВОБОДНО"
                        
                        logger.info(
                            f"🌐 МЕТА-HEBB: {meta_status} {n_meta}/{total_meta_slots} "
                            f"(свободно={free_meta}) | "
                            f"utility: {meta_util_mean:.3f} (max={meta_util_max:.3f}, min={meta_util_min:.3f})"
                        )
                        
                        # Дополнительная информация о накоплении
                        if has_new_meta:
                            logger.info(
                                f"   📥 Накопление мета-слота: вес={new_meta_weight:.1f}, "
                                f"порог={meta.meta_min_accum:.1f}"
                            )
                        
                        # Repulsion метрики
                        if meta_loss > 0:
                            logger.info(
                                f"   🔄 Repulsion loss: {meta_loss:.6f}, "
                                f"avg_sim={meta_sim:.4f}"
                            )
                        
                        # Топ-3 мета-слота по utility
                        if n_meta > 0:
                            top_k = min(3, n_meta)
                            top_vals, top_idx = torch.topk(meta_utils, top_k)
                            top_info = []
                            for i, (idx, val) in enumerate(zip(top_idx.tolist(), top_vals.tolist())):
                                emoji = "👑" if i == 0 else "⭐" if i == 1 else "✨"
                                top_info.append(f"{emoji}{idx}:{val:.3f}")
                            logger.info(f"   🏆 Топ мета-слоты: {' | '.join(top_info)}")
                            
                    else:
                        logger.info(f"🌐 МЕТА-HEBB: 0/{total_meta_slots} (⚪ ПУСТО, ждём накопления)")
                        
                except Exception as e:
                    logger.debug(f"⚠ Ошибка логирования мета-HEBB: {e}")
            
            # ===========================================================
            # 🌀 ЛОГИРОВАНИЕ GENERATIVE REPLAY
            # ===========================================================
            if hasattr(self, 'generative_replay') and self.generative_replay is not None:
                try:
                    stats = self.generative_replay.get_replay_stats()
                    fill_pct = stats['buffer_fill'] / max(stats['buffer_capacity'], 1) * 100
                    
                    if stats['buffer_fill'] > 0:
                        status_emoji = "🌙" if fill_pct > 80 else "💭" if fill_pct > 40 else "💤"
                        logger.info(
                            f"🌀 REPLAY: {status_emoji} buffer={stats['buffer_fill']}/{stats['buffer_capacity']} "
                            f"({fill_pct:.0f}%) | "
                            f"loss={stats['avg_replay_loss']:.4f}, "
                            f"dream_surprise={stats['avg_dream_surprise']:.4f}, "
                            f"consistency={stats['avg_consistency']:.4f}, "
                            f"quality={stats['dream_quality_ema']:.4f}"
                        )
                    else:
                        logger.info("🌀 REPLAY: 💤 buffer=0 (накапливаем опыт)")
                except Exception as e:
                    logger.debug(f"⚠ Ошибка логирования Generative Replay: {e}")
            
            # ===========================================================
            # 📓 РЕАЛЬНЫЙ БЛОКНОТ (Thought Chains)
            # ===========================================================
            if self.adaptive_memory is not None:
                thoughts_count = len(self.adaptive_memory.data_manager.thought_chains)
                
                # Дополнительно: сколько свободных слотов в центроидной памяти
                centroid_free = 0
                if hasattr(self.adaptive_memory, 'centroid_memory'):
                    stats = self.adaptive_memory.centroid_memory.get_stats()
                    active = stats.get('active_slots', 0)
                    total = stats.get('total_slots', 512)
                    centroid_free = total - active
                
                logger.info(
                    f"📓 Блокнот: {thoughts_count} мыслей | "
                    f"🧠 Центроиды: свободно {centroid_free} слотов"
                )
                        
        except Exception as e:
            logger.debug(f"⚠ Ошибка логирования: {e}")
 
    def get_symbiosis_control(self) -> Dict:
        """Управление симбиозом"""
        if not hasattr(self, 'experience_exchange'):
            return {"error": "Experience exchange not initialized"}
        
        report = self.experience_exchange.get_exchange_report()
        
        controls = {
            "exchange_strength": self.experience_exchange.exchange_strength,
            "alignment_score": float(self.experience_exchange.alignment_score.item()),
            "mutual_reward": float(self.experience_exchange.mutual_reward.item()),
            "transformer_experiences": len(self.experience_exchange.transformer_experience_bank),
            "mamba_experiences": len(self.experience_exchange.mamba_experience_bank),
            # 🔥 ИСПРАВЛЕНО: exchange_counter — тензор (register_buffer), нужен .item()
            "exchange_counter": int(self.experience_exchange.exchange_counter.item()) if hasattr(self.experience_exchange.exchange_counter, 'item') else self.experience_exchange.exchange_counter,
        }
        
        return {**report, **controls}

    def adjust_symbiosis_strength(self, strength: float):
        """Ручная настройка силы симбиоза"""
        if hasattr(self, 'experience_exchange'):
            self.experience_exchange.exchange_strength = max(0.1, min(0.5, strength))
            logger.info(f"🔄 Сила симбиоза установлена: {strength:.3f}")
    
    def clear_experience_banks(self, keep_last: int = 20):
        """Очистка банков опыта"""
        if hasattr(self, 'experience_exchange'):
            self.experience_exchange.clear_banks(keep_last)
    
    def trigger_manual_exchange(self, mode: str = 'mutual_enhancement'):
        """Ручной запуск обмена опытом"""
        if not hasattr(self, 'experience_exchange'):
            logger.warning("⚠ Опытный обмен не инициализирован")
            return
        
        device = next(self.parameters()).device
        dummy_transformer = torch.randn(1, 5, self.config.n_embd, device=device)
        dummy_mamba = torch.randn(1, 3, self.config.slot_size, device=device)
        
        with torch.no_grad():
            self.experience_exchange.exchange_experiences(
                dummy_transformer, dummy_mamba, mode=mode
            )
        
        report = self.experience_exchange.get_exchange_report()
        
        logger.info(f"🔄 РУЧНОЙ ОБМЕН [{mode}]:")
        logger.info(f"   Выравнивание: {report['alignment']:.3f}")
        logger.info(f"   Взаимная награда: {report['mutual_reward']:.3f}")
        logger.info(f"   Опыт T/M: {report['transformer_experiences']['count']}/{report['mamba_experiences']['count']}")
        
        return report
 
    def on_event(self, event_type: str, callback):
        """Добавляем callback в deque"""
        if event_type not in self._event_callbacks:
            self._event_callbacks[event_type] = deque(maxlen=10)
        self._event_callbacks[event_type].append(callback)
    
    def _emit_event(self, event_type: str, data: Dict):
        """Безопасный вызов callback'ов"""
        for callback in self._event_callbacks.get(event_type, []):
            try:
                callback(data)
            except Exception as e:
                logger.debug(f"Ошибка callback {event_type}: {e}")
  
    def get_psyche_state(self) -> Optional[Dict]:
        if self.personality_core is not None:
            return self.personality_core.get_psyche_state()
        return None
    
    def set_psyche_state(self, state: Dict):
        if self.personality_core is not None and state is not None:
            self.personality_core.set_psyche_state(state)
    
    def trigger_psyche_experience(self, action_type: str = "explore", intensity: float = 0.5):
        if self.personality_core is None:
            logger.warning("⚠ Психика не активирована")
            return
        
        self.personality_core.process_experience(action_type, intensity)
        logger.info(f"🧠 Искусственный опыт: {action_type} (интенсивность: {intensity})")
    
    def prepare_generation_params(self, input_ids=None, **kwargs):
        """
        🔥 УЛУЧШЕННЫЙ: Интеграция с мета-сетью v3.2
        Параметры генерации теперь учитывают внутренний голос модели
        """
        # Базовые параметры от психики
        if self.personality_core is None:
            return self._default_params(kwargs)
        
        # 🔥 ИСПРАВЛЕНО: tick только если НЕ внутри generate (чтобы не дублировать)
        if not getattr(self, '_in_generation', False):
            self.personality_core.tick(training=False)
        
        report = self.personality_core.get_detailed_report()
        
        mood = report.get('mood', {}).get('state', 0.0)
        entropy = report.get('system_state', {}).get('entropy', 0.5)
        stability = report.get('system_state', {}).get('stability', 0.5)
        creativity = report.get('traits', {}).get('creativity', 0.5)
        
        drives = report.get('drives', {})
        curiosity_level = drives.get('novelty', 0.5)
        fatigue_level = drives.get('fatigue', 0.5)
        
        # ===========================================================
        # 🔥 ИНТЕГРАЦИЯ С МЕТА-СЕТЬЮ v3.2
        # ===========================================================
        meta_state = self.get_meta_cognitive_state() if hasattr(self, 'get_meta_cognitive_state') else {}
        
        # Извлекаем мета-показатели
        meta_confidence = meta_state.get('confidence', 0.5)
        meta_doubt = meta_state.get('doubt', 0.3)
        meta_curiosity = meta_state.get('curiosity', 0.5)
        meta_decision = meta_state.get('decision', 'act')
        
        # ===========================================================
        # 🔥 АДАПТАЦИЯ ПАРАМЕТРОВ НА ОСНОВЕ МЕТА-СОСТОЯНИЯ
        # ===========================================================
        
        # 1. Температура: 
        #    - Высокое любопытство → выше температура (больше экспериментов)
        #    - Высокая уверенность → ниже температура (точнее)
        temp = 0.70 + (curiosity_level * 0.4) + (creativity * 0.3) - (stability * 0.1)
        temp = temp * (1.0 + meta_curiosity * 0.2)  # мета-любопытство увеличивает
        temp = temp * (1.0 - meta_confidence * 0.15)  # мета-уверенность уменьшает
        temp = max(0.55, min(1.6, temp))
        
        # 2. Top_p (разнообразие):
        #    - Высокое любопытство → шире выбор
        #    - Высокая уверенность → уже выбор
        top_p = 0.92 + ((curiosity_level - 0.5) * 0.15) - (fatigue_level * 0.12) + ((entropy - 0.5) * 0.1)
        top_p = top_p * (1.0 + meta_curiosity * 0.1)  # любопытство расширяет
        top_p = top_p * (1.0 - meta_confidence * 0.1)  # уверенность сужает
        top_p = max(0.75, min(0.99, top_p))
        
        # 3. Top_k
        top_k = int(40 + (curiosity_level * 30) - (fatigue_level * 20) + (entropy * 10))
        top_k = int(top_k * (1.0 + meta_curiosity * 0.15))
        top_k = max(20, min(100, top_k))
        
        # 4. Repetition penalty — 🔥 v12: база 1.15 вместо 1.05 (против повторов "дохните!")
        rep_penalty = 1.15 + (fatigue_level * 0.2) + ((1 - creativity) * 0.1)
        # Мета-сомнение увеличивает penalty (меньше повторений)
        rep_penalty = rep_penalty * (1.0 + meta_doubt * 0.2)
        rep_penalty = max(1.15, min(1.4, rep_penalty))
        
        # 5. Минимальное количество токенов для keep
        creativity_norm = (creativity + 1) / 2 
        min_keep = min(10, int(2 + (4 - 2) * creativity_norm))  # максимум 10
        # Если решение "think" или "deep_rethink" — увеличиваем
        if meta_decision in ["think", "deep_rethink"]:
            min_keep = min(min_keep * 1.5, 15)  # ограничиваем
        min_keep = max(2, min(12, min_keep))
        
        # 6. Максимальное количество токенов
        base_max = kwargs.get('max_new_tokens', 1024)
        stability_factor = max(0.4, stability)
        curiosity_factor = 1.0 + (curiosity_level * 0.25)
        max_new_tokens_clamped = int(base_max * stability_factor * curiosity_factor)
        
        # 🔥 МЕТА-КОРРЕКЦИЯ: если решение "explore" — генерируем больше
        if meta_decision == "explore":
            max_new_tokens_clamped = int(max_new_tokens_clamped * 1.3)
        # Если "act" — можно меньше
        elif meta_decision == "act":
            max_new_tokens_clamped = int(max_new_tokens_clamped * 0.9)
        
        max_new_tokens_clamped = max(60, min(base_max, max_new_tokens_clamped))
        
        # 7. CoT множитель — 🔥 v12: снижен диапазон (было 1.1-1.6, стало 1.0-1.2)
        # Слишком горячий CoT = бессвязный бред
        cot_multiplier = 1.0 + (entropy - 0.5) * 0.3
        # Если решение "deep_rethink" — чуть увеличиваем CoT
        if meta_decision == "deep_rethink":
            cot_multiplier = cot_multiplier * 1.1
        cot_multiplier = max(1.0, min(1.2, cot_multiplier))
        
        # 8. No repeat ngram size — 🔥 v12: минимум 3 против повторяющихся фраз
        no_repeat = 3 + int(stability * 1.5)
        no_repeat = min(5, no_repeat)
        
        # 9. Early stopping — 🔥 УДАЛЕНО: больше не используется с do_sample=True
        
        # 10. Добавляем параметры для борьбы с короткими генерациями
        min_new_tokens = kwargs.get('min_new_tokens', 30)
        # Если модель слишком быстро останавливается, увеличиваем min_new_tokens
        if meta_decision in ["explore", "deep_rethink"]:
            min_new_tokens = max(50, min_new_tokens)
        
        return {
            'temperature': temp,
            'top_p': top_p,
            'top_k': top_k,
            'repetition_penalty': rep_penalty,
            'min_tokens_to_keep': min_keep,
            'max_new_tokens_clamped': max_new_tokens_clamped,
            'min_new_tokens': min_new_tokens,
            'cot_temperature_multiplier': cot_multiplier,
            'no_repeat_ngram_size': no_repeat,
            'early_stopping': False,  # 🔥 ИСПРАВЛЕНО: всегда False для do_sample=True
            'burnout_active': False,
            # Мета-показатели для логирования
            'meta_confidence': meta_confidence,
            'meta_doubt': meta_doubt,
            'meta_curiosity': meta_curiosity,
            'meta_decision': meta_decision,
            # Остальные
            'mood': mood,
            'entropy': entropy,
            'creativity': creativity,
            'stability': stability,
            'curiosity_level': curiosity_level,
            'fatigue_level': fatigue_level
        }
    
    def _default_params(self, kwargs):
        """Параметры по умолчанию, если психика отключена"""
        return {
            'temperature': getattr(self.generation_config, 'temperature', 0.85),
            'top_p': getattr(self.generation_config, 'top_p', 0.92),
            'top_k': 50,
            'repetition_penalty': getattr(self.generation_config, 'repetition_penalty', 1.15),
            'min_tokens_to_keep': 5,
            'max_new_tokens_clamped': kwargs.get('max_new_tokens', 1024),
            'min_new_tokens': kwargs.get('min_new_tokens', 30),   # 🔥 ДОБАВЛЕНО
            'cot_temperature_multiplier': 1.3,
            'no_repeat_ngram_size': 0,
            'early_stopping': False,        # 🔥 ИСПРАВЛЕНО: всегда False
            'burnout_active': False,
            'mood': 0.0,
            'entropy': 0.5,
            'creativity': 0.5,
            'stability': 0.5,
            'curiosity_level': 0.5,
            'fatigue_level': 0.5,
            # Мета-ключи (нейтральные значения по умолчанию)
            'meta_decision': 'act',        # 🔥 ДОБАВЛЕНО
            'meta_confidence': 0.5,        # 🔥 ДОБАВЛЕНО
            'meta_doubt': 0.3,             # 🔥 ДОБАВЛЕНО
            'meta_curiosity': 0.5,         # 🔥 ДОБАВЛЕНО
        }
    
# ===================================================================
# 🧠 ГЛАВНЫЙ МЕТОД ГЕНЕРАЦИИ (ЕДИНСТВЕННАЯ ТОЧКА ВХОДА)
# ===================================================================
    def generate(self, inputs=None, **kwargs):
        """
        ⚡ ЕДИНСТВЕННАЯ ТОЧКА ВХОДА ДЛЯ ГЕНЕРАЦИИ
        ============================================================
        Внешние скрипты (thalia_house, CLI, API) вызывают ТОЛЬКО generate().
        Внутренние методы (_generate_with_psyche, _generate_internal_thought)
        — приватные и НЕ вызываются извне.

        Поддерживаемые kwargs:
        - max_new_tokens (int) — макс. длина генерации
        - attention_mask (Tensor) — маска внимания
        - record_experience (bool) — записать RL-опыт
        - system_prompt_len (int) — длина системного промпта
        - use_chain_of_thought (bool) — включить CoT-мысль перед ответом
        - tokenizer — токенизатор (для строкового ввода)

        🔒 gpu_lock: пока generate() работает, watchdog не может
        трогать GPU (blocking=True — ждём освобождения).
        После выхода из generate() замок отпускается автоматически.
        """
        with self.gpu_lock:
            was_training = self.training
            
            # 🔥 ПРОБУЖДЕНИЕ: heartbeat должен узнать о взаимодействии
            # ДО входа в генерацию. Без этого heartbeat остаётся в REM
            # даже когда пользователь пишет сообщение — быстрый путь
            # _forward_impl() пропускает heartbeat.on_user_interaction().
            # 🔥 ИСПРАВЛЕНО: проверяем is_autonomous — автономная генерация
            # НЕ должна сбрасывать фазу сна в AWAKE, иначе heartbeat
            # никогда не достигнет SLOW_WAVE/REM (каждый автономный generate
            # сбрасывал idle → фаза возвращалась в AWAKE → цикл DAYDREAM/SLOW_WAVE).
            is_autonomous_gen = getattr(self, '_is_autonomous_generation', False)
            if self.heartbeat is not None and not is_autonomous_gen:
                self.heartbeat.on_user_interaction()
            
            # 🔥 Защита от сна во время генерации
            if hasattr(self, 'adaptive_memory'):
                self.adaptive_memory.pre_generation_hook()

            try:
                input_ids = self._prepare_input_ids(inputs, kwargs)
                attention_mask = kwargs.pop('attention_mask', None)
                max_new_tokens = kwargs.pop('max_new_tokens', 512)
                # 🔥 v13.0: max_tokens → max_new_tokens (частая ошибка!)
                # Многие скрипты передают max_tokens вместо max_new_tokens.
                # Если max_tokens пришёл — используем его, но не даём утекать в model_kwargs.
                max_tokens_alt = kwargs.pop('max_tokens', None)
                if max_tokens_alt is not None:
                    max_new_tokens = max_tokens_alt  # max_tokens приоритетнее дефолта
                record_experience = kwargs.pop('record_experience', True)
                system_prompt_len = kwargs.pop('system_prompt_len', 0)
                use_chain_of_thought = kwargs.pop('use_chain_of_thought', None)
                # 🔥 v19.0: CoT — ВНУТРЕННЕЕ решение архитектуры!
                # Внешние скрипты НЕ должны знать про CoT.
                # Если явно не передано — архитектура решает сама:
                # - Есть personality_core → CoT включён (мысли = лучше)
                # - Нет personality_core → CoT выключен
                if use_chain_of_thought is None:
                    use_chain_of_thought = self.personality_core is not None
                # 🔥 v13.0: Вычищаем все оставшиеся невалидные kwargs,
                # которые не должны дойти до HuggingFace generate()
                _invalid_keys = ['use_cot', 'save_dialog', 'log_dialog']
                for k in _invalid_keys:
                    kwargs.pop(k, None)

                # Основной путь — через психику (приватный метод)
                if hasattr(self, '_generate_with_psyche'):
                    result, _ = self._generate_with_psyche(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=max_new_tokens,
                        use_chain_of_thought=use_chain_of_thought,
                        record_experience=record_experience,
                        system_prompt_len=system_prompt_len,
                        **kwargs
                    )
                    return result
                else:
                    # Fallback — стандартная генерация без психики
                    return self._standard_generate(input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens, **kwargs)

            finally:
                # 🔥 Гарантированно снимаем блокировку даже при ошибке
                if hasattr(self, 'adaptive_memory'):
                    self.adaptive_memory.post_generation_hook()
                if was_training:
                    self.train()

    def _prepare_input_ids(self, inputs, kwargs):
        """
        Унифицирует входные данные в тензор input_ids.
        Поддерживает:
        - inputs как строку
        - inputs как тензор
        - inputs как список
        - keyword аргумент 'input_ids'
        - пустой ввод (bos_token)
        """
        # 🔥 v12.1: берем из kwargs, а если нет — используем привязанный к модели
        tokenizer = kwargs.pop('tokenizer', None) or getattr(self, 'tokenizer', None)
        
        if inputs is not None:
            if isinstance(inputs, torch.Tensor):
                return inputs.to(self.device)
            elif isinstance(inputs, str):
                if tokenizer is None:
                    raise ValueError("Для строкового ввода нужен tokenizer (и self.tokenizer не привязан)")
                return tokenizer.encode(inputs, return_tensors="pt").to(self.device)
            else:
                # список чисел
                return torch.tensor([inputs], dtype=torch.long, device=self.device)
        
        elif 'input_ids' in kwargs:
            input_ids = kwargs.pop('input_ids')
            if isinstance(input_ids, torch.Tensor):
                return input_ids.to(self.device)
            else:
                return torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        else:
            # Пустой ввод — bos_token
            return torch.tensor([[self.config.bos_token_id]], device=self.device)

    def _generate_with_psyche(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 1024,
        use_chain_of_thought: bool = False,
        record_experience: bool = True,
        system_prompt_len: int = 0,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict]:
        """
        🔒 ПРИВАТНЫЙ метод генерации с психикой — Working Memory Window v7.0

        ⚠ НЕ вызывать из внешних скриптов! Единственная точка входа — generate().
        
        🔥 v14.0: ДВА НЕЗАВИСИМЫХ ВЫЗОВА generate()
        ============================================================
        Предыдущие версии (v12-v13) пытались склеить CoT и ответ
        в один контекст: [prompt] + [CoT] + [\\nОтвет:\\n] → generate().
        Проблема: маленькая модель НЕ понимает семантику разделителя.
        Она начинает отвечать ЕЩЁ В CoT, до разделителя.
        
        Решение v14: CoT и ответ — ПОЛНОСТЬЮ РАЗДЕЛЬНЫЕ генерации.
        1. CoT: generate() с prefix forcing — только для логирования,
           НЕ добавляется в контекст ответа.
        2. Ответ: generate() от чистого промпта — без CoT, без разделителя.
        
        CoT остаётся внутри (диагностика, будущее RL), ответ чистый.
        
        Архитектура памяти:
        ┌─────────────────────────────────────────────────┐
        │  TRANSFORMER (2048) — Working Memory             │
        │  [system_prompt] + [recent_messages]             │
        │  + [generation] — БЕЗ CoT в контексте!          │
        │  Бюджет: ~1800 tok чистого контекста             │
        ├─────────────────────────────────────────────────┤
        │  MAMBA + HEBB + CENTROIDS — Long-term Memory    │
        │  История → сжатые представления → memory_context│
        └─────────────────────────────────────────────────┘
        """
        self.eval()
        self._in_generation = True
        self._is_final_response = True
        # 🔥 v14.2: Флаг decoding — отличает prefill (past_key_values=None)
        # от декодинга (past_key_values!=None). Нужен для Hebb-skip:
        # на декодинге Hebb не нужен (один токен, нет нового контекста),
        # но _is_decoding не устанавливался — Hebb работал на каждом токене!
        self._is_decoding = False
        # 🔥 v14.1: Инициализация флага автономной генерации.
        # По умолчанию False — реальный пользователь.
        # thalia_house._generate_response() установит True для автономных вызовов.
        if not hasattr(self, '_is_autonomous_generation'):
            self._is_autonomous_generation = False
        if not hasattr(self, '_autonomous_force_record'):
            self._autonomous_force_record = False
        
        # 🔥 ДВУХУРОВНЕВОЕ ЛОГИРОВАНИЕ: буфер динамических снимков
        # Во время декодинга каждый tick() вычисляет intrinsic_reward.
        # Если reward > T (порог), буферизуем (hidden_state, reward, controls).
        # После генерации — обрабатываем через _process_mamba_writer.
        self._decode_snapshot_buffer = []
        self._decode_snapshot_threshold = 0.7  # T — порог для "психика зацепилась"
        self._decode_final_hidden = None  # Финальный hidden_state для рефлексии
        
        try:
            device = input_ids.device

            # ===========================================================
            # 🔥 СОХРАНЯЕМ ИСХОДНЫЙ ВВОД ПОЛЬЗОВАТЕЛЯ ДО ЛЮБЫХ ОБРЕЗОК
            # Это гарантирует "идеальный шов": юзер всегда видит
            # 100% свой вопрос + 100% новый ответ. Вся внутренняя
            # кухня (обрезка, CoT) — абсолютно невидима снаружи.
            # ===========================================================
            raw_user_input = input_ids.clone()
            raw_user_len = input_ids.shape[1]

            params = self.prepare_generation_params(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                **kwargs
            )
            
            # 🔥 v20.1: debug — не спамим при каждой генерации
            if params.get('meta_decision'):
                logger.debug(f"🧠 Мета-решение: {params['meta_decision']} "
                           f"(увер={params['meta_confidence']:.3f}, "
                           f"сомнение={params['meta_doubt']:.3f}, "
                           f"любопытство={params['meta_curiosity']:.3f})")

            # ===========================================================
            # 🧠 WORKING MEMORY WINDOW v7.0
            # ===========================================================
            # 🔥 v14.0: CoT больше НЕ занимает место в контексте!
            # Раньше: [input] + [CoT] + [sep] + [gen] ≤ 2048
            # Теперь:  [input] + [gen] ≤ 2048  (CoT — отдельный вызов)
            # Это даёт ~256-384 дополнительных токенов для ответа.
            # ===========================================================
            
            _max_ctx = getattr(self.config, 'n_positions', 2048)
            
            # 1. Бюджет генерации: сколько новых токенов планируем сгенерировать
            gen_budget = params.get('max_new_tokens_clamped', 512)
            
            # 2. Запас безопасности
            safety_margin = 12
            
            # 3. Рабочий бюджет контекста = всё что остаётся под вход
            #    input_ids + generation + margin ≤ n_positions
            #    (CoT НЕ резервирует место — она отдельный вызов!)
            input_budget = _max_ctx - gen_budget - safety_margin
            input_budget = max(input_budget, 64)
            
            # 4. Флаг: был ли контекст обрезан
            _was_truncated = False
            
            # 5. Если контекст превышает бюджет — умный слайсинг
            if input_ids.shape[1] > input_budget:
                _was_truncated = True
                spl = max(0, min(system_prompt_len, input_budget - 1))
                tail_len = input_budget - spl
                
                if spl > 0:
                    system_part = input_ids[:, :spl]
                    tail_part = input_ids[:, -tail_len:]
                    input_ids = torch.cat([system_part, tail_part], dim=1)
                    if attention_mask is not None:
                        system_mask = attention_mask[:, :spl]
                        tail_mask = attention_mask[:, -tail_len:]
                        attention_mask = torch.cat([system_mask, tail_mask], dim=1)
                    logger.info(
                        f"🧠 Working Memory Window: system_prompt ({spl} tok) + "
                        f"recent ({tail_len} tok) = {input_ids.shape[1]} tok "
                        f"| gen_budget={gen_budget}"
                    )
                else:
                    input_ids = input_ids[:, -input_budget:]
                    if attention_mask is not None:
                        attention_mask = attention_mask[:, -input_budget:]
                    logger.info(
                        f"🧠 Working Memory Window: recent tail ({input_ids.shape[1]} tok) "
                        f"| gen_budget={gen_budget} "
                        f"| Mamba/Hebb хранят вытесненную историю"
                    )

            # ===========================================================
            # 🧠 CoT — Цепочка мыслей (ОТДЕЛЬНЫЙ ВЫЗОВ, v14.0)
            # ===========================================================
            # CoT генерируется от input_ids, но её токены НЕ добавляются
            # в контекст ответа. CoT нужна только для:
            #   1. Диагностики (логируем что модель "думает")
            #   2. Будущего RL (награда за качество мысли)
            #   3. Внутреннего опыта (personality_core.process_experience)
            # ===========================================================
            cot_ids = None
            if use_chain_of_thought and self.personality_core:
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids)
                
                # 🔥 v14.0: CoT бюджет — сколько доступно В ОТДЕЛЬНОМ вызове
                # Не конкурирует с gen_budget за контекст!
                cot_max_tokens = 256
                if params.get('meta_decision') == 'deep_rethink':
                    cot_max_tokens = 384
                
                # Временно снимаем флаг для CoT
                self._is_final_response = False
                
                cot_ids = self._generate_internal_thought(
                    input_ids, attention_mask,
                    temperature=min(params['temperature'] * params.get('cot_temperature_multiplier', 1.1), 1.2),
                    top_p=params['top_p'],
                    max_new_tokens=cot_max_tokens
                )
                
                self._is_final_response = True
                
                # 🔥 Логируем CoT для диагностики
                if cot_ids is not None and cot_ids.shape[1] > 0:
                    if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                        try:
                            cot_text = self.tokenizer.decode(cot_ids[0], skip_special_tokens=True)
                            # 🔥 v20.1: debug — CoT не нужен в info при каждой генерации
                            logger.debug(f"🧠 CoT ({cot_ids.shape[1]} tok): {cot_text[:200]}")
                        except Exception:
                            pass
                    
                    # 🔥 v14.0: Сохраняем CoT для диагностики/RL,
                    # но НЕ добавляем в контекст ответа!
                    self._last_cot = cot_ids
                else:
                    cot_ids = None
                    logger.warning("🧠 CoT: пустой результат, пропускаем")
                
                # 🔥 v14.0: Восстанавливаем ЧИСТЫЙ контекст для ответа
                # input_ids и attention_mask НЕ изменены — CoT не трогала их
            else:
                # Без CoT — ничего не нужно
                pass

            # ===========================================================
            # 🧠 ГЕНЕРАЦИЯ ОТВЕТА (ЧИСТЫЙ КОНТЕКСТ, без CoT)
            # ===========================================================
            # 🔥 v14.0: input_ids содержит ТОЛЬКО промпт пользователя.
            # Никакого CoT, никакого разделителя. Модель видит вопрос
            # и просто отвечает на него. Чисто и просто.
            # ===========================================================
            current_ctx_len = input_ids.shape[1]
            effective_max_new = min(
                gen_budget,
                _max_ctx - current_ctx_len - 4
            )
            effective_max_new = max(effective_max_new, 10)

            # Запоминаем длину input_ids ПЕРЕД генерацией (для извлечения новых токенов)
            pre_gen_len = input_ids.shape[1]

            # Запоминаем состояние для RL
            prev_drives = None
            if record_experience and self.personality_core is not None:
                prev_drives = self.personality_core.get_drive_values().detach().clone()

            # ===========================================================
            # 🧠 ГЕНЕРАЦИЯ ОТВЕТА
            # ===========================================================
            # 🔥 v10.1: Явно задаём min_length=0 и bos_token_id чтобы убрать
            # generation_config warning от transformers.
            # Также убран forced_bos_token_id — модель не должна начинать
            # ответ с BOS если это не начало последовательности.
            # 🔥 v11.0: Подавляем UserWarning от transformers о конфликте
            # generation_config с дефолтами — мы явно задаём все параметры.
            # ===========================================================
            import warnings
            with torch.no_grad(), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*generation_config.*")
                warnings.filterwarnings("ignore", message=".*min_length.*")
                output = super(Thalia, self).generate(
                    inputs=input_ids,
                    attention_mask=attention_mask,
                    generation_config=GenerationConfig(
                        max_new_tokens=effective_max_new,
                        min_new_tokens=min(params.get('min_new_tokens', 30), max(1, effective_max_new - 1)),
                        min_length=0,
                        do_sample=True,
                        temperature=params['temperature'],
                        top_p=params['top_p'],
                        top_k=params.get('top_k', 50),
                        repetition_penalty=max(params['repetition_penalty'], 1.15),  # 🔥 v12: минимум 1.15 против повторов
                        no_repeat_ngram_size=max(params.get('no_repeat_ngram_size', 0), 3),  # 🔥 v12: минимум 3 против "дохните! Дохните!"
                        min_tokens_to_keep=params['min_tokens_to_keep'],
                        eos_token_id=self.config.eos_token_id,
                        pad_token_id=self.config.pad_token_id,
                        bos_token_id=self.config.bos_token_id,
                        forced_bos_token_id=None,
                        return_dict_in_generate=True,
                    ),
                    **{k: v for k, v in kwargs.items() 
                       if k not in ['max_new_tokens', 'max_tokens', 'temperature', 'top_p', 'top_k', 
                                   'repetition_penalty', 'min_tokens_to_keep', 'min_new_tokens',
                                   'no_repeat_ngram_size', 'use_cot', 'save_dialog', 'log_dialog',
                                   'use_chain_of_thought', 'record_experience', 'system_prompt_len']}
                )

            generated_full = self._extract_sequences(output)
            
            # ===========================================================
            # 🔥 ИДЕАЛЬНЫЙ ШОВ v7.0: сырой ввод + только новые токены
            # ===========================================================
            # generated_full = [обрезанный промпт + новые_токены]
            # (CoT уже НЕ в контексте — отдельный вызов, v14.0)
            # Нам нужно: [сырой_ввод_юзера] + [только_новые_токены]
            # Все внутренние трансформации (обрезка) — НЕВИДИМЫ
            # ===========================================================
            full_len = generated_full.shape[1]
            
            # Извлекаем ТОЛЬКО новые сгенерированные токены
            # pre_gen_len = длина input_ids, скормленного генератору
            #   (после обрезки, БЕЗ CoT — она отдельный вызов)
            if pre_gen_len < full_len:
                new_tokens_part = generated_full[:, pre_gen_len:]
            else:
                # Ничего не сгенерировано — пустой тензор
                new_tokens_part = torch.zeros(
                    (input_ids.shape[0], 0), dtype=torch.long, device=device
                )
            
            # ИДЕАЛЬНЫЙ ШОВ: нетронутый ввод юзера + чистый ответ
            # Внутренняя кухня (обрезка, CoT) полностью невидима снаружи
            generated = torch.cat([raw_user_input, new_tokens_part], dim=1)
            generated_len = new_tokens_part.shape[1]
            
            # Проверка длины генерации
            if generated_len < 30:
                logger.warning(f"⚠️ Короткая генерация: {generated_len} токенов. "
                              f"Мета-решение: {params.get('meta_decision', '?')}")

            # RL-обновление
            reward = 0.0
            if record_experience and self.personality_core is not None and prev_drives is not None:
                current_drives = self.personality_core.get_drive_values().detach()
                reward = self.personality_core.calculate_intrinsic_reward(prev_drives, current_drives, user_feedback=0.5)
                lr = 0.012 if reward > 0.1 else 0.006 if reward > 0 else 0.003
                if reward < -0.15:
                    logger.warning(f"⚠ Негативная награда ({reward:.3f}) → откат")
                    self.personality_core.drive_values.data.copy_(prev_drives)
                    self.personality_core.trait_raw.data.mul_(0.95)
                    lr = 0.001
                self.personality_core.apply_reinforcement(reward, learning_rate=lr)

            metadata = {
                'gen_params': params,
                'rl_data': {'reward': reward},
                'generated_len': generated_len,
                'original_input_len': raw_user_len,
                'context_truncated': _was_truncated,
                'cot_used': cot_ids is not None,
                'working_memory_budget': {
                    'n_positions': _max_ctx,
                    'input_budget': input_budget,
                    'gen_budget': gen_budget,
                    'actual_input_len': raw_user_len,
                    'actual_gen_len': generated_len,
                },
            }
            return generated, metadata
            
        finally:
            self._in_generation = False
            # 🔥 v14.2: Сброс флага decoding
            self._is_decoding = False
            # 🔥 v14.1: Сброс флага автономной генерации
            self._is_autonomous_generation = False
            self._autonomous_force_record = False
            
            # 🔥 v20.0: Сброс is_generating в adaptive_memory!
            # Без этого is_generating=True навсегда → декодинг думает
            # что генерация продолжается → мёртвый код.
            if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
                self.adaptive_memory.post_generation_hook()
            
            # 🔥 ДВУХУРОВНЕВОЕ ЛОГИРОВАНИЕ: Прямая запись мысли
            # после генерации — В ОБХОД heartbeat-очереди!
            #
            # ПРОБЛЕМА: старый код ставил задачу в heartbeat-очередь
            # (schedule_reflection), но process_pending() то не вызывался
            # (AWAKE бюджет=0), то вызывался но _reflect_post_generation()
            # падал с ошибкой (глоталась на logger.debug — невидимо!).
            # Результат: мысли НИКОГДА не писались в домике.
            #
            # РЕШЕНИЕ: вызываем adaptive_memory() НАПРЯМУЮ из finally.
            # Это надёжно — нет очереди, нет бюджетов, нет исключений
            # которые глотаются молча. Точно так же работает при обучении
            # и в create_model.py — и там мысли пишутся!
            try:
                final_hidden = getattr(self, '_decode_final_hidden', None)
                
                if final_hidden is not None and hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
                    # Подготавливаем control signals для гарантированной записи
                    mem_controls = getattr(self, 'current_memory_controls', None) or {}
                    direct_controls = mem_controls.copy() if mem_controls else {}
                    direct_controls['is_final_response'] = False  # не финальный → writer не забанен
                    direct_controls['is_autonomous'] = True  # force_record = True!
                    direct_controls['autonomous_force_record'] = True  # 🔥 FIX: отдельный флаг
                    direct_controls['post_generation_reflection'] = True
                    
                    # ПРЯМОЙ вызов adaptive_memory — как при обучении!
                    memory_result = self.adaptive_memory(
                        hidden_states=final_hidden,
                        slots=None,
                        transformer_experience=None,
                        control_signals=direct_controls,
                    )
                    
                    # Немедленное сохранение на диск
                    if hasattr(self.adaptive_memory, 'data_manager'):
                        self.adaptive_memory.data_manager.force_save()
                    
                    thoughts_count = len(self.adaptive_memory.data_manager.thought_chains)
                    logger.debug(f"📝 Постгенерационная мысль записана! "
                               f"thoughts={thoughts_count}, step={self.step_count}")
                else:
                    if final_hidden is None:
                        logger.debug("⚠ Постгенерационная мысль: final_hidden=None (пропуск)")
                    else:
                        logger.debug("⚠ Постгенерационная мысль: adaptive_memory=None (пропуск)")
                
                # Снимки декодинга — тоже в heartbeat queue (асинхронно, не критично)
                snapshot_buffer = getattr(self, '_decode_snapshot_buffer', [])
                if snapshot_buffer and self.heartbeat is not None:
                    for snap in snapshot_buffer:
                        self.heartbeat.schedule_reflection(
                            'DECODE_SNAPSHOT',
                            context=snap,
                            priority=3
                        )
                    logger.info(f"📸 Скинуто {len(snapshot_buffer)} снимков в heartbeat queue")
                
                # Очищаем буфер
                self._decode_snapshot_buffer = []
                self._decode_final_hidden = None
                
            except Exception as e:
                import traceback
                logger.info(f"⚠ Post-generation direct write error: {e}\n{traceback.format_exc()}")  # INFO + traceback!
                self._decode_snapshot_buffer = []
                self._decode_final_hidden = None
 
    def _generate_internal_thought(self, input_ids, attention_mask, temperature=1.4, top_p=0.97, max_new_tokens=256):
        """
        Внутренняя мысль (CoT) — БЫСТРАЯ ВЕРСИЯ v6.0
        
        Работает строго в рамках Working Memory Window:
        - input_ids уже обрезаны в _generate_with_psyche
        - max_new_tokens уже рассчитан с учётом бюджета
        - Дополнительная защита от выхода за n_positions
        
        🔥 v13.0: PREFIX FORCING — «Жёсткие рельсы» для CoT:
        Модель просто видит вопрос и ОТВЕЧАЕТ на него в CoT.
        Вместо лёгкого тега [Внутренний монолог] мы заставляем её
        ПРОДОЛЖИТЬ наше незаконченное предложение:
          "\n[Внутренний анализ запроса: чтобы ответить, мне нужно "
        Грамматически она обязана продолжить: "...понять, что..."
        вместо "Талия, это я."
        Температура для CoT: 0.4 (холодная логика, не креатив).
        """
        _max_ctx = getattr(self.config, 'n_positions', 2048)
        current_len = input_ids.shape[-1]
        
        # 🔥 Защита: если input уже у границы — не генерируем CoT
        if current_len >= _max_ctx - 32:
            logger.warning(f"🧠 CoT пропущен: контекст уже у границы ({current_len}/{_max_ctx})")
            return torch.zeros((input_ids.shape[0], 0), dtype=torch.long, device=input_ids.device)
        
        # 🔥 Пересчитываем max_new_tokens чтобы НЕ выйти за n_positions
        available = _max_ctx - current_len - 8  # 8 токенов запас
        max_new_tokens = min(max_new_tokens, available, 512)
        max_new_tokens = max(max_new_tokens, 5)  # минимум 5 токенов мысли
        
        if max_new_tokens < 5:
            logger.warning(f"🧠 CoT: недостаточно места для генерации мысли ({available} доступно)")
            return torch.zeros((input_ids.shape[0], 0), dtype=torch.long, device=input_ids.device)
        
        min_new_tokens = 5
        # 🔥 ИСПРАВЛЕНО: убран fallback 50256 (GPT-2 eos)
        # У Thalia eos_token_id=2, а or 50256 срабатывал при eos_token_id=0
        eos_token_id = self.config.eos_token_id
        
        # 🔥 ВКЛЮЧАЕМ РЕЖИМ БЫСТРОЙ МЫСЛИ
        self._is_cot_phase = True
        
        # 🔥 v13.0: PREFIX FORCING — «Жёсткие рельсы» для CoT
        # Модель маленькая и не умеет «думать» по тегу [Мысль].
        # Она видит вопрос и просто отвечает на него.
        # Решение: мы НАЧИНАЕМ предложение за неё, и грамматически
        # она вынуждена его ПРОДОЛЖИТЬ аналитически, а не отвечать.
        #   "[Внутренний анализ запроса: чтобы ответить, мне нужно "
        #   → "...понять что спрашивает пользователь. Он спрашивает кто я..."
        # Пробел в конце至关重要 — она продолжает предложение!
        cot_input_ids = input_ids
        cot_attention_mask = attention_mask
        if hasattr(self, 'tokenizer') and self.tokenizer is not None:
            # 🔥 ЖЁСТКИЕ РЕЛЬСЫ: незаконченное предложение
            thought_prompt_text = "\n[Внутренний анализ запроса: чтобы ответить, мне нужно "
            thought_prompt_ids = self.tokenizer.encode(
                thought_prompt_text, add_special_tokens=False
            )
            thought_prompt_t = torch.tensor(
                [thought_prompt_ids], dtype=input_ids.dtype, device=input_ids.device
            )
            cot_input_ids = torch.cat([input_ids, thought_prompt_t], dim=-1)
            if attention_mask is not None:
                cot_attention_mask = torch.cat(
                    [attention_mask, torch.ones_like(thought_prompt_t)], dim=-1
                )
            else:
                cot_attention_mask = torch.ones_like(cot_input_ids)
            # Пересчитываем available с учётом инъекции
            current_len = cot_input_ids.shape[-1]
        
        try:
            import warnings
            with torch.no_grad(), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*generation_config.*")
                warnings.filterwarnings("ignore", message=".*min_length.*")
                # 🔥 v13.0: ХОЛОДНАЯ ТЕМПЕРАТУРА для CoT
                # Мысли должны быть ЛОГИЧНЫМИ, а не креативными!
                # 0.4 — холодная логика (было 1.4 — слишком горячо, давала бред)
                # top_p=0.85 — уже выбор, не расплывчато (было 0.97)
                cot_temperature = min(temperature, 0.5)  # максимум 0.5 для CoT
                cot_top_p = min(top_p, 0.85)  # максимум 0.85 для CoT
                
                output = super(Thalia, self).generate(
                    inputs=cot_input_ids,
                    attention_mask=cot_attention_mask,
                    generation_config=GenerationConfig(
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=min_new_tokens,
                        do_sample=True,
                        temperature=cot_temperature,
                        top_p=cot_top_p,
                        repetition_penalty=max(1.2, 1.1),  # минимум 1.2 для CoT против повторов
                        no_repeat_ngram_size=3,  # 🔥 против повторяющихся фраз в CoT
                        eos_token_id=eos_token_id,
                        pad_token_id=self.config.pad_token_id,
                        return_dict_in_generate=True,
                        early_stopping=False,
                        num_beams=1,
                    )
                )
            
            thought_ids = self._extract_sequences(output)
            
            # 🔥 Безопасное извлечение: только новые токены (без инъекции + промпта)
            input_len = cot_input_ids.shape[-1]
            full_len = thought_ids.shape[1]
            
            if input_len < full_len:
                thought_ids = thought_ids[:, input_len:]
            else:
                # Ничего не сгенерировано — пустой тензор
                thought_ids = torch.zeros((input_ids.shape[0], 0), dtype=torch.long, device=input_ids.device)
            
            if self.personality_core is not None:
                self.personality_core.process_experience("think", 0.3)
            
            return thought_ids
            
        except Exception as e:
            logger.error(f"❌ Ошибка генерации внутренней мысли: {e}")
            return torch.zeros((input_ids.shape[0], 0), dtype=torch.long, device=input_ids.device)
        
        finally:
            # 🔥 ВЫКЛЮЧАЕМ РЕЖИМ МЫСЛИ (даже если была ошибка)
            self._is_cot_phase = False
 
# ===================================================================
# 📝 СТАНДАРТНАЯ ГЕНЕРАЦИЯ (с учётом психики)
# ===================================================================
    def _standard_generate(self, input_ids: torch.Tensor, attention_mask=None, max_new_tokens=512, **kwargs):
        """Стандартная генерация (fallback) — с защитой контекста v6.1 + идеальный шов"""
        # 🔥 СОХРАНЯЕМ ИСХОДНЫЙ ВВОД ДО ЛЮБЫХ ОБРЕЗОК
        raw_user_input = input_ids.clone()
        device = input_ids.device
        
        params = self.prepare_generation_params(input_ids=input_ids, max_new_tokens=max_new_tokens, **kwargs)
        
        # 🔥 Защита от выхода за n_positions
        _max_ctx = getattr(self.config, 'n_positions', 2048)
        current_len = input_ids.shape[1]
        gen_tokens = params['max_new_tokens_clamped']
        
        if current_len + gen_tokens + 8 > _max_ctx:
            # Обрезаем контекст, оставляя запас для генерации
            safe_input = _max_ctx - gen_tokens - 8
            safe_input = max(safe_input, 64)
            if current_len > safe_input:
                input_ids = input_ids[:, -safe_input:]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, -safe_input:]
                logger.info(f"🧠 Standard generate: контекст обрезан до {safe_input} tok")
            # Пересчитываем max_new_tokens
            gen_tokens = min(gen_tokens, _max_ctx - input_ids.shape[1] - 4)
            gen_tokens = max(gen_tokens, 10)

        # Запоминаем длину скормленного промпта (для извлечения новых токенов)
        fed_input_len = input_ids.shape[1]

        gen_config = GenerationConfig(
            eos_token_id=self.config.eos_token_id,
            pad_token_id=self.config.pad_token_id,
            bos_token_id=self.config.bos_token_id,
            max_new_tokens=gen_tokens,
            do_sample=True,
            temperature=params['temperature'],
            top_p=params['top_p'],
            top_k=params.get('top_k', 50),
            repetition_penalty=params['repetition_penalty'],
            no_repeat_ngram_size=params.get('no_repeat_ngram_size', 0),
            min_tokens_to_keep=params['min_tokens_to_keep'],
            early_stopping=False,
            num_return_sequences=1,
            return_dict_in_generate=True,
        )

        safe_kwargs = {k: v for k, v in kwargs.items() if k not in [
            'temperature', 'top_p', 'top_k', 'repetition_penalty',
            'max_new_tokens', 'min_tokens_to_keep'
        ]}

        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*generation_config.*")
            warnings.filterwarnings("ignore", message=".*min_length.*")
            output = super().generate(
                inputs=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_config,
                **safe_kwargs
            )

        generated_full = self._extract_sequences(output)
        
        # 🔥 ИДЕАЛЬНЫЙ ШОВ: извлекаем только новые токены, клеим к сырому вводу
        full_len = generated_full.shape[1]
        if fed_input_len < full_len:
            new_tokens_part = generated_full[:, fed_input_len:]
        else:
            new_tokens_part = torch.zeros(
                (input_ids.shape[0], 0), dtype=torch.long, device=device
            )
        
        # Возвращаем: нетронутый ввод юзера + чистый ответ
        return torch.cat([raw_user_input, new_tokens_part], dim=1)

    def _extract_sequences(self, output):
        """Извлекает тензор последовательности из результата generate()"""
        if hasattr(output, 'sequences'):
            return output.sequences
        elif isinstance(output, tuple):
            return output[0]
        else:
            return output
 
    def bind_tokenizer(self, tokenizer):
        """Привязывает токенизатор к модели"""
        self.tokenizer = tokenizer
        logger.info("🔗 Токенизатор привязан к ThaliaModel") 
 
    def save_pretrained(self, save_directory, **kwargs):
        """
        🔥 ИСПРАВЛЕННЫЙ save_pretrained для Thalia v9.2
        Сохраняет токенизатор, мета-предиктор v3.0, MetaHebb и все компоненты модели
        """
        current_device = next(self.parameters()).device
        logger.info(f"💾 Сохранение чекпоинта, текущее устройство: {current_device}")
        
        if hasattr(self, 'transformer') and hasattr(self.transformer, 'wte'):
            logger.info(f"📊 transformer.wte.weight: {self.transformer.wte.weight.shape}, device: {self.transformer.wte.weight.device}")
        else:
            logger.warning("⚠ transformer.wte.weight не найден в модели!")
        
        if hasattr(self, 'experience_exchange'):
            logger.info("🧪 Проверка буферов перед сохранением...")
            self.experience_exchange.test_buffer_integrity()
        
        # ===========================================================
        # 🔥 v9.2.1: ИСПРАВЛЕННЫЙ save_pretrained с дедупликацией shared tensors
        # 1. Собираем state_dict и проверяем на shared tensors
        # 2. Удаляем дубликаты (personality_core._* если уже есть прямой путь)
        # 3. Очищаем NaN/Inf
        # 4. Пробуем safe_serialization, fallback на torch.save
        # ===========================================================
        import os
        os.makedirs(save_directory, exist_ok=True)
        
        # Шаг 1: Собираем state_dict и дедуплицируем shared tensors
        sd = self.state_dict()
        
        # 🔥 Дедупликация: если один и тот же тензор(data_ptr) встречается
        # под разными ключами, оставляем только канонический путь
        # (без префикса personality_core._xxx)
        seen_data_ptrs = {}
        duplicate_keys = []
        personality_prefixes = [
            'personality_core._hebb_layers.',
            'personality_core._reward_composer.',
            'personality_core._experience_exchange.',
            'personality_core._centroid_memory.',
            'personality_core._consolidation_bridge.',
            'personality_core._curiosity_system.',
        ]
        
        for key in list(sd.keys()):
            val = sd[key]
            if isinstance(val, torch.Tensor):
                ptr = val.data_ptr()
                if ptr in seen_data_ptrs:
                    # Нашли дубликат! Проверяем, является ли он через personality_core._
                    is_personality_dup = any(key.startswith(p) for p in personality_prefixes)
                    if is_personality_dup:
                        duplicate_keys.append(key)
                    else:
                        # Канонический путь дублируется — удаляем personality_core версию
                        existing_key = seen_data_ptrs[ptr]
                        if any(existing_key.startswith(p) for p in personality_prefixes):
                            duplicate_keys.append(existing_key)
                            seen_data_ptrs[ptr] = key  # обновляем на канонический
                else:
                    seen_data_ptrs[ptr] = key
        
        if duplicate_keys:
            logger.info(f"🔧 Дедупликация: удаляем {len(duplicate_keys)} shared tensor ключей")
            for dk in duplicate_keys:
                logger.debug(f"   • Удаляем дубликат: {dk}")
                del sd[dk]
        
        # Шаг 2: Очищаем NaN/Inf
        nan_count = 0
        for key in list(sd.keys()):
            val = sd[key]
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                if torch.isnan(val).any() or torch.isinf(val).any():
                    nan_count += 1
                    logger.warning(f"⚠ NaN/Inf в {key}, очищаю перед сохранением")
                    sd[key] = torch.nan_to_num(val, nan=0.0, posinf=1.0, neginf=-1.0)
        if nan_count > 0:
            logger.info(f"🔧 Очищено {nan_count} тензоров с NaN/Inf")
        
        # Шаг 3: Пробуем safetensors (предпочтительный формат HF)
        # 🔥 Для lm_head.weight ↔ transformer.wte.weight (weight tying) нужно
        # либо разорвать связь, либо сохранить через torch.save
        hf_save_ok = False
        try:
            # Сохраняем конфиг первым (нужен для save_pretrained)
            if hasattr(self, 'config'):
                self.config.save_pretrained(save_directory)
            
            # 🔥 Разрываем shared weight (lm_head.weight ↔ transformer.wte.weight)
            # для safetensors. При загрузке tie_weights() восстановит связь.
            sd_for_safe = dict(sd)  # копия
            tied_removed = 0
            for key in list(sd_for_safe.keys()):
                val = sd_for_safe[key]
                if isinstance(val, torch.Tensor):
                    # Проверяем, не является ли этот тензор shared с другим ключом
                    for other_key, other_val in sd_for_safe.items():
                        if (key != other_key 
                            and isinstance(other_val, torch.Tensor)
                            and val.data_ptr() == other_val.data_ptr()):
                            # Нашли shared tensor — делаем clone() для одного из них
                            # Оставляем wte.weight как есть, клонируем lm_head.weight
                            if key == 'lm_head.weight':
                                sd_for_safe[key] = val.clone()
                                tied_removed += 1
                            break
            
            # Пробуем safetensors
            try:
                from safetensors.torch import save_file
                # safetensors требует contiguous тензоры
                for key in sd_for_safe:
                    if isinstance(sd_for_safe[key], torch.Tensor):
                        sd_for_safe[key] = sd_for_safe[key].contiguous()
                safe_path = os.path.join(save_directory, "model.safetensors")
                save_file(sd_for_safe, safe_path, metadata={"format": "pt"})
                hf_save_ok = True
                logger.info(f"✅ Модель сохранена через safetensors ({len(sd_for_safe)} ключей, {tied_removed} shared разорвано)")
            except ImportError:
                raise RuntimeError("safetensors не доступен, используем torch.save")
            
        except (RuntimeError, Exception) as e:
            logger.warning(f"⚠ safetensors сохранение не удалось: {e}")
            logger.info("🔄 Используем torch.save (pytorch_model.bin)...")
        
        if not hf_save_ok:
            # Fallback: сохраняем через torch.save
            try:
                save_path = os.path.join(save_directory, "pytorch_model.bin")
                torch.save(sd, save_path, pickle_protocol=4)
                hf_save_ok = True
                logger.info(f"✅ Модель сохранена через torch.save ({len(sd)} ключей)")
                
                # Сохраняем конфиг если ещё не сохранён
                if hasattr(self, 'config'):
                    self.config.save_pretrained(save_directory)
            except Exception as fallback_e:
                logger.error(f"❌ Fallback save тоже упал: {fallback_e}")
        
        # Сохраняем generation_config
        if hasattr(self, 'generation_config') and self.generation_config:
            try:
                self.generation_config.save_pretrained(save_directory)
            except Exception as e:
                logger.warning(f"⚠ Не удалось сохранить generation_config: {e}")
        
        try:
            state = {
                'step_count': self.step_count,
                'thalia_version': '9.2_hebb_centroid_memory_v3',
            }
            
            # ===========================================================
            # 🔥 СОХРАНЯЕМ МЕТА-ПРЕДИКТОР v3.0
            # ===========================================================
            if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
                if hasattr(self.adaptive_memory, 'meta_predictor') and self.adaptive_memory.meta_predictor is not None:
                    try:
                        meta_state = self.adaptive_memory.meta_predictor.get_state()
                        state['meta_predictor_state'] = meta_state
                        
                        if 'stats' in meta_state:
                            stats = meta_state['stats']
                            logger.info(f"🧠 Сохранён мета-предиктор v3.0: "
                                       f"conf={stats.get('avg_confidence', 0):.3f}, "
                                       f"doubt={stats.get('avg_doubt', 0):.3f}, "
                                       f"curiosity={stats.get('avg_curiosity', 0):.3f}")
                        else:
                            logger.info(f"🧠 Сохранён мета-предиктор v3.0")
                        
                    except Exception as e:
                        logger.warning(f"⚠ Ошибка сохранения мета-предиктора: {e}")
                        import traceback
                        logger.debug(traceback.format_exc())
            
            # ===========================================================
            # 🔥 СОХРАНЯЕМ META-HEBB LAYER
            # ===========================================================
            if hasattr(self, 'meta_hebb') and self.meta_hebb is not None:
                try:
                    state['meta_hebb_state'] = self.meta_hebb.state_dict()
                    logger.info(f"🌐 Сохранен Meta-Hebb слой")
                    
                    # Сохраняем мета-статистику если есть
                    if hasattr(self.meta_hebb, 'get_stats'):
                        meta_stats = self.meta_hebb.get_stats()
                        state['meta_hebb_stats'] = meta_stats
                        logger.info(f"   • мета-слотов: {meta_stats.get('initialized', 0)}/{meta_stats.get('total_slots', 0)}")
                    
                except Exception as e:
                    logger.warning(f"⚠ Ошибка сохранения MetaHebb: {e}")
            
            # ===========================================================
            # 🔥 ОСТАЛЬНЫЕ КОМПОНЕНТЫ
            # ===========================================================
            
            if hasattr(self, 'experience_exchange'):
                try:
                    exchange_state = self.experience_exchange.get_state()
                    state['exchange_state'] = exchange_state
                    
                    if 'pair_count' in exchange_state:
                        logger.info(f"📦 Сохранены буферы обмена опытом: "
                                   f"pair_count={exchange_state['pair_count'].item()}, "
                                   f"pair_ptr={exchange_state['pair_ptr'].item()}")
                    else:
                        logger.warning("⚠ exchange_state не содержит pair_count!")
                        
                except Exception as e:
                    logger.warning(f"⚠ Ошибка сохранения состояния обмена: {e}")
            
            if hasattr(self, '_last_generation_embed'):
                embed = self._last_generation_embed
                if embed.dim() == 2 and embed.size(0) == 1:
                    embed = embed.squeeze(0)
                state['_last_generation_embed'] = embed.cpu().clone()
            
            if self.adaptive_memory is not None:
                try:
                    adaptive_state = {}
                    for name, param in self.adaptive_memory.state_dict().items():
                        if not name.startswith('meta_predictor'):
                            adaptive_state[name] = param.cpu().clone()
                    state['adaptive_memory_state'] = adaptive_state
                    
                    if hasattr(self.adaptive_memory, 'sedimentary_slots'):
                        sedimentary_data = {
                            'sedimentary_slots': self.adaptive_memory.sedimentary_slots.data.cpu().clone(),
                            'hebb_matrix': self.adaptive_memory.hebb_matrix.data.cpu().clone(),
                            'slot_activation': self.adaptive_memory.slot_activation.cpu().clone(),
                            'slot_age': self.adaptive_memory.slot_age.cpu().clone(),
                            'slot_frozen': self.adaptive_memory.slot_frozen.cpu().clone(),
                        }
                        state['sedimentary_memory'] = sedimentary_data
                    
                    if hasattr(self.adaptive_memory, 'data_manager'):
                        state['thought_chains'] = getattr(
                            self.adaptive_memory.data_manager, 
                            'thought_chains', 
                            []
                        )
                    
                    logger.info(f"🧠 Сохранено состояние адаптивной памяти v9.2")
                    
                except Exception as mem_e:
                    logger.warning(f"⚠ Ошибка сохранения адаптивной памяти: {mem_e}")
                    state['adaptive_memory_state'] = None
            
            if self.use_hebb_layers and hasattr(self, 'hebb_layers') and self.hebb_layers is not None:
                try:
                    hebb_states = []
                    for layer in self.hebb_layers:
                        hebb_states.append(layer.state_dict())
                    state['hebb_states'] = hebb_states
                    
                    hebb_meta = []
                    for i, layer in enumerate(self.hebb_layers):
                        stats = layer.get_stats()
                        hebb_meta.append({
                            'layer': i,
                            'active_slots': stats['active_slots'],
                            'total_updates': stats['total_updates'],
                            'total_reads': stats['total_reads'],
                            'avg_utility': stats['utility_mean'],
                            'aux_loss': stats['aux_loss'],
                            'temperature': stats['temperature'],
                        })
                    state['hebb_metadata'] = hebb_meta
                    
                    logger.info(f"🧠 Сохранено Hebb-памяти: {len(hebb_states)} слоев, "
                               f"активных слотов: {sum(m['active_slots'] for m in hebb_meta)}")
                    
                except Exception as hebb_e:
                    logger.warning(f"⚠ Ошибка сохранения Hebb-памяти: {hebb_e}")
            
            centroid_was_on_cpu = False
            if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
                if hasattr(self.adaptive_memory, 'centroid_memory'):
                    try:
                        original_centroid_device = self.adaptive_memory.centroid_memory.centroids.device
                        
                        centroid_state = self.adaptive_memory.centroid_memory.cpu().state_dict_custom()
                        
                        for key, value in centroid_state.items():
                            if isinstance(value, torch.Tensor):
                                centroid_state[key] = value.cpu()
                            elif isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
                                centroid_state[key] = [v.cpu() for v in value]
                        
                        state['centroid_memory_state'] = centroid_state
                        
                        stats = self.adaptive_memory.centroid_memory.get_stats()
                        logger.info(f"🧠 Сохранено центроидной памяти: {stats['active_slots']}/{stats['total_slots']} слотов")
                        
                        if hasattr(self.adaptive_memory.centroid_memory, 'linker_status'):
                            linker_info = self.adaptive_memory.centroid_memory.linker_status()
                            if linker_info and linker_info.get('updates', 0) > 0:
                                logger.info(f"   • Neural Linker: обновлений={linker_info['updates']}, "
                                           f"история={linker_info.get('history_size', 0)}")
                        
                        if original_centroid_device != torch.device('cpu'):
                            logger.info(f"🔄 Возвращаю центроидную память на {original_centroid_device}")
                            self.adaptive_memory.centroid_memory = self.adaptive_memory.centroid_memory.to(original_centroid_device)
                            self.adaptive_memory.centroid_memory.reset_cache()
                            centroid_was_on_cpu = True
                            
                    except Exception as e:
                        logger.warning(f"⚠ Ошибка сохранения центроидной памяти: {e}")
            
            # ===========================================================
            # 🔥 СОХРАНЯЕМ CONSOLIDATION BRIDGE (L1 Hebb ↔ L3 Centroid)
            # 🔥 КРИТИЧЕСКИ ВАЖНО: без этого bridge_state теряется при перезагрузке
            # ===========================================================
            if hasattr(self, 'consolidation_bridge') and self.consolidation_bridge is not None:
                try:
                    bridge_state = self.consolidation_bridge.get_bridge_state()
                    state['consolidation_bridge_state'] = bridge_state
                    
                    # Также сохраняем полный state_dict моста (проекторы, гейты)
                    state['consolidation_bridge_state_dict'] = self.consolidation_bridge.state_dict()
                    
                    logger.info(
                        f"🌉 ConsolidationBridge сохранён: "
                        f"step={bridge_state.get('step_counter', torch.tensor(0)).item() if isinstance(bridge_state.get('step_counter'), torch.Tensor) else 0}, "
                        f"promotions={bridge_state.get('total_promotions', torch.tensor(0)).item() if isinstance(bridge_state.get('total_promotions'), torch.Tensor) else 0}"
                    )
                except Exception as e:
                    logger.warning(f"⚠ Ошибка сохранения ConsolidationBridge: {e}")
            
            # ===========================================================
            # 🔥 СОХРАНЯЕМ REWARD COMPOSER
            # 🔥 КРИТИЧЕСКИ ВАЖНО: без этого _running_mean, _running_var,
            # _total_compositions обнуляются → все reward'ы = 0
            # ===========================================================
            if hasattr(self, 'reward_composer') and self.reward_composer is not None:
                try:
                    reward_state = self.reward_composer.get_reward_state()
                    state['reward_composer_state'] = reward_state
                    
                    # Также сохраняем полный state_dict (log_weights, etc.)
                    state['reward_composer_state_dict'] = self.reward_composer.state_dict()
                    
                    logger.info(
                        f"🎰 RewardComposer сохранён: "
                        f"compositions={reward_state.get('_total_compositions', torch.tensor(0)).item() if isinstance(reward_state.get('_total_compositions'), torch.Tensor) else 0}, "
                        f"mean={reward_state.get('_running_mean', torch.tensor(0)).item() if isinstance(reward_state.get('_running_mean'), torch.Tensor) else 0:.4f}"
                    )
                except Exception as e:
                    logger.warning(f"⚠ Ошибка сохранения RewardComposer: {e}")
            
            # ===========================================================
            # 🔥 СОХРАНЯЕМ СОСТОЯНИЕ ПСИХИКИ
            # ===========================================================
            if self.personality_core is not None:
                try:
                    psyche_state = self.personality_core.get_psyche_state()
                    state['psyche_state'] = psyche_state
                    
                    controller_config = {
                        # 🔥 ИСПРАВЛЕНО: убран get_memory_control_signals() — он мутирует
                        # состояние контроллера (forward + training_steps) при СОХРАНЕНИИ!
                        # Используем кэшированные сигналы вместо этого.
                        "current_controls": getattr(self.personality_core, '_cached_memory_controls', {}),
                        "exploration_rate": float(self.personality_core.controller.exploration_rate.item()) 
                            if hasattr(self.personality_core.controller, 'exploration_rate') else 1.0,
                        "training_steps": int(self.personality_core.controller.training_steps.item()) 
                            if hasattr(self.personality_core.controller, 'training_steps') else 0,
                        "baseline": float(self.personality_core.controller_reward_baseline.item()) 
                            if hasattr(self.personality_core, 'controller_reward_baseline') else 0.0,
                        "version": "v9.2_gaussian_controller"
                    }
                    state['controller_debug'] = controller_config
                    
                    logger.info(f"🧠 Сохранено состояние психики v9.2")
                    
                except Exception as psyche_e:
                    logger.warning(f"⚠ Ошибка сохранения психики: {psyche_e}")
                    state['psyche_state'] = None
            
            # ===========================================================
            # 💓 СОХРАНЯЕМ HEARTBEAT (автономный тик-цикл)
            # ===========================================================
            if self.heartbeat is not None:
                try:
                    heartbeat_state = self.get_heartbeat_state()
                    if heartbeat_state:
                        state['heartbeat_state'] = heartbeat_state
                        logger.info(f"💓 ThaliaHeartbeat сохранён: "
                                   f"ticks={heartbeat_state.get('total_ticks', 0)}, "
                                   f"reflections={heartbeat_state.get('total_reflections_executed', 0)}, "
                                   f"phase={heartbeat_state.get('tick_phase', 1)}")
                except Exception as e:
                    logger.warning(f"⚠ Ошибка сохранения Heartbeat: {e}")
            
            torch.save(state, f"{save_directory}/thalia_enhanced_state.pt", pickle_protocol=4)
            
            logger.info(f"✅ Сохранено улучшенное состояние Thalia v9.2")
            logger.info(f"📊 Версия: {state.get('thalia_version', 'unknown')}")
            logger.info(f"🧠 Шаг: {self.step_count}")
            
            if 'meta_predictor_state' in state:
                logger.info(f"🧠 Мета-предиктор v3.0: сохранён")
            
            if 'meta_hebb_state' in state:
                logger.info(f"🌐 MetaHebb: сохранён")
            
            if 'adaptive_memory_state' in state and state['adaptive_memory_state']:
                logger.info(f"💾 Адаптивная память: {len(state['adaptive_memory_state'])} параметров")
            
            if 'hebb_states' in state:
                logger.info(f"🧠 Hebb-память: {len(state['hebb_states'])} слоев")
            
            if 'centroid_memory_state' in state:
                logger.info(f"🧠 Центроидная память: сохранена")
            
            if 'exchange_state' in state:
                exchange_state = state['exchange_state']
                if 'pair_count' in exchange_state:
                    logger.info(f"🔄 Состояние обмена: {exchange_state['pair_count'].item()} пар")
            
            if centroid_was_on_cpu:
                logger.info(f"✅ Центроидная память возвращена на исходное устройство")
            
        except Exception as e:
            logger.error(f"❌ Критическая ошибка сохранения: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        logger.info(f"🔄 Финальная синхронизация: возвращаю модель на {current_device}")
        # 🔥 ИСПРАВЛЕНО: self = self.to(...) НЕ работает — присвоение локальной переменной!
        # nn.Module.to() модифицирует in-place и возвращает self
        self.to(current_device)
        
        if hasattr(self, 'adaptive_memory') and self.adaptive_memory is not None:
            if hasattr(self.adaptive_memory, 'centroid_memory'):
                self.adaptive_memory.centroid_memory = self.adaptive_memory.centroid_memory.to(current_device)
                if hasattr(self.adaptive_memory.centroid_memory, 'reset_cache'):
                    self.adaptive_memory.centroid_memory.reset_cache()
                self.adaptive_memory.centroid_memory._cache_dirty = True
        
        logger.info(f"✅ Модель полностью возвращена на {current_device}")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """
        🔥 ИСПРАВЛЕННЫЙ from_pretrained с загрузкой мета-предиктора и MetaHebb

        🎁 Plug-and-Play: auto_start_heartbeat=True (по умолчанию)
        - После полной загрузки весов heartbeat запускается автоматически
        - Можно отключить: auto_start_heartbeat=False
        - Работает в CLI, API, Notebook — без дополнительного кода
        - Гарантия: heartbeat стартует ТОЛЬКО после полной загрузки весов
        """
        import os

        # 🔥 Извлекаем auto_start_heartbeat ДО super().from_pretrained()
        # (чтобы не передать неизвестный kwarg в transformers)
        auto_start_heartbeat = kwargs.pop('auto_start_heartbeat', True)
        
        try:
            config_path = os.path.join(pretrained_model_name_or_path, "config.json")
            
            if not os.path.exists(config_path):
                logger.warning(f"⚠ config.json не найден в {pretrained_model_name_or_path}")
                return super(Thalia, cls).from_pretrained(
                    pretrained_model_name_or_path,
                    *model_args,
                    **kwargs
                )
            
            config = ThaliaConfig.from_json_file(config_path)
            config.model_type = "thalia"
            logger.info(f"📊 Конфиг из чекпоинта: n_embd={config.n_embd}, n_layer={config.n_layer}")
            
            safe_kwargs = kwargs.copy()
            safe_kwargs.pop('state_dict', None)
            safe_kwargs.pop('strict', None)
            
            # 🔥 v9.2.1: Фильтруем state_dict от shared tensor дубликатов
            # Старые чекпоинты содержат ключи типа personality_core._hebb_layers.*
            # которые дублируют hebb_layers.* — это вызывает RuntimeError при load_state_dict
            _SHARED_TENSOR_PREFIXES = [
                'personality_core._hebb_layers.',
                'personality_core._reward_composer.',
                'personality_core._experience_exchange.',
                'personality_core._centroid_memory.',
                'personality_core._consolidation_bridge.',
                'personality_core._curiosity_system.',
            ]
            
            # Проверяем, есть ли файл модели и фильтруем
            model_path_safetensors = os.path.join(pretrained_model_name_or_path, "model.safetensors")
            model_path_bin = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
            
            filtered_state_dict = None
            if os.path.exists(model_path_bin) or os.path.exists(model_path_safetensors):
                try:
                    # Загружаем state_dict для фильтрации
                    if os.path.exists(model_path_safetensors):
                        from safetensors.torch import load_file
                        raw_sd = load_file(model_path_safetensors)
                    else:
                        raw_sd = torch.load(model_path_bin, map_location='cpu', weights_only=False)
                    
                    # Удаляем дубликаты personality_core._*
                    dupes_found = 0
                    for key in list(raw_sd.keys()):
                        if any(key.startswith(p) for p in _SHARED_TENSOR_PREFIXES):
                            del raw_sd[key]
                            dupes_found += 1
                    
                    if dupes_found > 0:
                        logger.info(f"🔧 from_pretrained: удалено {dupes_found} shared tensor дубликатов из state_dict")
                        filtered_state_dict = raw_sd
                except Exception as e:
                    logger.warning(f"⚠ Не удалось предварительно отфильтровать state_dict: {e}")
            
            if filtered_state_dict is not None:
                # Создаём модель и загружаем отфильтрованный state_dict
                model = cls(config)
                model.load_state_dict(filtered_state_dict, strict=False)
            else:
                model = super(Thalia, cls).from_pretrained(
                    pretrained_model_name_or_path,
                    config=config,
                    *model_args,
                    **safe_kwargs
                )
            
            # 🔥 SANITIZE PredictiveCoding buffers после загрузки
            # Старый чекпоинт мог содержать surprise_gate_beta = 9.1e15 (взрыв)
            # и surprise_gate_alpha = 0.0 (не обучался). Сбрасываем на правильные значения.
            if hasattr(model, 'predictive_coding') and model.predictive_coding is not None:
                pc = model.predictive_coding
                if hasattr(pc, 'surprise_gate_beta'):
                    old_beta = pc.surprise_gate_beta.item()
                    if old_beta > 1.0 or old_beta < 0.0 or not math.isfinite(old_beta):
                        logger.warning(f"🔮 PredictiveCoding beta sanitization: {old_beta:.4f} → 0.15")
                        pc.surprise_gate_beta.fill_(0.15)
                if hasattr(pc, 'surprise_gate_alpha'):
                    old_alpha = pc.surprise_gate_alpha.item()
                    if old_alpha < 0.5 or not math.isfinite(old_alpha):
                        logger.warning(f"🔮 PredictiveCoding alpha sanitization: {old_alpha:.4f} → 2.00")
                        pc.surprise_gate_alpha.fill_(2.0)
                # Сбрасываем EMA статистику — старые значения от сломанного предиктора
                if hasattr(pc, 'surprise_ema'):
                    pc.surprise_ema.fill_(0.05)
                if hasattr(pc, 'surprise_var_ema'):
                    pc.surprise_var_ema.fill_(0.001)
                if hasattr(pc, 'surprise_count'):
                    pc.surprise_count.fill_(0.0)
                logger.info("🔮 PredictiveCoding buffers sanitized after checkpoint load")
            
            device = kwargs.get('device', model.device)
            
            # ===========================================================
            # 🔥 АВТОМАТИЧЕСКАЯ ЗАГРУЗКА ТОКЕНИЗАТОРА
            # ===========================================================
            try:
                from transformers import AutoTokenizer
                logger.info(f"🔄 Попытка автозагрузки токенизатора из {pretrained_model_name_or_path}")
                tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)
                model.bind_tokenizer(tokenizer)
                logger.info("✅ Токенизатор успешно привязан к ThaliaModel")
            except Exception as e:
                logger.warning(f"⚠️ Автозагрузка токенизатора не удалась: {e}")
            
            # ===========================================================
            # 🔥 ЗАГРУЖАЕМ УЛУЧШЕННОЕ СОСТОЯНИЕ
            # ===========================================================
            state_path = os.path.join(pretrained_model_name_or_path, "thalia_enhanced_state.pt")
            if os.path.exists(state_path):
                logger.info(f"🧠 Найден файл улучшенного состояния: {state_path}")
                try:
                    enhanced_state = torch.load(state_path, map_location='cpu', weights_only=False)
                    
                    # ===========================================================
                    # 🔥 ЗАГРУЖАЕМ МЕТА-ПРЕДИКТОР
                    # ===========================================================
                    if 'meta_predictor_state' in enhanced_state and hasattr(model, 'adaptive_memory'):
                        if model.adaptive_memory and hasattr(model.adaptive_memory, 'meta_predictor'):
                            meta_state = enhanced_state['meta_predictor_state']
                            try:
                                if hasattr(model.adaptive_memory.meta_predictor, 'load_state'):
                                    model.adaptive_memory.meta_predictor.load_state(meta_state, device)
                                else:
                                    mp = model.adaptive_memory.meta_predictor
                                    
                                    if 'predictor_state_dict' in meta_state:
                                        mp.predictor.load_state_dict(meta_state['predictor_state_dict'], strict=False)
                                    
                                    if 'meta_network_state_dict' in meta_state:
                                        try:
                                            mp.meta_network.load_state_dict(meta_state['meta_network_state_dict'], strict=False)
                                        except Exception:
                                            old_sd = meta_state['meta_network_state_dict']
                                            new_sd = mp.meta_network.state_dict()
                                            for key in new_sd.keys():
                                                if key in old_sd and old_sd[key].shape == new_sd[key].shape:
                                                    new_sd[key] = old_sd[key]
                                                elif key in old_sd and key.endswith('weight') and old_sd[key].shape[0] == 3 and new_sd[key].shape[0] == 5:
                                                    new_sd[key][:3] = old_sd[key]
                                                elif key in old_sd and key.endswith('bias') and old_sd[key].shape[0] == 3 and new_sd[key].shape[0] == 5:
                                                    new_sd[key][:3] = old_sd[key]
                                            mp.meta_network.load_state_dict(new_sd, strict=False)
                                            logger.info(f"🔄 Мета-сеть: миграция 3→5 выходов выполнена")
                                    
                                    if 'buffers' in meta_state:
                                        for name, value in meta_state['buffers'].items():
                                            if hasattr(mp, name):
                                                buf = getattr(mp, name)
                                                if isinstance(buf, torch.Tensor) and isinstance(value, torch.Tensor):
                                                    if buf.shape == value.shape:
                                                        buf.data.copy_(value.to(device))
                                                    else:
                                                        logger.warning(f"⚠ Буфер {name}: shape mismatch {buf.shape} vs {value.shape}")
                                
                                logger.info(f"✅ Мета-предиктор v3.0 загружен")
                                
                            except Exception as meta_e:
                                logger.warning(f"⚠ Ошибка загрузки мета-предиктора: {meta_e}")
                                logger.info("🔄 Инициализируем мета-предиктор заново")
                                if hasattr(model.adaptive_memory.meta_predictor, '_init_weights'):
                                    model.adaptive_memory.meta_predictor._init_weights()
                    
                    # ===========================================================
                    # 🔥 ЗАГРУЖАЕМ META-HEBB LAYER
                    # ===========================================================
                    if 'meta_hebb_state' in enhanced_state and hasattr(model, 'meta_hebb') and model.meta_hebb is not None:
                        try:
                            model.meta_hebb.load_state_dict(enhanced_state['meta_hebb_state'], strict=False)
                            logger.info(f"✅ Meta-Hebb слой успешно загружен")
                            
                            if 'meta_hebb_stats' in enhanced_state:
                                meta_stats = enhanced_state['meta_hebb_stats']
                                logger.info(f"   • мета-слотов: {meta_stats.get('initialized', 0)}/{meta_stats.get('total_slots', 0)}")
                            
                        except Exception as meta_hebb_e:
                            logger.warning(f"⚠ Ошибка загрузки Meta-Hebb слоя: {meta_hebb_e}")
                    
                    # ===========================================================
                    # 🔥 ЗАГРУЖАЕМ ОСТАЛЬНЫЕ КОМПОНЕНТЫ
                    # ===========================================================
                    if 'psyche_state' in enhanced_state and model.personality_core is not None:
                        psyche_state = enhanced_state['psyche_state']
                        if psyche_state is not None:
                            model.personality_core.set_psyche_state(psyche_state)
                            logger.info(f"✅ Состояние психики загружено")
                    
                    if 'hebb_states' in enhanced_state and hasattr(model, 'hebb_layers') and model.hebb_layers:
                        hebb_states = enhanced_state['hebb_states']
                        if hebb_states:
                            for i, layer in enumerate(model.hebb_layers):
                                if i < len(hebb_states) and hebb_states[i] is not None:
                                    old_sd = hebb_states[i].copy()
                                    
                                    if 'slot_utility_ema' in old_sd:
                                        old_shape = old_sd['slot_utility_ema'].shape
                                        expected = (layer.num_slots,)
                                        
                                        if old_shape != expected:
                                            logger.warning(f"⚠️ Исправляем старый shape slot_utility_ema в слое {i}: {old_shape} → {expected}")
                                            if len(old_shape) == 2 and old_shape[0] == 10 and old_shape[1] == layer.num_slots:
                                                old_sd['slot_utility_ema'] = old_sd['slot_utility_ema'].mean(dim=0)
                                            else:
                                                old_sd['slot_utility_ema'] = torch.ones(layer.num_slots, device=old_sd['slot_utility_ema'].device) * 0.5
                                    
                                    if 'slot_stats' in old_sd and old_sd['slot_stats'].shape[0] != layer.num_slots:
                                        old_sd['slot_stats'] = torch.zeros(layer.num_slots, 4, device=old_sd['slot_stats'].device)
                                    
                                    layer.load_state_dict(old_sd, strict=False)
                            logger.info(f"✅ Hebb-слои загружены")
                    
                    # ===========================================================
                    # 🔥 v14.6: UTILITY RESET ПОСЛЕ загрузки чекпоинта!
                    # КРИТИЧЕСКИ ВАЖНО: сброс utility ДО загрузки чекпоинта
                    # был БЕСПОЛЕЗЕН — чекпоинт перезаписывал сброшенные
                    # значения старыми saturated utility=0.950.
                    # Теперь сброс ПОСЛЕ загрузки → utility действительно
                    # сбрасывается в usage-proportional [0.05, 0.30].
                    # Новый v14.6 decay (0.5% per consolidation) + dual boost
                    # (fixed+adaptive) обеспечат дифференциацию.
                    # ===========================================================
                    if hasattr(model, 'hebb_layers') and model.hebb_layers:
                        for layer in model.hebb_layers:
                            if hasattr(layer, 'reset_utility_for_differentiation'):
                                layer.reset_utility_for_differentiation()
                        logger.info("🔄 v14.7 UTILITY RESET after checkpoint load — progressive decay enabled")
                    
                    if 'centroid_memory_state' in enhanced_state and hasattr(model, 'adaptive_memory'):
                        if model.adaptive_memory and hasattr(model.adaptive_memory, 'centroid_memory'):
                            centroid_state = enhanced_state['centroid_memory_state']
                            if centroid_state:
                                model.adaptive_memory.centroid_memory.load_state_dict_custom(centroid_state)
                                model.adaptive_memory.centroid_memory = model.adaptive_memory.centroid_memory.to(device)
                                stats = model.adaptive_memory.centroid_memory.get_stats()
                                logger.info(f"✅ Центроидная память загружена: {stats['active_slots']}/{stats['total_slots']} слотов")
                                
                                # 🔥 v14.6: Reset centroid utility — break saturation
                                # После загрузки чекпоинта все centroid utilities = 1.000.
                                # Сбрасываем в hit-proportional значения [0.05, 0.50]
                                cm = model.adaptive_memory.centroid_memory
                                if hasattr(cm, 'slot_active') and cm.slot_active.any():
                                    active = cm.slot_active
                                    hits = cm.slot_hit_count[active].float()
                                    max_hits = hits.max().clamp(min=1.0)
                                    norm_hits = (hits / max_hits).clamp(min=0.0, max=1.0)
                                    cm.slot_utility[active] = 0.05 + 0.45 * norm_hits
                                    logger.info(f"🔄 v14.7 Centroid UTILITY RESET: "
                                               f"{float(cm.slot_utility[active].mean()):.3f} avg, "
                                               f"max={float(cm.slot_utility[active].max()):.3f}")
                    
                    if 'exchange_state' in enhanced_state and hasattr(model, 'experience_exchange'):
                        try:
                            model.experience_exchange.set_state(enhanced_state['exchange_state'], device)
                            logger.info("✅ Буферы обмена опытом восстановлены")
                        except Exception as e:
                            logger.warning(f"⚠ Ошибка восстановления буферов обмена: {e}")
                    
                    # ===========================================================
                    # 🔥 ЗАГРУЖАЕМ CONSOLIDATION BRIDGE
                    # 🔥 КРИТИЧЕСКИ ВАЖНО: без этого bridge теряет все счётчики
                    # и _cached_top_down → bridge_reward всегда -0.2
                    # ===========================================================
                    if hasattr(model, 'consolidation_bridge') and model.consolidation_bridge is not None:
                        try:
                            # Сначала загружаем state_dict (проекторы, гейты)
                            if 'consolidation_bridge_state_dict' in enhanced_state:
                                model.consolidation_bridge.load_state_dict(
                                    enhanced_state['consolidation_bridge_state_dict'], strict=False
                                )
                            
                            # Затем восстанавливаем runtime-состояние
                            if 'consolidation_bridge_state' in enhanced_state:
                                model.consolidation_bridge.set_bridge_state(
                                    enhanced_state['consolidation_bridge_state'], device
                                )
                            
                            logger.info(
                                f"✅ ConsolidationBridge загружен: "
                                f"step={model.consolidation_bridge.step_counter.item()}, "
                                f"promotions={model.consolidation_bridge.total_promotions.item()}"
                            )
                        except Exception as e:
                            logger.warning(f"⚠ Ошибка загрузки ConsolidationBridge: {e}")
                    
                    # ===========================================================
                    # 🔥 ЗАГРУЖАЕМ REWARD COMPOSER
                    # 🔥 КРИТИЧЕСКИ ВАЖНО: без этого _running_mean/_running_var
                    # обнуляются → curiosity=0, goal=0, все reward'ы сброшены
                    # ===========================================================
                    if hasattr(model, 'reward_composer') and model.reward_composer is not None:
                        try:
                            # Сначала загружаем state_dict (log_weights, etc.)
                            if 'reward_composer_state_dict' in enhanced_state:
                                model.reward_composer.load_state_dict(
                                    enhanced_state['reward_composer_state_dict'], strict=False
                                )
                            
                            # Затем восстанавливаем runtime-состояние
                            if 'reward_composer_state' in enhanced_state:
                                model.reward_composer.set_reward_state(
                                    enhanced_state['reward_composer_state'], device
                                )
                            
                            logger.info(
                                f"✅ RewardComposer загружен: "
                                f"compositions={model.reward_composer._total_compositions.item()}, "
                                f"mean={model.reward_composer._running_mean.item():.4f}"
                            )
                        except Exception as e:
                            logger.warning(f"⚠ Ошибка загрузки RewardComposer: {e}")
                    
                    if 'step_count' in enhanced_state:
                        model.step_count = enhanced_state['step_count']
                    
                    # 💓 Загрузка состояния heartbeat
                    if 'heartbeat_state' in enhanced_state and model.heartbeat is not None:
                        try:
                            model.load_heartbeat_state(enhanced_state['heartbeat_state'])
                            # ⏰ Time Perception: шок пробуждения после загрузки чекпоинта
                            if hasattr(model.heartbeat, 'on_awakening'):
                                model.heartbeat.on_awakening()
                        except Exception as e:
                            logger.warning(f"⚠ Ошибка загрузки Heartbeat: {e}")
                    
                    logger.info(f"✅ Улучшенное состояние загружено успешно")
                    
                    # 🔥 v21.0: Логирование состояния мета-предиктора после загрузки
                    # Если conf/doubt/curiosity = 0.000 → мета-сеть не загрузилась
                    try:
                        _meta = getattr(model, '_last_meta', None)
                        if _meta is not None:
                            conf = _meta.get('confidence', 0)
                            doubt = _meta.get('doubt', 0)
                            curiosity = _meta.get('curiosity', 0)
                            if isinstance(conf, torch.Tensor): conf = conf.mean().item()
                            if isinstance(doubt, torch.Tensor): doubt = doubt.mean().item()
                            if isinstance(curiosity, torch.Tensor): curiosity = curiosity.mean().item()
                            logger.info(f"🧠 MetaCognitive после загрузки: conf={conf:.3f}, doubt={doubt:.3f}, curiosity={curiosity:.3f}")
                            if conf < 0.01 and doubt < 0.01 and curiosity < 0.01:
                                logger.warning("⚠️ MetaCognitive: ВСЕ НУЛИ! Мета-предиктор не загрузился корректно")
                        else:
                            logger.warning("⚠️ MetaCognitive: _last_meta = None после загрузки")
                    except Exception as e:
                        logger.debug(f"⚠ Meta diagnostic error: {e}")
                except Exception as e:
                    logger.warning(f"⚠ Ошибка загрузки улучшенного состояния: {e}")
                    import traceback
                    logger.debug(traceback.format_exc())
            
            model = model.to(device)

            # ===========================================================
            # 💾 v10.1: АВТОСОХРАНЕНИЕ ПРИ ВЫХОДЕ
            # ===========================================================
            # from_pretrained() автоматически настраивает автосохранение:
            # при любом выходе (sys.exit, Ctrl+C, исключение) —
            # heartbeat state, psyche, meta-predictor сохраняются
            # в thalia_autosave.pt рядом с моделью.
            # 🔥 v13.0: АВТОСОХРАНЕНИЕ ОТКЛЮЧЕНО — путаница с путями.
            # Всё состояние хранится в thalia_enhanced_state.pt.
            # try:
            #     model.set_autosave_dir(pretrained_model_name_or_path)
            #     model.load_autosave(pretrained_model_name_or_path)
            # except Exception as e:
            #     logger.debug(f"⚠ Автосохранение: настройка/загрузка не удалась: {e}")

            # ===========================================================
            # 🎁 АВТОМАТИЧЕСКИЙ ЗАПУСК HEARTBEAT (Plug-and-Play)
            # ===========================================================
            # Heartbeat запускается ПОСЛЕ полной загрузки всех весов,
            # state_dict'ов и перемещения модели на device.
            # Это гарантирует, что _autonomous_pulse() не упадёт
            # из-за незагруженных компонентов.
            if auto_start_heartbeat and hasattr(model, 'heartbeat') and model.heartbeat is not None:
                try:
                    model.start_heartbeat()
                    logger.info("💓 ThaliaHeartbeat автоматически запущен из from_pretrained")
                except Exception as e:
                    logger.warning(f"⚠ Автозапуск heartbeat не удался: {e}")

            return model
            
        except Exception as e:
            logger.error(f"❌ Критическая ошибка загрузки Thalia: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
            try:
                logger.warning(f"⚠ Пробую загрузить как обычную GPT-2 модель...")
                from transformers import GPT2LMHeadModel
                return GPT2LMHeadModel.from_pretrained(
                    pretrained_model_name_or_path,
                    *model_args,
                    **kwargs
                )
            except Exception as e2:
                logger.error(f"❌ И загрузка как GPT-2 тоже не удалась: {e2}")
                raise e