# -*- coding: utf-8 -*-
# memory_heads_centroid.py
"""
memory_heads_centroid.py — ЦЕНТРОИДНАЯ ПАМЯТЬ v1.4.3
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
import random
import numpy as np
import copy
import threading
import time as _time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque, defaultdict

logger = logging.getLogger(__name__)

MAX_MEMBERSHIP_PER_SLOT = 100
MAINTENANCE_MEMBERSHIP_LIMIT = 50  # 🔥 отдельный лимит для обслуживания
UTILITY_BOOST_STRONG = 0.008  # 🔥 v14.8: снижен с 0.018 — слишком быстрый рост до 1.0
HIT_DOMINANCE_CAP = 0.30  # 🔥 v16.0: макс доля hits одного слота (>30% → force new_slot)


# ===================================================================
# СТРУКТУРА СЛОТА 
# ===================================================================
@dataclass
class ConceptSlot:
    centroid: torch.Tensor
    membership_ids: List[int] = field(default_factory=list)
    utility: float = 0.0
    hit_count: int = 0
    write_count: int = 0
    variance: float = 0.0
    age: int = 0
    frozen: bool = False
    last_activation: int = 0

    learning_rate: float = 0.05
    momentum: torch.Tensor = None

    def to_dict(self) -> Dict:
        return {
            'centroid': self.centroid.tolist(),
            'membership_ids': self.membership_ids,
            'utility': self.utility,
            'hit_count': self.hit_count,
            'write_count': self.write_count,
            'variance': self.variance,
            'age': self.age,
            'frozen': self.frozen,
            'last_activation': self.last_activation,
            'learning_rate': self.learning_rate,
            'momentum': self.momentum.tolist() if self.momentum is not None else None,  # ✅ ДОБАВИТЬ
        }

    @classmethod
    def from_dict(cls, data: Dict, device: torch.device) -> 'ConceptSlot':
        momentum = None
        if data.get('momentum') is not None:
            momentum = torch.tensor(data['momentum'], dtype=torch.float32, device=device)
        
        slot = cls(
            centroid=torch.tensor(data['centroid'], dtype=torch.float32, device=device),
            membership_ids=data.get('membership_ids', []),
            utility=data.get('utility', 0.0),
            hit_count=data.get('hit_count', 0),
            write_count=data.get('write_count', 0),
            variance=data.get('variance', 0.0),
            age=data.get('age', 0),
            frozen=data.get('frozen', False),
            last_activation=data.get('last_activation', 0),
            learning_rate=data.get('learning_rate', 0.05),
            momentum=momentum,  # ✅ ДОБАВИТЬ
        )
        return slot

# ===================================================================
# NEURAL LINKER
# ===================================================================

class NeuralLinker(nn.Module):
    """
    🧠 УЛУЧШЕННЫЙ Linker со стабильными embeddings и LayerNorm
    """
    def __init__(self, slot_dim: int, num_slots: int, hidden_dim: Optional[int] = None):
        super().__init__()
        # ✅ Добавляем размер для embeddings (slot_dim//4)
        embed_dim = slot_dim // 4
        input_dim = slot_dim + embed_dim
        hidden = hidden_dim or (input_dim // 2)
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),  # ✅ LayerNorm для стабильности
            nn.ReLU(),
            nn.Linear(hidden, num_slots),
        )
        
        # ✅ Опциональный GRU для последовательностей (пока не используется)
        # self.temporal_encoder = nn.GRU(
        #     input_size=input_dim,
        #     hidden_size=hidden,
        #     num_layers=1,
        #     batch_first=True
        # )
        
        self.apply(self._init_weights)
        
        # Регистрация устройства
        self.register_buffer('_dummy', torch.tensor(0), persistent=False)
        
        logger.info(f"🧠 Linker архитектура: {slot_dim} + {embed_dim} → {hidden} → {num_slots}")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.1)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, slot_embed=None, sequence=False):
        """
        Args:
            x: центроид [batch, dim] или [batch, seq, dim]
            slot_embed: embedding слота [batch, embed_dim] или None
            sequence: использовать GRU для последовательностей (пока не реализовано)
        """
        device = self._dummy.device
        x = x.to(device)
        
        if slot_embed is not None:
            slot_embed = slot_embed.to(device)
            if x.dim() == 3:
                # [batch, seq, dim] + [batch, embed] -> расширяем embed
                slot_embed = slot_embed.unsqueeze(1).expand(-1, x.shape[1], -1)
            x = torch.cat([x, slot_embed], dim=-1)
        
        # if sequence and x.dim() == 3:
        #     x, _ = self.temporal_encoder(x)
        #     x = x[:, -1, :]  # берем последний
        
        return self.net(x)

# ===================================================================
# ЦЕНТРОИДНЫЙ МЕНЕДЖЕР — v1.4.3 
# ===================================================================
class CentroidMemoryManager(nn.Module):
    def __init__(
        self,
        num_slots: int = 512,
        slot_dim: int = 384,
        core_slots: int = 8,
        similarity_threshold: float = 0.85,
        merge_threshold: float = 0.96,
        split_variance_threshold: float = 0.3,
        eviction_utility_threshold: float = 0.01,
        buffer_size: int = 2000,  # ← ДОБАВЛЕННЫЙ ПАРАМЕТР
        device: torch.device = None,
        enable_linker: bool = True,
        linker_lr: float = 0.001,
        linker_weight_decay: float = 0.01,
        linker_hidden_dim: Optional[int] = None,
        linker_batch_size: int = 32,
        linker_train_frequency: int = 5,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.core_slots = core_slots
        self.similarity_threshold = similarity_threshold
        self.merge_threshold = merge_threshold
        # 🔥 v20.1: Порог слияния при высокой заполненности — динамический
        # При 98%+ заполненности merge должен быть АГРЕССИВНЕЕ (ниже порог)
        self.merge_threshold_high_fill = 0.92  # При fill > 90%
        self.split_variance_threshold = split_variance_threshold
        self.eviction_utility_threshold = eviction_utility_threshold
        # 🔥 v20.1: Порог eviction зависит от заполненности
        self.eviction_high_fill_threshold = 0.15  # При fill > 95% вытесняем слоты с utility < 0.15
        self.buffer_size = buffer_size  # ← СОХРАНЯЕМ ЗНАЧЕНИЕ
        self.device = device or torch.device('cpu')
        self._is_meta = False
        
        # Параметры Linker
        self.enable_linker = enable_linker
        self.linker_lr = linker_lr
        self.linker_weight_decay = linker_weight_decay
        self.linker_batch_size = linker_batch_size
        self.linker_train_frequency = linker_train_frequency
        # ✅ ИСПРАВЛЕНИЕ 3: сохраняем linker_hidden_dim
        self.linker_hidden_dim = linker_hidden_dim or (slot_dim // 2)

        self.register_buffer("centroids", torch.zeros(num_slots, slot_dim, device=self.device))
        nn.init.normal_(self.centroids, mean=0.0, std=0.02)

        self.centroids.requires_grad_(False)

        # ✅ Стабильные embeddings для Linker
        embed_dim = slot_dim // 4
        self.slot_embeddings = nn.Embedding(num_slots, embed_dim)
        nn.init.normal_(self.slot_embeddings.weight, mean=0.0, std=0.1)

        # 🔥 ИСПРАВЛЕНО v1.4.4: transition_matrix — register_buffer, не nn.Parameter
        # Раньше: nn.Parameter, но обновлялась только через .data (без автоградиента).
        # nn.Parameter + .data = худший из обоих миров:
        #   - Входит в optimizer, но градиенты не используются (.data bypass)
        #   - Увеличивает потребление памяти optimizer (Adam state)
        # Теперь: buffer (не обучаемая, обновляется вручную, нет Adam overhead)
        self.register_buffer('transition_matrix', torch.zeros(num_slots, num_slots, device=self.device))

        # 🔥 СОЗДАЁМ ПРОЕКТОР ЭМБЕДДИНГОВ 
        self._embedding_projector = nn.Linear(slot_dim, embed_dim, bias=False)
        nn.init.orthogonal_(self._embedding_projector.weight)

        # 🔥 СОЗДАЁМ ДЕКОДЕР
        self._embedding_decoder = nn.Linear(embed_dim, slot_dim, bias=False)
        nn.init.orthogonal_(self._embedding_decoder.weight)

        # Перемещаем на правильное устройство
        self._embedding_projector = self._embedding_projector.to(device)
        self._embedding_decoder = self._embedding_decoder.to(device)

        # Метаданные - сразу на устройстве
        self.register_buffer('slot_utility', torch.zeros(num_slots, device=self.device))
        self.register_buffer('slot_hit_count', torch.zeros(num_slots, dtype=torch.long, device=self.device))
        self.register_buffer('slot_write_count', torch.zeros(num_slots, dtype=torch.long, device=self.device))
        self.register_buffer('slot_variance', torch.zeros(num_slots, device=self.device))
        self.register_buffer('slot_age', torch.zeros(num_slots, dtype=torch.long, device=self.device))
        self.register_buffer('slot_frozen', torch.zeros(num_slots, dtype=torch.bool, device=self.device))
        self.register_buffer('slot_last_activation', torch.zeros(num_slots, dtype=torch.long, device=self.device))
        self.register_buffer('slot_active', torch.zeros(num_slots, dtype=torch.bool, device=self.device))

        self.membership: List[List[int]] = [[] for _ in range(num_slots)]
        self.register_buffer('momentum', torch.zeros(num_slots, slot_dim, device=self.device))

        # ✅ Система любопытства (curiosity)
        self.register_buffer(
            "slot_curiosity",
            torch.zeros(num_slots, device=self.device)
        )
        self.curiosity_decay = 0.99
        self.prediction_errors = deque(maxlen=100)

        # ===========================================================
        # 🔥 Кэш для быстрого поиска - создаём сразу на device
        # ===========================================================
        self.register_buffer("_cached_active_centroids", 
                            torch.zeros(0, slot_dim, device=self.device), 
                            persistent=False)
        self.register_buffer("_cached_active_indices", 
                            torch.zeros(0, dtype=torch.long, device=self.device), 
                            persistent=False)
        self._cache_dirty = True

        # Динамическая стратегия
        self.semantic_thresholds = [0.82, 0.88, 0.93]
        self.fill_stages = [256, 450, 512]
        self.new_slot_initial_utility = 0.03

        # Атрибуты для Linker
        self._activation_history: List[int] = []
        self.step_count = 0
        # 🔥 FIX step_count bug: отдельный счётчик для Linker-обучения.
        # step_count инкрементируется при КАЖДОЙ записи в centroid (мысли +
        # продвижения из bridge = ~3000+ записей за цикл). При step_count % 50
        # Linker всё равно обучается ~60 раз за цикл — это монополизация.
        # _linker_train_step считает ТОЛЬКО реальные обучающие шаги модели.
        self._linker_train_step = 0
        
        # ИСПОЛЬЗУЕМ buffer_size ВМЕСТО ХАРДКОДА
        self.transition_history = deque(maxlen=buffer_size) 
        self._transition_similarities = deque(maxlen=buffer_size)
        
        # Для статистики usage_rate
        # 🔥 ИСПРАВЛЕНО: _prev_hit_count — register_buffer, не plain tensor
        # Раньше: plain tensor → не попадал в state_dict(), не перемещался с .to(device)
        self.register_buffer('_prev_hit_count', torch.zeros(num_slots, dtype=torch.long, device=self.device))
        self._last_maintenance_step = 0
        
        self._stats = {
            'total_writes': 0, 'total_merges': 0, 'total_splits': 0, 'total_evictions': 0,
            'avg_slot_utility': 0.0,
        }
        
        # ===========================================================
        # 🔥🔥🔥 Neural Linker - СОЗДАЕМ ТОЛЬКО linker, НЕ оптимизатор!
        # ===========================================================
        if enable_linker:
            linker_hidden = linker_hidden_dim or (slot_dim // 2)
            self.linker = NeuralLinker(slot_dim, num_slots, hidden_dim=linker_hidden)
            
            # 🔥🔥🔥 ВАЖНО: оптимизатор НЕ создаём здесь!
            self.linker_optimizer = None  # Будет создан позже при перемещении на устройство
            
            # ✅ Добавляем scheduler (пока None, создадим позже)
            self.linker_scheduler = None
            
            # Счетчики для Linker
            self.linker_updates = 0
            self.linker_losses = []
            
            self.linker.eval()
            
            self._update_lock = threading.Lock()
            
            logger.info(f"🧠 Neural Linker инициализирован: lr={linker_lr}, hidden={linker_hidden}")
            logger.info(f"   • updates={self.linker_updates}, train_freq={linker_train_frequency}")
            logger.info(f"   • buffer_size={buffer_size}")  # ← ДОБАВЛЕН ЛОГ
        else:
            self.linker = None
            self.linker_optimizer = None
            self.linker_updates = 0
            self.linker_losses = []
            logger.info("⚠️ Neural Linker отключён в конфигурации")

        logger.info(f"🧠 CentroidMemoryManager v1.4.3 | слотов: {num_slots}, ядро: {core_slots}, linker: {enable_linker}, buffer_size: {buffer_size}")  # ← ОБНОВЛЕН ЛОГ

# ===================================================================
# Repulsion loss против semantic collapse
# ===================================================================
    def compute_repulsion_loss(self, strength: float = 0.001) -> torch.Tensor:
        """
        Предотвращает semantic collapse - поощряет ортогональность центроидов
        """
        if not self.slot_active.any():
            return torch.tensor(0.0, device=self.centroids.device)
        
        active_mask = self.slot_active
        active_centroids = self.centroids[active_mask]
        active_centroids = F.normalize(active_centroids, dim=-1, eps=1e-8)
        
        # Матрица сходств
        sim_matrix = torch.mm(active_centroids, active_centroids.t())
        
        # Убираем диагональ
        n = sim_matrix.shape[0]
        mask = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
        
        # Поощряем ортогональность (минимизируем квадраты сходств)
        repulsion = (sim_matrix[mask] ** 2).mean()
        
        return repulsion * strength

# ===================================================================
# Curiosity signal (безопасная версия)
# ===================================================================
    def update_curiosity(self, predicted_slot: int, actual_slot: int, confidence: float):
        """
        Обновляет любопытство - ВЕКТОРИЗОВАННАЯ версия
        """
        if predicted_slot != actual_slot:
            error_strength = 1.0 - confidence
            self.slot_curiosity[actual_slot] += error_strength
            # 🔥 ИСПРАВЛЕНО: clamp curiosity после инкремента —
            # без этого curiosity растёт бесконечно (слот 32: cur=29.89!),
            # что ломает goal_update (всегда выбирает один слот).
            # Нормальный диапазон curiosity: [0, 2.0] — 2.0 = "очень любопытно"
            self.slot_curiosity[actual_slot] = torch.clamp(
                self.slot_curiosity[actual_slot], max=2.0
            )
            self.prediction_errors.append(error_strength)
        
        # Векторизованная проверка и обновление
        high_curiosity_mask = self.slot_curiosity > 0.5
        if high_curiosity_mask.any():
            # Обновляем все слоты с высоким curiosity сразу
            self.slot_utility[high_curiosity_mask] = torch.min(
                torch.ones_like(self.slot_utility[high_curiosity_mask]),
                self.slot_utility[high_curiosity_mask] + 0.05
            )

# ===================================================================
# ОСНОВНОЙ МЕТОД ЗАПИСИ 
# ===================================================================
    def update_slot_centroid(self, thought_vector: torch.Tensor, thought_id: int, 
                                 thought_delta: float = 0.5, force_slot=None):
        """
        🔥 ОПТИМИЗИРОВАННАЯ версия с ГАРАНТИРОВАННОЙ синхронизацией устройств, защитой ядерных слотов
        и динамической адаптацией порога
        🔥 ПАТЧ 1: Центрирование векторов (убираем ложное сходство)
        🔥 ПАТЧ 2: Адекватный штраф за монополию
        """
        # 1. ГАРАНТИРУЕМ, ЧТО ВСЁ НА ПРАВИЛЬНОМ УСТРОЙСТВЕ
        device = self.centroids.device
        
        if thought_vector.device != device:
            thought_vector = thought_vector.to(device)
        
        self.step_count += 1
        thought_vector = F.normalize(thought_vector.view(-1), dim=-1)

        result = {'slot_idx': -1, 'action': 'none', 'similarity': 0.0, 'links_created': 0}

        # ===========================================================
        # 🔥 ДИНАМИЧЕСКИЙ ПОРОГ С УЧЕТОМ ЗАПОЛНЕННОСТИ И ДОМИНИРОВАНИЯ
        # ===========================================================
        active_count = self.slot_active.sum().item()
        
        # 🔥 v14.1: Порог зависит от заполненности.
        # На РАННЕЙ стадии (мало слотов) порог ДОЛЖЕН БЫТЬ ВЫСОКИМ —
        # иначе все инсайты сливаются в 2-3 широких слота вместо
        # создания новых (слот-пылесос: 218 записей в один слот!).
        # Высокий порог → труднее merge → больше new_slot → память растёт.
        if active_count < 20:
            base_threshold = 0.96   # Очень строго: почти каждый инсайт → новый слот
        elif active_count < 50:
            base_threshold = 0.94   # Строго: расширяем базу концептов
        elif active_count < 200:
            base_threshold = 0.92
        elif active_count < 400:
            base_threshold = 0.95
        else:
            base_threshold = 0.97
        
        # 🔥 v16.0: Проверяем доминирование — ТРОЙНОЙ механизм
        slot_is_dominant = False
        if active_count > 0:
            hits = self.slot_hit_count[self.slot_active]
            max_hit_share = (hits.max() / hits.sum().clamp(min=1)).item()
            
            # 🔥 v16.0: ЖЁСТКИЙ КАП — если слот захвачил >30% hits,
            # принудительно создаём новый слот (не пытаемся merge)
            if max_hit_share > HIT_DOMINANCE_CAP:
                slot_is_dominant = True
                if self.step_count % 200 == 0:
                    logger.warning(f"🚫 Доминирование {max_hit_share:.1%} (> {HIT_DOMINANCE_CAP:.0%}) — FORCE NEW SLOT")
            
            # Если доминирование умеренное — АГРЕССИВНО повышаем порог
            if max_hit_share > 0.15:
                # 🔥 v16.0: Снижен порог с 0.6→0.15! При 0.6 защита
                # СЛИШКОМ ПОЗДНО — слот уже набрал 60% hits.
                # При 0.15 защита включается раньше → медленный рост.
                base_threshold = min(0.99, base_threshold + 0.10 * max_hit_share)
                if self.step_count % 200 == 0 and not slot_is_dominant:
                    logger.debug(f"⚠️ Доминирование {max_hit_share:.1%}, повышенный порог: {base_threshold:.3f}")
        
        semantic_threshold = base_threshold

        # ===========================================================
        # 🔥 ПАТЧ 1: Поиск ближайшего слота С ЦЕНТРИРОВАНИЕМ
        # ===========================================================
        if self.slot_active.any():
            # 🔥 КРИТИЧЕСКИ ВАЖНО: все индексы и тензоры на device!
            # v10.0: torch.where returns tensor on same device as slot_active
            active_indices = torch.where(self.slot_active)[0]
            
            # centroids[indices] stays on same device
            active_centroids = self.centroids[active_indices]
            
            # ===========================================================
            # 🔥 ПАТЧ 1: Центрирование! Убираем глобальный bias эмбеддингов
            # Вычитаем среднее по измерениям, чтобы сравнивать только "форму" вектора
            # ===========================================================
            thought_centered = thought_vector - thought_vector.mean()
            centroids_centered = active_centroids - active_centroids.mean(dim=-1, keepdim=True)
            
            thought_centered = F.normalize(thought_centered, dim=-1, eps=1e-8)
            centroids_centered = F.normalize(centroids_centered, dim=-1, eps=1e-8)
            
            similarities = F.cosine_similarity(
                thought_centered.unsqueeze(0), 
                centroids_centered, 
                dim=-1
            )
            
            # ===========================================================
            # 🔥 v16.0: УСИЛЕННЫЙ штраф за монополию (двойной: linear + superlinear)
            # ПРОБЛЕМА v15.1: penalty=0.5*(share^0.7) при share=0.87 давал
            # penalty=0.46 — недостаточно! Слот с 87% hits всё ещё побеждал.
            # РЕШЕНИЕ: квадратичный штраф при больших долях — почти полная блокировка.
            # ===========================================================
            hits = self.slot_hit_count[active_indices].float()
            total_hits = hits.sum().clamp(min=1.0)
            hit_share = hits / total_hits
            
            linear_penalty = 0.3 * hit_share
            superlinear_penalty = 0.7 * (hit_share ** 2.0)  # квадрат при больших долях
            popularity_penalty = linear_penalty + superlinear_penalty
            similarities = similarities - popularity_penalty
            
            # ===========================================================
            # 🔥 v14.6 FIX: young_bonus НЕ добавляется к similarity!
            # РАНЬШЕ: similarity.clamp(0,1) + young_bonus → sim=1.026!
            # Это РАЗНЫЕ паттерны (cosine=0.95) получали sim=0.98 после bonus
            # и сливались (threshold=0.96) → потеря разнообразия.
            # ТЕПЕРЬ: similarities строго в [-1,1], young_bonus перенесён
            # в корректировку ПОРОГА (ниже, после max_sim).
            # ===========================================================
            similarities = similarities.clamp(min=-1.0, max=1.0)
            
            max_sim, best_local = similarities.max(dim=0)
            max_similarity = max_sim.item()
            best_slot = active_indices[best_local].item()
            
            # 🔥 v14.6: Снижаем ПОРОГ для молодых слотов (вместо boost similarity)
            # Если лучший слот — молодой (age < 100), снижаем semantic_threshold
            # чтобы дать ему шанс "выжить" и не быть поглощённым merge
            ages_raw = self.slot_age[active_indices].float()
            best_age = float(ages_raw[best_local].item())
            if best_age < 100:
                age_factor = 1.0 - best_age / 100.0
                semantic_threshold = max(0.80, semantic_threshold - 0.03 * age_factor)
        else:
            max_similarity = 0.0
            best_slot = self.core_slots

        result['similarity'] = max_similarity

        # 3. Решение
        # 🔥 v16.0: ТРОЙНАЯ защита от чёрных дыр:
        #   1) slot_is_dominant — hit_share > 30% → FORCE new_slot
        #   2) slot_is_overfull — hits+writes > 2× median → FORCE new_slot
        #   3) merge только если NEITHER условие не выполнено
        slot_is_overfull = False
        if max_similarity >= semantic_threshold and best_slot >= self.core_slots:
            active_mask_for_hits = self.slot_active.clone()
            active_hits = self.slot_hit_count[active_mask_for_hits].float()
            active_writes = self.slot_write_count[active_mask_for_hits].float()
            active_total = active_hits + active_writes
            if len(active_total) > 0:
                # 🔥 v16.0: MEDIAN вместо MEAN — робастен к выбросам (чёрным дырам)
                median_total = active_total.median().item()
                best_hits = self.slot_hit_count[best_slot].item()
                best_writes = self.slot_write_count[best_slot].item()
                best_total_usage = best_hits + best_writes
                # Снижен множитель с 3.0→2.0, порог со 100→50 — с median жёстче
                if median_total > 0 and best_total_usage > 2.0 * median_total and best_total_usage > 50:
                    slot_is_overfull = True
                    if self.step_count % 200 == 0:
                        logger.debug(f"🚫 Слот {best_slot} ПЕРЕПОЛНЕН (hits={best_hits}, writes={best_writes}, median={median_total:.0f}) — создаю новый")

        # 🔥 v16.0: slot_is_dominant + slot_is_overfull → FORCE NEW SLOT
        force_new_slot = slot_is_dominant or slot_is_overfull
        
        if max_similarity >= semantic_threshold and not force_new_slot:
            result['action'] = 'semantic_merge'
            result['slot_idx'] = best_slot
            self._oja_update(best_slot, thought_vector, thought_delta * 0.8)
            
            # 🔥 Диагностика (ПАТЧ 7: throttled — только каждые 200 записей)
            if self.step_count % 200 == 0:
                logger.debug(f"📊 MERGE → слот {best_slot} (sim={max_similarity:.4f} >= {semantic_threshold:.4f}, "
                           f"hits={self.slot_hit_count[best_slot].item()})")
        else:
            empty_slot = self._find_empty_slot()
            if empty_slot is not None:
                result['action'] = 'new_slot'
                result['slot_idx'] = empty_slot
                self._initialize_slot(empty_slot, thought_vector)
                if self.step_count % 200 == 0:
                    logger.debug(f"🆕 NEW SLOT {empty_slot} (sim={max_similarity:.4f} < {semantic_threshold:.4f})")
            else:
                # ===========================================================
                # 🔥 ИСПРАВЛЕНИЕ 5: защищаем ядерные слоты от перезаписи
                # ===========================================================
                slot_idx = self._find_least_useful_slot()
                
                # 🔴 ИСПРАВЛЕНИЕ: защищаем ядерные слоты от перезаписи
                if slot_idx < self.core_slots:
                    # Ядерный слот — находим первый не-ядерный неактивный
                    non_core_inactive = [
                        i for i in range(self.core_slots, self.num_slots)
                        if not self.slot_active[i].item()
                    ]
                    if non_core_inactive:
                        slot_idx = non_core_inactive[0]
                        result['action'] = 'new_slot'
                        self._initialize_slot(slot_idx, thought_vector)
                        if self.step_count % 200 == 0:
                            logger.debug(f"🆕 NEW SLOT (non-core) {slot_idx} (sim={max_similarity:.4f} < {semantic_threshold:.4f})")
                    else:
                        # Все слоты заняты — вытесняем наименее полезный НЕ-ядерный
                        non_core_utilities = self.slot_utility[self.core_slots:]
                        weakest_non_core = int(non_core_utilities.argmin().item()) + self.core_slots
                        slot_idx = weakest_non_core
                        result['action'] = 'replace_weakest'
                        self._oja_update(slot_idx, thought_vector, thought_delta)
                        if self.step_count % 200 == 0:
                            logger.debug(f"🔄 REPLACE WEAKEST → слот {slot_idx} (sim={max_similarity:.4f} < {semantic_threshold:.4f})")
                else:
                    result['action'] = 'replace_weakest'
                    result['slot_idx'] = slot_idx
                    self._oja_update(slot_idx, thought_vector, thought_delta)
                    if self.step_count % 200 == 0:
                        logger.debug(f"🔄 REPLACE WEAKEST → слот {slot_idx} (sim={max_similarity:.4f} < {semantic_threshold:.4f})")
                
                result['slot_idx'] = slot_idx

        slot_idx = result['slot_idx']

        # 4. Метаданные
        if thought_id not in self.membership[slot_idx]:
            self.membership[slot_idx].append(thought_id)
            if len(self.membership[slot_idx]) > MAX_MEMBERSHIP_PER_SLOT:
                self.membership[slot_idx] = self.membership[slot_idx][-MAX_MEMBERSHIP_PER_SLOT:]

        self.slot_write_count[slot_idx] += 1
        self.slot_last_activation[slot_idx] = self.step_count

        # 🔥 v16.0: ADAPTIVE utility boost + ANTI-DOMINANCE decay
        # ПРОБЛЕМА v14.8: даже с adaptive boost, utility доходит до 1.0
        # у доминирующих слотов (slot 14: utility=1.0, hits=86940).
        # ТЕПЕРЬ: если слот уже доминирует, его utility АКТИВНО снижается.
        if thought_delta > 0.7:
            current_u = self.slot_utility[slot_idx].item()
            adaptive_boost = UTILITY_BOOST_STRONG * (1.0 - current_u * 0.9)
            # 🔥 v16.0: Anti-dominance — штрафуем utility за высокие hit_share
            active_count_now = self.slot_active.sum().item()
            if active_count_now > 0:
                total_hits_now = self.slot_hit_count[self.slot_active].sum().item()
                if total_hits_now > 0:
                    my_hit_share = self.slot_hit_count[slot_idx].item() / total_hits_now
                    if my_hit_share > HIT_DOMINANCE_CAP:
                        # Доминирующий слот: utility РЕГУЛЯРНО снижается
                        dominance_decay = 0.95 * (1.0 - my_hit_share)  # 0.95 при 5%, 0.05 при 95%
                        adaptive_boost *= dominance_decay
                        if self.step_count % 200 == 0:
                            logger.debug(f"📉 Anti-dominance: слот {slot_idx} share={my_hit_share:.1%}, boost×{dominance_decay:.3f}")
            self.slot_utility[slot_idx] = min(1.0, current_u + adaptive_boost)
        elif thought_delta > 0.3:
            current_u = self.slot_utility[slot_idx].item()
            adaptive_boost = UTILITY_BOOST_STRONG * 0.3 * (1.0 - current_u * 0.9)
            self.slot_utility[slot_idx] = min(1.0, current_u + adaptive_boost)

        # 5. Обновление variance
        self._update_variance(slot_idx, thought_vector)
        
        # 6. Обновление переходов
        self._update_transition_matrix(slot_idx)
        
        # 7. Refinement через Linker
        if self.enable_linker and self.linker is not None and self.step_count % 5 == 0:
            links_created = self._neural_transition_refinement(slot_idx)
            result['links_created'] = links_created

        # 🔥 v14.10 FIX: INLINE Linker training — используем _linker_train_step
        # вместо step_count! step_count считает КАЖДУЮ запись в centroid
        # (мысли + продвижения из bridge = ~3000+ за цикл).
        # _linker_train_step инкрементируется только при реальных обучающих шагах
        # (вызовах из training loop). При 400 шагов обучения за цикл и
        # _linker_train_step % 20 → Linker обучается ~20 раз за цикл (нормально).
        # Старый вариант step_count % 50 → ~60 обучений за цикл (перебор).
        if self.enable_linker and self.linker is not None:
            hist_len = len(self.transition_history)
            if hist_len >= 24 and self._linker_train_step > 0 and self._linker_train_step % 20 == 0:
                # Rate limit: не чаще 1 раза в 5 секунд
                now = _time.time()
                if not hasattr(self, '_last_linker_inline_time'):
                    self._last_linker_inline_time = 0
                if now - self._last_linker_inline_time < 5.0:
                    pass  # Слишком рано, пропускаем
                else:
                    self._last_linker_inline_time = now
                    try:
                        if self.linker_optimizer is None:
                            self._ensure_linker_optimizer(self.centroids.device)
                        self._ensure_linker_device()
                        loss = self._train_linker()
                        if loss is not None and self.linker_updates % 20 == 0:
                            logger.info(f"🧠 Linker inline: loss={loss:.4f}, updates={self.linker_updates}")
                    except Exception as e:
                        logger.debug(f"⚠ Linker inline training error: {e}")

        self._stats['total_writes'] += 1
        self._update_cache()  # ✅ ДОБАВИТЬ
        return result
    
    def _neural_transition_refinement(self, current_slot_idx: int):
        """
        Создает семантические связи между слотами - ОПТИМИЗИРОВАННАЯ версия
        🔥 ИСПРАВЛЕНИЕ 7: сбалансированная асимметрия обратных связей
        """
        if not self.enable_linker or self.linker is None:
            return 0
        
        if not self.slot_active[current_slot_idx]:
            return 0
        
        try:
            with torch.no_grad():
                # Вектор текущего слота + его embedding
                current_vec = self.centroids[current_slot_idx].unsqueeze(0)
                current_embed = self.slot_embeddings(
                    torch.tensor([current_slot_idx], device=self.device)
                )
                
                # Предсказание связей через улучшенный linker
                raw_links = self.linker(current_vec, slot_embed=current_embed).squeeze(0)
                
                # Маска (только активные слоты, не себя, не ядро)
                mask = self.slot_active.clone()
                mask[current_slot_idx] = False
                mask[:self.core_slots] = False
                
                # Сигмоида -> вероятности
                links = torch.sigmoid(raw_links) * mask.float()
                
                # Нормируем
                if links.sum() > 0:
                    links = links / links.sum() * 0.2
                
                # Обновляем прямые связи
                self.transition_matrix.data[current_slot_idx] = torch.clamp(
                    0.9 * self.transition_matrix[current_slot_idx] + 0.1 * links,
                    0, 1
                )
                
                # 🔥 ИСПРАВЛЕНИЕ 7: сбалансированная обратная связь (0.5 вместо 0.2)
                # Теперь эффективный коэффициент: 0.1 * 0.5 = 0.05 (было 0.02)
                reverse = links * 0.5
                self.transition_matrix.data[:, current_slot_idx] = torch.clamp(
                    0.9 * self.transition_matrix[:, current_slot_idx] + 0.1 * reverse,
                    0, 1
                )
                
                # Подсчет количества связей
                return (links > 0.01).sum().item()
        except Exception as e:
            logger.debug(f"⚠ Linker refinement error: {e}")
            return 0

# ===================================================================
# 🔥 МЕТОД ОБУЧЕНИЯ LINKER (с embeddings)
# ===================================================================
    def _ensure_linker_optimizer(self, device=None):
        """ИСПРАВЛЕНИЕ: создаёт оптимизатор после перемещения linker на правильное устройство"""
        if not self.enable_linker or self.linker is None:
            return
        
        if device is None:
            device = self.centroids.device
        
        # Перемещаем linker если нужно
        linker_device = next(self.linker.parameters()).device
        if linker_device != device:
            logger.info(f"🔄 Перемещаю linker с {linker_device} на {device}")
            self.linker = self.linker.to(device)
            # После перемещения оптимизатор становится недействительным
            self.linker_optimizer = None
            self.linker_scheduler = None
        
        # ===========================================================
        # 🔥 ДОПОЛНИТЕЛЬНАЯ ПРОВЕРКА: даже если device совпал,
        # параметры могли быть пересозданы извне
        # ===========================================================
        if self.linker_optimizer is not None:
            opt_params = [p for g in self.linker_optimizer.param_groups for p in g['params']]
            linker_params = list(self.linker.parameters())
            
            # Проверяем, что объекты параметров совпадают (по id)
            if len(linker_params) != len(opt_params):
                logger.warning("⚠ Количество параметров изменилось, сбрасываю optimizer")
                self.linker_optimizer = None
                self.linker_scheduler = None
            else:
                for lp, op in zip(linker_params, opt_params):
                    if lp is not op:
                        logger.warning("⚠ Параметры linker изменились вне _ensure, сбрасываю optimizer")
                        self.linker_optimizer = None
                        self.linker_scheduler = None
                        break
        
        # Создаём оптимизатор если его нет
        if self.linker_optimizer is None:
            self.linker_optimizer = torch.optim.AdamW(
                self.linker.parameters(),
                lr=self.linker_lr,
                weight_decay=self.linker_weight_decay
            )
            # 🔥 v14.9: ReduceLROnPlateau убивал LR за ~160 обновлений
            # (step() на КАЖДОМ батче, patience=20 → 8 делений на 2).
            # ТЕПЕРЬ: CosineAnnealingWarmRestarts — LR плавно снижается
            # и восстанавливается, НЕ коллапсирует до нуля.
            self.linker_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.linker_optimizer, T_0=200, T_mult=2, eta_min=1e-4
            )
            self._linker_sched_step = 0  # счётчик для scheduler.step()
            logger.info(f"✅ Оптимизатор и scheduler linker созданы на {device} (CosineWarmRestarts T_0=200)")
        
        return self.linker_optimizer

    def _get_valid_transition_pairs(self, min_confidence: float = 0.05) -> List[Tuple[int, int]]:
        """
        Получает только надежные пары переходов для обучения.
        ИСПРАВЛЕНИЕ: .item() в цикле → предварительный set активных слотов (O(1) lookup).
        """
        # Один вызов вместо 2*len(history) вызовов .item()
        active_set: set = set(torch.where(self.slot_active)[0].tolist())

        valid_pairs = []
        for prev, nxt in self.transition_history:
            if not (0 <= prev < self.num_slots and 0 <= nxt < self.num_slots):
                continue
            if prev not in active_set or nxt not in active_set:
                continue
            if self.transition_matrix[prev, nxt].item() < min_confidence:
                continue
            valid_pairs.append((prev, nxt))

        return valid_pairs

    def _train_linker(self):
        """Обучение linker с фильтрацией по качеству переходов
        🔥 v14.2: Если grad disabled (sleep внутри torch.no_grad()),
        временно включаем grad для обучения linker. Linker — это
        отдельная подсеть со своим оптимизатором, её обучение не
        влияет на основной граф вычислений модели.
        """
        
        if not self.enable_linker or self.linker is None:
            return None
        
        # 🔥 v14.2: Если grad disabled, включаем временно.
        # Sleep вызывается из forward(), который может быть внутри
        # torch.no_grad() (generate()). Без этого linker НИКОГДА не обучается.
        _grad_was_disabled = not torch.is_grad_enabled()
        if _grad_was_disabled:
            # Нельзя просто вернуть None — linker никогда не обучится!
            # Включаем grad только для linker обучения.
            pass  # Будем использовать torch.enable_grad() ниже
        
        # Проверка устройства и создание оптимизатора
        device = self.centroids.device
        self._ensure_linker_optimizer(device)
        
        if self.linker_optimizer is None:
            logger.warning("⚠ Оптимизатор linker не создан, пропускаю обучение")
            return None
        
        if len(self.transition_history) < 24:
            if self.linker_updates == 0 and len(self.transition_history) > 0:
                logger.debug(f"⏳ Neural Linker: накоплено {len(self.transition_history)}/24 пар")
            return None
        
        # 🔥 v14.2: Запускаем обучение в enable_grad контексте,
        # т.к. sleep может быть вызван из torch.no_grad() (generate).
        # Linker — отдельная подсеть, её grad не влияет на модель.
        if _grad_was_disabled:
            return self._train_linker_with_grad()
        else:
            return self._train_linker_core()
    
    def _train_linker_with_grad(self):
        """v14.2: Wrapper для обучения linker с принудительным enable_grad"""
        with torch.enable_grad():
            return self._train_linker_core()
    
    def _train_linker_core(self):
        """v14.2: Ядро обучения linker. Вызывается с grad enabled."""
        # ===========================================================
        # 🔥 ИСПРАВЛЕНИЕ 1: улучшенная фильтрация с валидацией индексов
        # ===========================================================
        high_quality_pairs = []
        
        # Bootstrap phase: skip strict filtering for first 20 updates
        if self.linker_updates < 20:
            high_quality_pairs = self._get_valid_transition_pairs(min_confidence=0.01)
            if not high_quality_pairs:
                high_quality_pairs = list(self.transition_history)
            logger.debug(f"🔍 Linker bootstrap: используем {len(high_quality_pairs)} пар (updates={self.linker_updates})")
        elif len(self._transition_similarities) >= len(self.transition_history):
            sim_list = list(self._transition_similarities)
            history_list = list(self.transition_history)
            
            if sim_list:
                median_sim = float(np.median(sim_list))
                threshold = max(-0.5, median_sim * 0.6)
            else:
                threshold = -0.5
            
            for i, (prev, nxt) in enumerate(history_list):
                if i < len(sim_list) and sim_list[i] > threshold:
                    high_quality_pairs.append((prev, nxt))
            
            logger.debug(f"🔍 Linker: порог={threshold:.3f}, качественных={len(high_quality_pairs)}/{len(history_list)}")
            
            if len(high_quality_pairs) < 24:
                fallback_pairs = self._get_valid_transition_pairs(min_confidence=0.03)
                if len(fallback_pairs) >= 24:
                    high_quality_pairs = fallback_pairs
                    logger.debug(f"🔄 Linker fallback: {len(high_quality_pairs)} пар из transition_matrix")
        else:
            high_quality_pairs = list(self.transition_history)
            logger.debug(f"🔍 Linker: similarities не синхронизированы, используем все {len(high_quality_pairs)} пар")
        
        if len(high_quality_pairs) < 24:
            logger.debug(f"⚠ Недостаточно пар: {len(high_quality_pairs)} < 24")
            return None
        
        # ===========================================================
        # 🔥 ИСПРАВЛЕНИЕ 1: Валидация индексов перед использованием
        # ===========================================================
        valid_pairs = []
        for prev, nxt in high_quality_pairs:
            if 0 <= prev < self.num_slots and 0 <= nxt < self.num_slots:
                if self.slot_active[prev] and self.slot_active[nxt]:
                    valid_pairs.append((prev, nxt))
        
        if len(valid_pairs) < 24:
            logger.debug(f"⚠ После валидации индексов только {len(valid_pairs)} пар")
            return None
        
        high_quality_pairs = valid_pairs
        
        # Группируем и балансируем
        pairs_by_target = defaultdict(list)
        
        for prev, nxt in high_quality_pairs:
            pairs_by_target[nxt].append((prev, nxt))
        
        # Балансировка
        balanced_pairs = []
        target_counts = {}
        
        for target, pairs in pairs_by_target.items():
            target_counts[target] = len(pairs)
            sample_size = min(20, len(pairs))
            balanced_pairs.extend(random.sample(pairs, sample_size))
        
        logger.debug(f"📊 Распределение после балансировки: {target_counts}")
        
        if len(balanced_pairs) < 24:
            logger.debug(f"⚠ После балансировки только {len(balanced_pairs)} пар")
            return None
        
        # Сэмплируем батч
        batch_size = min(32, len(balanced_pairs))
        sampled_pairs = random.sample(balanced_pairs, batch_size)
        
        device = self.centroids.device
        
        # ===========================================================
        # 🔥 ИСПРАВЛЕНИЕ: Фильтруем индексы ДО создания тензора
        # ===========================================================
        valid_sampled_pairs = []
        for prev, nxt in sampled_pairs:
            if 0 <= prev < self.num_slots and 0 <= nxt < self.num_slots:
                if self.slot_active[prev] and self.slot_active[nxt]:
                    valid_sampled_pairs.append((prev, nxt))
        
        if len(valid_sampled_pairs) < 4:
            logger.debug(f"⚠ Недостаточно валидных пар после фильтрации: {len(valid_sampled_pairs)} < 4")
            return None
        
        # Сбор данных только для валидных пар
        prev_vecs = []
        prev_embeds = []
        target_slots = []
        
        for prev, nxt in valid_sampled_pairs:
            prev_vecs.append(self.centroids[prev].detach())
            prev_embeds.append(self.slot_embeddings.weight[prev].detach())
            target_slots.append(nxt)
        
        X = torch.stack(prev_vecs)
        
        if torch.isnan(X).any() or torch.isinf(X).any():
            logger.warning("⚠ NaN в X, пропускаем батч")
            return None
        
        if X.norm(dim=-1).min() < 1e-6:
            logger.warning("⚠ Нулевые векторы в X, пропускаем")
            return None
        
        X = F.normalize(X, dim=-1, eps=1e-8)
        
        E = torch.stack(prev_embeds)
        E = F.normalize(E, dim=-1, eps=1e-8)
        
        # Теперь безопасно создаём тензор
        y = torch.tensor(target_slots, device=device, dtype=torch.long)
        
        # Дополнительная проверка на всякий случай
        invalid_mask = (y < 0) | (y >= self.num_slots)
        if invalid_mask.any():
            logger.error(f"❌ Обнаружены невалидные индексы в target_slots: {y[invalid_mask]}")
            return None
        
        # ===========================================================
        # 🔥 ИСПРАВЛЕНИЕ: Правильная балансировка классов
        # ===========================================================
        present_classes = y.unique()
        class_weights = torch.ones(self.num_slots, device=device)
        
        for cls in present_classes:
            count = (y == cls).sum().float()
            class_weights[cls] = 1.0 / count.clamp(min=1.0)
        
        # ✅ Нормализуем веса правильно
        if len(present_classes) > 0:
            total_weight = class_weights[present_classes].sum()
            class_weights[present_classes] = class_weights[present_classes] / total_weight * len(present_classes)
        
        self.linker.train()
        pred = self.linker(X, slot_embed=E)
        
        loss = F.cross_entropy(pred, y, weight=class_weights.to(device))
        
        # 🔥 v14.9: repulsion loss УБРАН из Linker training!
        # РАНЬШЕ: repulsion добавлялся к CE loss → scheduler видел
        # "loss не уменьшается" (repulsion зависит от centroid конфигурации,
        # не от linker весов) → LR коллапсировал.
        # ТЕПЕРЬ: linker обучается ТОЛЬКО на cross-entropy.
        # repulsion = self.compute_repulsion_loss(strength=0.001)
        # loss = loss + repulsion
        
        loss_val = loss.item()
        
        if math.isnan(loss_val) or math.isinf(loss_val):
            logger.error(f"❌ loss={loss_val}, пропускаю обновление (NaN/Inf)")
            return None
        
        if loss_val > 10.0:
            logger.warning(f"⚠ Огромный loss={loss_val:.2f}, пропускаю обновление")
            return None
        
        if loss_val < 0.0:
            logger.warning(f"⚠ Отрицательный loss={loss_val:.2f}, пропускаю обновление")
            return None
        
        # Проверяем, что optimizer знает про актуальные параметры
        current_params = list(self.linker.parameters())
        opt_params = [p for g in self.linker_optimizer.param_groups for p in g['params']]
        
        params_mismatch = (
            len(current_params) != len(opt_params) or
            any(c is not o for c, o in zip(current_params, opt_params))
        )
        
        if params_mismatch:
            logger.warning("⚠ Linker optimizer устарел (параметры изменились), пересоздаю")
            self.linker_optimizer = torch.optim.AdamW(
                self.linker.parameters(),
                lr=self.linker_lr,
                weight_decay=self.linker_weight_decay
            )
            # 🔥 v14.9: CosineAnnealingWarmRestarts вместо ReduceLROnPlateau
            if hasattr(self, 'linker_scheduler') and self.linker_scheduler is not None:
                self.linker_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    self.linker_optimizer, T_0=200, T_mult=2, eta_min=1e-4
                )
                self._linker_sched_step = 0
        
        self.linker_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.linker.parameters(), 0.5)
        self.linker_optimizer.step()
        
        self.linker_updates += 1
        self.linker_losses.append(loss_val)
        
        # 🔥 v14.9: scheduler.step() раз в 10 обновлений, НЕ на каждый батч!
        # ReduceLROnPlateau.step(loss) на КАЖДОМ батче убивал LR.
        # CosineAnnealingWarmRestarts.step() тоже не нужно вызывать часто.
        if hasattr(self, 'linker_scheduler') and self.linker_scheduler is not None:
            if not hasattr(self, '_linker_sched_step'):
                self._linker_sched_step = 0
            self._linker_sched_step += 1
            
            if self._linker_sched_step % 10 == 0:
                old_lr = self.linker_optimizer.param_groups[0]['lr']
                self.linker_scheduler.step()
                new_lr = self.linker_optimizer.param_groups[0]['lr']
                if abs(new_lr - old_lr) > 1e-7:
                    logger.info(f"📉 Linker LR: {old_lr:.6f} → {new_lr:.6f}")
            
            if self.linker_updates % 50 == 0:
                cur_lr = self.linker_optimizer.param_groups[0]['lr']
                logger.info(f"📉 Linker текущий LR: {cur_lr:.6f}")
        
        self.linker.eval()
        
        # Вычисление точности и обновление curiosity
        with torch.no_grad():
            pred_probs = F.softmax(pred, dim=-1)
            pred_labels = pred_probs.argmax(dim=1)
            
            correct = (pred_labels == y).sum().item()
            accuracy_top1 = correct / len(y)
            
            top3_pred = pred_probs.topk(3, dim=1).indices
            correct_top3 = (top3_pred == y.unsqueeze(-1)).any(dim=1).float().mean().item()
            
            confidence_in_correct = pred_probs[torch.arange(len(y)), y].mean().item()
            entropy = -(pred_probs * torch.log(pred_probs + 1e-10)).sum(dim=1).mean().item()
            
            # Векторизованное обновление curiosity
            errors = (pred_labels != y)
            if errors.any():
                error_slots = y[errors]
                error_confs = pred_probs[errors, y[errors]]
                self.slot_curiosity[error_slots] += (1.0 - error_confs)
                # 🔥 ИСПРАВЛЕНО: clamp curiosity — без ограничения растёт бесконечно
                self.slot_curiosity.clamp_(max=2.0)
        
        # Логгирование
        if self.linker_updates == 1:
            logger.info(f"🧠 Neural Linker: ПЕРВОЕ ОБУЧЕНИЕ! loss={loss_val:.4f}")
            logger.info(f"   📊 Метрики: топ-1={accuracy_top1:.2%}, топ-3={correct_top3:.2%}, "
                        f"уверенность={confidence_in_correct:.3f}, энтропия={entropy:.3f}")
        elif self.linker_updates % 10 == 0:
            avg_loss = sum(self.linker_losses[-10:]) / min(10, len(self.linker_losses))
            logger.info(f"🧠 Neural Linker: обновление #{self.linker_updates}, "
                        f"loss={loss_val:.4f}, avg_loss={avg_loss:.4f}")
            logger.info(f"   📊 Метрики: топ-1={accuracy_top1:.2%}, топ-3={correct_top3:.2%}, "
                        f"уверенность={confidence_in_correct:.3f}, энтропия={entropy:.3f}")
            
            unique_targets = len(set(target_slots))
            most_common = max(set(target_slots), key=target_slots.count) if target_slots else "None"
            logger.info(f"   Батч: {unique_targets} уникальных target, "
                        f"мажоритарный: {most_common}")
        
        return loss_val

    def _train_embedding_projector(self):
        """Обучает проектор эмбеддингов
        🔥 v21.1: Вызывается ВНЕ no_grad контекста! (был внутри → молчал)
        """
        # Обучаем ТОЛЬКО на активных слотах!
        active_mask = self.slot_active
        if not active_mask.any():
            logger.debug("📐 Проектор: нет активных слотов, пропускаю")
            return
        
        n_active = active_mask.sum().item()
        
        # 🔥 v21.1: Диагностика — логируем ВХОД в функцию
        proj_params = list(self._embedding_projector.parameters())
        dec_params = list(self._embedding_decoder.parameters())
        proj_has_grad = all(p.requires_grad for p in proj_params)
        dec_has_grad = all(p.requires_grad for p in dec_params)
        
        if not proj_has_grad or not dec_has_grad:
            logger.warning(
                f"⚠️ Проектор: requires_grad сброшен! "
                f"projector={proj_has_grad}, decoder={dec_has_grad} — принудительно включаю"
            )
            for p in proj_params:
                p.requires_grad_(True)
            for p in dec_params:
                p.requires_grad_(True)
        
        with torch.enable_grad():
            # Детэчим ТОЛЬКО активные центроиды
            active_centroids = self.centroids[active_mask].detach().clone()
            
            # Проецируем
            projected = self._embedding_projector(active_centroids)
            projected_norm = F.normalize(projected, dim=-1, eps=1e-8)
            
            # Восстанавливаем
            reconstructed = self._embedding_decoder(projected_norm)
            
            # Reconstruction loss
            recon_loss = F.mse_loss(reconstructed, active_centroids)
            
            # ДИАГНОСТИКА
            if not recon_loss.requires_grad:
                logger.warning(
                    f"⚠️ Проектор: loss.requires_grad=False! "
                    f"active_slots={n_active}, proj_params={len(proj_params)}, "
                    f"dec_params={len(dec_params)}"
                )
                return
            
            if not hasattr(self, '_projector_optimizer'):
                self._projector_optimizer = torch.optim.Adam(
                    list(self._embedding_projector.parameters()) + 
                    list(self._embedding_decoder.parameters()),
                    lr=0.001
                )
                logger.info(f"📐 Создан _projector_optimizer")
            
            self._projector_optimizer.zero_grad()
            recon_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self._embedding_projector.parameters()) + 
                list(self._embedding_decoder.parameters()),
                max_norm=0.5
            )
            self._projector_optimizer.step()
            
            # Логируем каждый раз
            logger.info(
                f"📐 Проектор обучен: loss={recon_loss.item():.6f}, "
                f"active_slots={n_active}/512"
            )

    def _ensure_linker_device(self):
        """
        Гарантирует, что все компоненты linker на правильном устройстве
        """
        if self.linker is None:
            return
        
        device = self.centroids.device
        linker_device = next(self.linker.parameters()).device
        
        if linker_device != device:
            logger.debug(f"🔄 Перемещаю linker с {linker_device} на {device}")
            self.linker = self.linker.to(device)
            
            # Также перемещаем состояния оптимизатора
            if self.linker_optimizer is not None:
                for state in self.linker_optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor) and v.device != device:
                            state[k] = v.to(device)

# ===================================================================
# Улучшенное обновление variance (EMA)
# ===================================================================
    def _update_variance(self, slot_idx: int, new_vector: torch.Tensor):
        """🔥 ВЕКТОРИЗОВАННОЕ обновление variance с синхронизацией устройств"""
        # 🔥 ИСПРАВЛЕНИЕ: тензорное сравнение вместо .item()
        if self.slot_write_count[slot_idx].item() < 2:
            return
        
        # 🔥 v10.0: убраны избыточные .to(device) — device гарантируется на входе
        # (раньше .to() вызывался на каждом шаге, создавая overhead даже как no-op)
        
        # Убежp�аемся, что centroid на правильном устройстве
        centroid = self.centroids[slot_idx]  # v10.0: slicing doesn't change device
        
        # Убеждаемся, что new_vector на правильном устройстве
        # v10.0: new_vector уже на device — гарантируется вызывающим кодом
        
        # Векторизованное вычисление расстояния
        distance = 1.0 - F.cosine_similarity(
            new_vector.unsqueeze(0), 
            centroid.unsqueeze(0)
        )
        
        alpha = 0.1
        self.slot_variance[slot_idx] = (1 - alpha) * self.slot_variance[slot_idx] + alpha * (distance ** 2)

# ===================================================================
# Oja update
# ===================================================================
    def _oja_update(self, slot_idx: int, thought_vector: torch.Tensor, delta: float):
        with torch.no_grad():
            w = self.centroids[slot_idx]
            momentum_val = self.momentum[slot_idx]
            
            # v10.0: conditional check instead of unconditional .to()
            x = thought_vector if thought_vector.device == w.device else thought_vector.to(w.device)
            x = F.normalize(x, dim=-1, eps=1e-8)
            
            y = (w * x).sum()
            eta = 0.05 * (0.3 + 0.7 * delta)
            gradient = y * (x - y * w)
            gradient = torch.clamp(gradient, -1.0, 1.0)
            
            if torch.isnan(gradient).any():
                return
            
            new_momentum = 0.9 * momentum_val + 0.1 * gradient
            if torch.isnan(new_momentum).any():
                new_momentum = torch.zeros_like(momentum_val)
            
            self.momentum.data[slot_idx] = new_momentum
            w_new = w + eta * new_momentum
            
            # Межслотовая репульсия
            if self.slot_active.sum() > 1:
                active_idx = torch.where(self.slot_active)[0]
                active_idx = active_idx[active_idx != slot_idx]
                
                if len(active_idx) > 0:
                    # ✅ ЯВНО указываем устройство
                    other_centroids = self.centroids[active_idx]  # v10.0: same device as w
                    sims = F.cosine_similarity(w_new.unsqueeze(0), other_centroids, dim=-1)
                    max_sim_val = sims.max()
                    
                    if max_sim_val > 0.85:
                        closest_idx = sims.argmax()
                        closest_centroid = other_centroids[closest_idx]
                        repulsion_dir = w_new - closest_centroid
                        repulsion_dir = F.normalize(repulsion_dir, dim=-1, eps=1e-8)
                        repulsion_strength = 0.05 * (max_sim_val - 0.85) / 0.15
                        w_new = w_new + repulsion_strength * repulsion_dir
            
            if torch.isnan(w_new).any() or torch.isinf(w_new).any():
                self.centroids.data[slot_idx] = F.normalize(torch.randn_like(w) * 0.02, dim=-1, eps=1e-8)
                self.momentum.data[slot_idx].zero_()
            else:
                self.centroids.data[slot_idx] = F.normalize(w_new, dim=-1, eps=1e-8)
            
            if not self.slot_active[slot_idx]:
                self.slot_active[slot_idx] = True
            
            self._cache_dirty = True

    def _initialize_slot(self, slot_idx: int, thought_vector: torch.Tensor):
        """Инициализация нового слота с проверкой устройства"""
        with torch.no_grad():
            # 🔥 ВАЖНО: убеждаемся, что вектор на правильном устройстве
            vec = thought_vector if thought_vector.device == self.centroids.device else thought_vector.to(self.centroids.device)
            self.centroids.data[slot_idx] = F.normalize(vec, dim=-1, eps=1e-8)
            self.slot_active[slot_idx] = True
            self.slot_write_count[slot_idx] = 1
            self.slot_utility[slot_idx] = self.new_slot_initial_utility
            self.slot_variance[slot_idx] = 0.0
            self.slot_age[slot_idx] = 0
            self.momentum[slot_idx].zero_()
            self.membership[slot_idx] = []
            self._cache_dirty = True

    def _find_empty_slot(self) -> Optional[int]:
        """Находит пустой слот"""
        self._ensure_device_consistency()  # гарантия
        
        inactive_mask = ~self.slot_active
        inactive_mask[:self.core_slots] = False
        
        if inactive_mask.any():
            indices = torch.where(inactive_mask)[0]
            return int(indices[0].item())
        return None

    def _find_least_useful_slot(self) -> int:
        """
        🔥 ИСПРАВЛЕНИЕ 5: Улучшенный поиск наименее полезного слота
        """
        # ===========================================================
        # Стратегия 1: Только активные, незамороженные, не-ядерные
        # ===========================================================
        candidates = self.slot_utility.clone()
        
        # Маскируем защищённые слоты
        candidates[:self.core_slots] = float('inf')      # Ядро неприкосновенно
        candidates[~self.slot_active] = float('inf')     # Только активные
        candidates[self.slot_frozen] = float('inf')      # Замороженные защищены
        
        # Проверяем, остались ли кандидаты
        if not torch.isinf(candidates).all():
            return candidates.argmin().item()
        
        # ===========================================================
        # Стратегия 2: Разрешаем замороженные (но не ядро)
        # ===========================================================
        logger.debug("⚠ Стратегия 1 не дала кандидатов, разрешаем замороженные слоты")
        candidates = self.slot_utility.clone()
        
        candidates[:self.core_slots] = float('inf')      # Ядро всё ещё неприкосновенно
        candidates[~self.slot_active] = float('inf')     # Только активные
        
        if not torch.isinf(candidates).all():
            idx = candidates.argmin().item()
            logger.info(f"🔄 Выбран замороженный слот {idx} для перезаписи")
            return idx
        
        # ===========================================================
        # Стратегия 3: Любой не-ядерный (даже неактивный)
        # ===========================================================
        logger.debug("⚠ Стратегия 2 не дала кандидатов, разрешаем неактивные слоты")
        candidates = self.slot_utility.clone()
        
        candidates[:self.core_slots] = float('inf')      # Только не ядро
        
        if not torch.isinf(candidates).all():
            idx = candidates.argmin().item()
            logger.info(f"🔄 Выбран неактивный слот {idx} для инициализации")
            return idx
        
        # ===========================================================
        # Стратегия 4: КРИТИЧЕСКАЯ СИТУАЦИЯ - нет свободных слотов
        # ===========================================================
        logger.error("❌ КРИТИЧЕСКАЯ ОШИБКА: все слоты заняты или защищены!")
        
        # В отчаянной ситуации выбираем слот с минимальной utility среди не-ядерных
        non_core_utilities = self.slot_utility[self.core_slots:]
        if len(non_core_utilities) > 0:
            weakest_idx = non_core_utilities.argmin().item() + self.core_slots
            logger.warning(f"⚠ Вынужденный выбор слота {weakest_idx}")
            return weakest_idx
        
        # Если даже это не сработало, возвращаем первый не-ядерный слот
        for i in range(self.core_slots, self.num_slots):
            return i
        
        # Абсолютный fallback (не должен достигаться)
        return self.core_slots

    def _update_transition_matrix(self, current_slot: int):
        """ИСПРАВЛЕНИЕ 4: использование buffer_size вместо хардкода"""
        if len(self._activation_history) == 0:
            self._activation_history.append(current_slot)
            return
        
        prev_slot = self._activation_history[-1]
        if prev_slot == current_slot:
            return
        
        # Вычисляем семантическую близость
        prev_centroid = self.centroids[prev_slot]
        curr_centroid = self.centroids[current_slot]
        
        semantic_sim = F.cosine_similarity(
            prev_centroid.unsqueeze(0),
            curr_centroid.unsqueeze(0)
        ).item()
        
        # ИСПРАВЛЕНИЕ 4: используем buffer_size вместо хардкода
        with torch.no_grad():
            self.transition_history.append((prev_slot, current_slot))
            self._transition_similarities.append(semantic_sim)
            
            # Обновляем матрицу только для качественных переходов
            if semantic_sim > 0.3:
                self.transition_matrix.data[prev_slot, current_slot] = torch.clamp(
                    self.transition_matrix[prev_slot, current_slot] + 0.2,
                    max=1.0
                )
                self.transition_matrix.data[current_slot, prev_slot] = torch.clamp(
                    self.transition_matrix[current_slot, prev_slot] + 0.06,
                    max=1.0
                )

        self._activation_history.append(current_slot)
        if len(self._activation_history) > 100:
            self._activation_history = self._activation_history[-100:]
        
        # 🔥 ИСПРАВЛЕНИЕ 4: используем buffer_size
        if len(self.transition_history) > self.buffer_size:
            # Преобразуем в список и обратно для обрезки
            history_list = list(self.transition_history)
            sim_list = list(self._transition_similarities)
            
            self.transition_history = deque(history_list[-self.buffer_size:], maxlen=self.buffer_size)
            self._transition_similarities = deque(sim_list[-self.buffer_size:], maxlen=self.buffer_size)

# ===================================================================
# ЗАПРОС К ПАМЯТИ
# ===================================================================
    def _update_cache(self):
        """Обновляет кэш активных центроидов"""
        if not self._cache_dirty:
            return
        
        device = self.centroids.device
        
        active_mask = self.slot_active
        if active_mask.any():
            indices = torch.where(active_mask)[0]
            self._cached_active_indices = indices.clone().to(device)
            self._cached_active_centroids = self.centroids[indices].clone().to(device)
        else:
            self._cached_active_indices = torch.zeros(0, dtype=torch.long, device=device)
            self._cached_active_centroids = torch.zeros(0, self.slot_dim, device=device)
        
        self._cache_dirty = False
        # Логируем только при значительных изменениях
        if len(self._cached_active_indices) > 10:
            logger.debug(f"🔄 Кэш обновлён: {len(self._cached_active_indices)} слотов")

    def increment_linker_step(self):
        """🔥 Инкрементирует счётчик обучающих шагов для Linker.
        
        Вызывается из основного training loop модели (НЕ из update_slot_centroid!).
        Это гарантирует, что Linker обучается пропорционально реальным шагам
        обучения, а не количеству записей в centroid-память.
        
        Без этого: step_count += 1 при КАЖДОЙ записи → ~3000 за цикл
        Linker обучался 60+ раз за цикл (монополизация GPU).
        С этим: _linker_train_step += 1 при каждом обучающем шаге → ~400 за цикл
        Linker обучается ~20 раз за цикл (нормально).
        """
        self._linker_train_step += 1

    def query(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5,
        use_transitions: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        🔥 ПОЛНОСТЬЮ ВЕКТОРИЗОВАННЫЙ запрос к памяти (без циклов, без .item())
        """
        # 1. Приводим запрос к устройству модели
        input_device = query_vector.device
        model_device = self.centroids.device
        
        query_vector = query_vector.to(model_device)
        query_vector = F.normalize(query_vector.view(-1), dim=-1)
        
        # 2. Проверяем кэш
        if self._cache_dirty:
            self._update_cache()
        
        # 3. Проверяем наличие активных слотов
        if len(self._cached_active_indices) == 0:
            return torch.zeros(self.slot_dim, device=input_device), {
                'found': 0,
                'top_slots': [],
                'top_sims': [],
                'weights': []
            }
        
        # 4. Используем кэш
        active_indices = self._cached_active_indices
        active_centroids = self._cached_active_centroids
        
        # 5. Считаем схожесть
        # 🔥 v21.0: ЦЕНТРИРОВАНИЕ — убираем глобальный bias!
        # ПРОБЛЕМА: без центрирования доминирующий слот (7366 hits) побеждает
        # всегда, потому что все векторы имеют общий bias в одном направлении.
        # Центрирование (вычитание среднего) делает cosine similarity более
        # чувствительным к РЕАЛЬНЫМ различиям, а не к общему направлению.
        q_centered = query_vector - query_vector.mean()
        q_centered = F.normalize(q_centered, dim=-1, eps=1e-8)
        
        c_centered = active_centroids - active_centroids.mean(dim=-1, keepdim=True)
        c_centered = F.normalize(c_centered, dim=-1, eps=1e-8)
        
        similarities = torch.matmul(q_centered.unsqueeze(0), c_centered.T).squeeze(0)
        similarities = similarities.clamp(-1.0, 1.0)
        
        # ===========================================================
        # 🔥 ВЕКТОРИЗОВАННЫЕ ШТРАФЫ/БОНУСЫ (БЕЗ ЦИКЛА!)
        # ===========================================================
        hits = self.slot_hit_count[active_indices].float()
        
        # Штраф для очень частых (hits > 100000)
        high_hits_mask = hits > 100000
        if high_hits_mask.any():
            penalty = torch.min(
                torch.full_like(hits[high_hits_mask], 0.5),
                (hits[high_hits_mask] - 100000) / 200000
            )
            similarities[high_hits_mask] -= penalty
        
        # Бонус для редких (hits < 1000)
        low_hits_mask = hits < 1000
        if low_hits_mask.any():
            bonus = 0.1 * (1.0 - hits[low_hits_mask] / 1000)
            similarities[low_hits_mask] += bonus
        
        # 6. Добавляем влияние переходов (векторизованно)
        if use_transitions and len(self._activation_history) > 0:
            recent_slot = self._activation_history[-1]
            boost = self.transition_matrix[recent_slot][active_indices]
            similarities = similarities + 0.2 * boost
        
        # 7. Выбираем top-k
        k = min(top_k, len(active_indices))
        top_sims, top_local = similarities.topk(k)
        top_slots = active_indices[top_local]
        
        # ===========================================================
        # 🔥 ВЕКТОРИЗОВАННОЕ ОБНОВЛЕНИЕ СТАТИСТИКИ
        # ===========================================================
        # Обновляем hit_count (векторизованно)
        self.slot_hit_count[top_slots] += 1
        
        # 🔥 v14.6: Адаптивный utility boost в query (вместо фиксированного +0.035)
        # РАНЬШЕ: +0.035 всегда → 20165 hits × 0.035 = мгновенная насыщенность 1.0
        # ТЕПЕРЬ: boost = 0.01 + 0.025 * (1 - current_utility) — убывает при росте
        # При util=0: boost=0.035 (быстрый старт)
        # При util=0.5: boost=0.0225 (замедление)
        # При util=0.9: boost=0.0125 (медленный рост)
        # При util=1.0: boost=0.01 (минимальный, но ненулевой)
        # 🔥 v21.0: Снижен query boost + micro-decay для стабильности utility
        # РАНЬШЕ: boost=0.01+0.025*(1-u) → между maintenance накапливались boost'ы
        # → utility прыгала 0.195→0.524 за 3 минуты
        # ТЕПЕРЬ: boost уменьшен вдвое + micro-decay 0.998 на каждый query
        current_utils = self.slot_utility[top_slots]
        adaptive_boost = 0.005 + 0.012 * (1.0 - current_utils)
        # Micro-decay: 0.2% decay на каждый query (компенсирует накопление)
        self.slot_utility[top_slots] = torch.min(
            torch.ones_like(self.slot_utility[top_slots]),
            self.slot_utility[top_slots] * 0.998 + adaptive_boost
        )
        
        # 8. Обновляем историю переходов
        if use_transitions:
            current_slot = top_slots[0].item()  # только один .item() в конце
            
            if len(self._activation_history) > 0:
                prev_slot = self._activation_history[-1]
                if prev_slot != current_slot:
                    # Можно добавить логику если нужно
                    pass
            
            self._activation_history.append(current_slot)
            if len(self._activation_history) > 100:
                self._activation_history = self._activation_history[-100:]
        
        # 9. Формируем контекст
        top_centroids = self.centroids[top_slots]
        weights = F.softmax(top_sims, dim=0)
        context = torch.sum(top_centroids * weights.unsqueeze(-1), dim=0)
        context = F.normalize(context, dim=-1)
        context = context.to(input_device)
        
        return context, {
            'found': k,
            'top_slots': top_slots.cpu().tolist(),
            'top_sims': top_sims.cpu().tolist(),
            'weights': weights.cpu().tolist(),
        }

    def to(self, device):
        """🔧 ИСПРАВЛЕНИЕ 1: Перемещает все компоненты на указанное устройство с правильным созданием оптимизатора"""
        if device == self.device and not self._is_meta:
            return self
        
        logger.debug(f"📱 Перемещение CentroidMemoryManager с {self.device} на {device}")
        
        # 🔥 ВАЖНО: Сначала перемещаем все параметры через super()
        result = super().to(device)
        
        # Дополнительная обработка
        self.device = device
        self._is_meta = False
        
        # Сбрасываем кэш
        self._cached_active_indices = torch.zeros(0, dtype=torch.long, device=device)
        self._cached_active_centroids = torch.zeros(0, self.slot_dim, device=device)
        
        # 🔥🔥🔥 КЛЮЧЕВОЕ ИСПРАВЛЕНИЕ: Перемещаем linker и ПЕРЕСОЗДАЁМ оптимизатор
        if hasattr(self, 'linker') and self.linker is not None:
            # Сначала перемещаем linker
            self.linker = self.linker.to(device)
            
            # ✅ LINKER-2: ВСЕГДА пересоздаём оптимизатор после перемещения!
            self.linker_optimizer = torch.optim.AdamW(
                self.linker.parameters(),
                lr=self.linker_lr,
                weight_decay=self.linker_weight_decay
            )
            
            # ✅ LINKER-3: Создаём scheduler (v14.9: CosineAnnealingWarmRestarts)
            self.linker_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.linker_optimizer,
                T_0=200,
                T_mult=2,
                eta_min=1e-4
            )
            self._linker_sched_step = 0
            
            logger.info(f"✅ Оптимизатор и scheduler linker'а пересозданы на {device} (CosineWarmRestarts)")
        
        self._cache_dirty = True
        
        logger.debug(f"✅ CentroidMemoryManager перемещён на {device}")
        return result

    def _ensure_device_consistency(self):
        """
        🔥 ГАРАНТИРУЕТ, что все тензоры на одном устройстве
        🔥 ИСПРАВЛЕНИЕ 1: правильная синхронизация slot_embeddings.weight
        """
        if self._is_meta:
            return
        
        main_device = self.centroids.device
        any_mismatch = False
        
        # Список всех буферов для проверки
        buffers_to_check = [
            ('centroids', self.centroids),
            ('transition_matrix', self.transition_matrix),
            ('slot_utility', self.slot_utility),
            ('slot_hit_count', self.slot_hit_count),
            ('slot_write_count', self.slot_write_count),
            ('slot_variance', self.slot_variance),
            ('slot_age', self.slot_age),
            ('slot_frozen', self.slot_frozen),
            ('slot_last_activation', self.slot_last_activation),
            ('slot_active', self.slot_active),
            ('momentum', self.momentum),
            ('slot_curiosity', self.slot_curiosity),
        ]
        
        # Проверяем каждый буфер
        for name, tensor in buffers_to_check:
            if tensor.device != main_device:
                logger.warning(f"⚠ {name} на {tensor.device}, перемещаю на {main_device}")
                any_mismatch = True
                if isinstance(tensor, nn.Parameter):
                    tensor.data = tensor.data.to(main_device)
                else:
                    # Для register_buffer и других тензоров
                    setattr(self, name, tensor.to(main_device))
        
        # 🔥 ИСПРАВЛЕНИЕ 1: специальная обработка для slot_embeddings.weight
        if hasattr(self, 'slot_embeddings'):
            embed_weight = self.slot_embeddings.weight
            if embed_weight.device != main_device:
                logger.warning(f"⚠ slot_embeddings.weight на {embed_weight.device}, перемещаю на {main_device}")
                # ✅ Правильный способ: перемещаем весь embedding модуль
                self.slot_embeddings = self.slot_embeddings.to(main_device)
                any_mismatch = True
        
        # Проверяем кэш
        if hasattr(self, '_cached_active_indices'):
            if self._cached_active_indices.device != main_device:
                logger.warning(f"⚠ _cached_active_indices на {self._cached_active_indices.device}, ПЕРЕСОЗДАЮ")
                self._cached_active_indices = torch.zeros(0, dtype=torch.long, device=main_device)
                any_mismatch = True
        
        if hasattr(self, '_cached_active_centroids'):
            if self._cached_active_centroids.device != main_device:
                logger.warning(f"⚠ _cached_active_centroids на {self._cached_active_centroids.device}, ПЕРЕСОЗДАЮ")
                self._cached_active_centroids = torch.zeros(0, self.slot_dim, device=main_device)
                any_mismatch = True
        
        # Если были несоответствия, помечаем кэш как грязный
        if any_mismatch:
            self._cache_dirty = True
            logger.info(f"✅ Исправлены несоответствия устройств, все на {main_device}")
 
    def reset_cache(self):
        """
        🔥 Принудительный сброс кэша
        """
        device = self.centroids.device
        self._cached_active_indices = torch.zeros(0, dtype=torch.long, device=device)
        self._cached_active_centroids = torch.zeros(0, self.slot_dim, device=device)
        self._cache_dirty = True
        logger.debug(f"🔄 Кэш принудительно сброшен на {device}")
        return self
 
# ===================================================================
# ОБСЛУЖИВАНИЕ ПАМЯТИ (с adaptive utility decay)
# ===================================================================
    def run_maintenance(self) -> Dict[str, int]:
        """🚀 ОПТИМИЗИРОВАННОЕ обслуживание памяти с синхронизацией embeddings"""
        stats = {'merged': 0, 'split': 0, 'evicted': 0}
        
        # ===========================================================
        # 🔥 ОПТИМИЗИРОВАННАЯ проверка устройств (реже)
        # ===========================================================
        if not hasattr(self, '_maintenance_counter'):
            self._maintenance_counter = 0
        
        self._maintenance_counter += 1
        
        # Проверяем устройства только если кэш грязный или раз в 5 вызовов
        if self._cache_dirty or self._maintenance_counter % 5 == 0:
            self._ensure_device_consistency()
            if self._maintenance_counter % 5 == 0:
                logger.debug(f"🧹 Плановая проверка устройств (вызов {self._maintenance_counter})")
        
        # 🔧 ИСПРАВЛЕНИЕ #9: Применяем decay к curiosity здесь (раз за обслуживание)
        self.slot_curiosity *= self.curiosity_decay
        # 🔥 ИСПРАВЛЕНО: clamp после decay — защитная мера от бесконечного роста
        self.slot_curiosity.clamp_(max=2.0)
        
        # Получаем активные индексы и сразу перемещаем на правильное устройство
        device = self.centroids.device
        active_mask = self.slot_active.clone()
        active_mask[:self.core_slots] = False
        active_indices = torch.where(active_mask)[0].to(device)
        
        if len(active_indices) < 2:
            return stats
        
        # ===================================================================
        # MERGE (🔥 FIX: центрирование + popularity penalty как в update_slot_centroid)
        # Без этого новые слоты создавались, но тут же сливались обратно
        # из-за высокой "сырой" cosine similarity (без учёта доминирования)
        # ===================================================================
        active_centroids = self.centroids[active_indices]
        active_centroids_norm = F.normalize(active_centroids, dim=-1)
        
        active_centered = active_centroids_norm - active_centroids_norm.mean(dim=-1, keepdim=True)
        active_centered = F.normalize(active_centered, dim=-1, eps=1e-8)
        
        sim_matrix = torch.mm(active_centered, active_centered.t())
        # 🔥 v14.7: Clamp — FP errors после centering+normalize могут дать >1.0
        sim_matrix = sim_matrix.clamp(min=-1.0, max=1.0)
        
        hits = self.slot_hit_count[active_indices].float()
        total_hits = hits.sum().clamp(min=1.0)
        hit_share = hits / total_hits
        # 🔥 v20.1: Согласованный penalty с update_slot_centroid (superlinear!)
        # РАНЬШЕ: тут был только linear 0.3*(share^0.7), а в update — linear+superlinear.
        # Из-за этого maintenance легко сливал доминирующие слоты.
        linear_penalty = 0.3 * hit_share
        superlinear_penalty = 0.7 * (hit_share ** 2.0)
        penalty_vec = linear_penalty + superlinear_penalty
        penalty_matrix = (penalty_vec.unsqueeze(1) + penalty_vec.unsqueeze(0)) * 0.5
        sim_matrix = sim_matrix - penalty_matrix
        
        # 🔥 v20.1: Динамический порог merge при высокой заполненности
        # ПРОБЛЕМА: при 98% заполненности merge_threshold=0.96 слишком строгий,
        # merge почти не работает → слоты не освобождаются → память полна.
        # РЕШЕНИЕ: при fill > 90% снижаем порог до merge_threshold_high_fill
        fill_ratio = len(active_indices) / self.num_slots
        effective_merge_threshold = self.merge_threshold
        if fill_ratio > 0.90:
            # Прогрессивное снижение: при 90%→0.94, при 98%→0.92, при 100%→0.90
            excess = (fill_ratio - 0.90) / 0.10  # 0..1
            effective_merge_threshold = self.merge_threshold - (self.merge_threshold - self.merge_threshold_high_fill) * excess
            effective_merge_threshold = max(0.88, effective_merge_threshold)
        
        triu_mask = torch.triu(torch.ones_like(sim_matrix), diagonal=1).bool()
        merge_candidates = (sim_matrix > effective_merge_threshold) & triu_mask
        
        # 🔥 v21.0: Динамический лимит merge при высокой заполненности
        # РАНЬШЕ: всегда 3 — при 98% fill этого мало
        # ТЕПЕРЬ: при fill>95% до 6 merge за cycle
        if fill_ratio > 0.95:
            max_merges_per_cycle = 6
        elif fill_ratio > 0.90:
            max_merges_per_cycle = 4
        else:
            max_merges_per_cycle = 3
        
        if merge_candidates.any():
            pairs = torch.nonzero(merge_candidates)
            
            sim_values = sim_matrix[merge_candidates]
            sorted_order = torch.argsort(sim_values, descending=True)
            pairs = pairs[sorted_order]
            
            merged_set = set()
            # 🔥 v14.9: Получаем avg hits для проверки переполнения
            active_hits_arr = self.slot_hit_count[active_indices].float()
            avg_hits_maint = active_hits_arr.mean().item() if len(active_hits_arr) > 0 else 0
            
            for pair in pairs:
                i, j = pair.tolist()
                slot_a = active_indices[i].item()
                slot_b = active_indices[j].item()
                
                if slot_a in merged_set or slot_b in merged_set:
                    continue
                if self.slot_frozen[slot_a].item() or self.slot_frozen[slot_b].item():
                    continue
                
                # 🔥 v14.9: НЕ сливаем в переполненный слот
                hits_a = self.slot_hit_count[slot_a].item()
                hits_b = self.slot_hit_count[slot_b].item()
                target_slot = slot_a if hits_a >= hits_b else slot_b
                if avg_hits_maint > 0 and self.slot_hit_count[target_slot].item() > 3.0 * avg_hits_maint and self.slot_hit_count[target_slot].item() > 500:
                    continue  # Пропускаем — слот-приёмник переполнен
                
                self._merge_slots(slot_a, slot_b)
                merged_set.add(slot_b)
                stats['merged'] += 1
                
                if stats['merged'] >= max_merges_per_cycle:
                    break
        
        # 🔥 v20.1: Диагностика merge при высокой заполненности
        if fill_ratio > 0.90:
            n_merge_candidates = merge_candidates.sum().item() if merge_candidates.any() else 0
            if self._maintenance_counter % 20 == 0:
                logger.info(f"🧹 Centroid maintenance: fill={fill_ratio:.1%}, "
                           f"merge_threshold={effective_merge_threshold:.3f}, "
                           f"candidates={n_merge_candidates}, merged={stats['merged']}, "
                           f"free={self.num_slots - self.slot_active.sum().item()}")
        
        # ===================================================================
        # SPLIT
        # ===================================================================
        # Обновляем активные индексы (могли измениться после merge)
        active_mask = self.slot_active.clone()
        active_mask[:self.core_slots] = False
        active_indices = torch.where(active_mask)[0].to(device)
        
        if len(active_indices) > 0:
            variances = self.slot_variance[active_indices]
            high_var_mask = variances > self.split_variance_threshold
            
            if high_var_mask.any():
                split_candidates = active_indices[high_var_mask]
                
                max_splits = min(2, len(split_candidates))
                if max_splits > 0:
                    sorted_idx = torch.argsort(variances[high_var_mask], descending=True)
                    for idx in sorted_idx[:max_splits]:
                        slot_idx = split_candidates[idx].item()
                        
                        empty_slot = self._find_empty_slot()
                        if empty_slot is not None:
                            self._split_slot(slot_idx, empty_slot)
                            stats['split'] += 1
        
        # ===================================================================
        # EVICTION
        # ===================================================================
        # Обновляем активные индексы
        active_mask = self.slot_active.clone()
        active_mask[:self.core_slots] = False
        active_indices = torch.where(active_mask)[0].to(device)
        
        if len(active_indices) > 0:
            # 🔥 v20.1: Адаптивный порог eviction при высокой заполненности
            fill_ratio = len(active_indices) / self.num_slots
            if fill_ratio > 0.95:
                evict_util_threshold = self.eviction_high_fill_threshold  # 0.15
            else:
                evict_util_threshold = self.eviction_utility_threshold  # 0.01
            
            low_utility = self.slot_utility[active_indices] < evict_util_threshold
            old_enough = self.slot_age[active_indices] > 5
            low_hits = self.slot_hit_count[active_indices] < 3
                
            # 🔥 v21.0: При fill > 95% ослабляем условия eviction!
            # РАНЬШЕ: low_utility & old_enough & low_hits — почти невозможно,
            # т.к. каждый query даёт hit_count += 1, и после 3 запросов
            # слот иммунен к eviction. Результат: 0 evictions за всю историю!
            # ТЕПЕРЬ: при fill>95% убираем требование low_hits
            if fill_ratio > 0.95:
                evict_mask = low_utility & old_enough
            else:
                evict_mask = low_utility & old_enough & low_hits
            
            if evict_mask.any():
                evict_candidates = active_indices[evict_mask]
                
                # 🔥 v21.0: Больше eviction при высокой заполненности
                if fill_ratio > 0.95:
                    max_evictions = min(8, len(evict_candidates))
                else:
                    max_evictions = min(3, len(evict_candidates))
                
                if max_evictions > 0:
                    utilities = self.slot_utility[evict_candidates]
                    _, sorted_idx = torch.sort(utilities)
                    
                    for idx in sorted_idx[:max_evictions]:
                        slot_idx = evict_candidates[idx].item()
                        self._evict_slot(slot_idx)
                        stats['evicted'] += 1
            else:
                # 🔥 v21.0: Диагностика — почему нет eviction
                if fill_ratio > 0.95 and self._maintenance_counter % 20 == 0:
                    n_low_util = low_utility.sum().item()
                    n_old = old_enough.sum().item()
                    n_low_hits = low_hits.sum().item()
                    logger.info(
                        f"🔍 Eviction diag (fill={fill_ratio:.1%}): "
                        f"low_util={n_low_util}, old={n_old}, low_hits={n_low_hits}"
                    )
        
        # ===========================================================
        # 🔥 ОБНОВЛЕНИЕ ЭМБЕДДИНГОВ ЧЕРЕЗ ПРОЕКТОР (если он существует)
        # 🔥 v21.0: EMA обновляем ТОЛЬКО активные слоты!
        # РАНЬШЕ: projected = projector(self.centroids) — ВСЕ 512, включая
        # 8 нулевых → slot_embeddings для неактивных слотов искажались
        # ТЕПЕРЬ: только active слоты получают EMA обновление
        # ===========================================================
        # ===========================================================
        # 🔥 v21.1: EMA и ПРОЕКТОР — РАЗДЕЛЕНЫ!
        # РАНЬШЕ: проектор вызывался внутри with torch.no_grad() —
        # если _train_embedding_projector() выбрасывал исключение,
        # оно могло проглатываться молча + enable_grad внутри no_grad
        # может не сработать в некоторых версиях PyTorch.
        # ТЕПЕРЬ: EMA в no_grad, проектор — отдельно, вне no_grad.
        # ===========================================================
        if hasattr(self, '_embedding_projector') and self._embedding_projector is not None:
            # EMA обновление — без градиентов
            with torch.no_grad():
                active_mask_ema = self.slot_active
                if active_mask_ema.any():
                    # Проецируем ТОЛЬКО активные центроиды
                    active_centroids_proj = self.centroids[active_mask_ema]
                    projected = self._embedding_projector(active_centroids_proj)
                    projected_norm = F.normalize(projected, dim=-1, eps=1e-8)
                    
                    # Мягкое EMA-обновление только для активных индексов
                    alpha = 0.05
                    active_indices_ema = torch.where(active_mask_ema)[0]
                    self.slot_embeddings.weight.data[active_indices_ema] = (
                        (1 - alpha) * self.slot_embeddings.weight.data[active_indices_ema] + 
                        alpha * projected_norm
                    )
            
            # 🔥 v21.1: Проектор — ВНЕ no_grad, с try/except
            # Обучаем КАЖДЫЙ maintenance cycle (не % 10) — проектор лёгкий,
            # и нам нужно убедиться что он реально работает
            try:
                self._train_embedding_projector()
            except Exception as e:
                logger.warning(f"⚠️ Projector training error: {e}")
                import traceback
                logger.debug(traceback.format_exc())
        
        # ===================================================================
        # ✅ АДАПТИВНЫЙ DECAY И НОРМАЛИЗАЦИЯ TRANSITION MATRIX
        # ===================================================================
        with torch.no_grad():
            # ===========================================================
            # 🔥 ОПТИМИЗИРОВАННОЕ вычисление usage_rate
            # ===========================================================
            steps_since_last = self.step_count - self._last_maintenance_step
            if steps_since_last > 0 and self.slot_active.any():
                # Гарантируем одинаковое устройство
                if self._prev_hit_count.device != self.slot_hit_count.device:
                    self._prev_hit_count = self._prev_hit_count.to(self.slot_hit_count.device)
                
                # Векторизованное вычисление прироста
                hit_increase = (self.slot_hit_count - self._prev_hit_count).float()
                usage_rate = hit_increase[self.slot_active].mean().item() / steps_since_last
            else:
                usage_rate = 0.0
            
            # Сохраняем текущие хиты для следующего раза
            self._prev_hit_count = self.slot_hit_count.clone()
            self._last_maintenance_step = self.step_count
            
            # 🔥 v14.8: ПРОГРЕССИВНЫЙ decay для utility
            # РАНЬШЕ: uniform *= 0.990 → hub-слоты (utility=0.99) 
            # получают decay=0.01, но boost=0.018 → utility ВСЕГДА растёт
            # ТЕПЕРЬ: decay зависит от utility — чем выше, тем сильнее
            base_decay = 0.990
            transition_decay = base_decay + 0.004 * min(1.0, usage_rate)
            self.transition_matrix.data *= transition_decay
            
            # 🔥 v14.8: Progressive utility decay
            # util=0.9: decay=0.990-0.01=0.980 (2% decay)
            # util=0.5: decay=0.990-0.003=0.987 (1.3% decay) 
            # util=0.1: decay=0.990-0.0003=0.990 (1% decay)
            active_utils = self.slot_utility[self.slot_active]
            util_ratio = active_utils.clamp(min=0.0, max=1.0)
            progressive = 0.01 * util_ratio.pow(2)  # extra decay for high-utility
            utility_decay = base_decay - progressive  # 0.990 - 0.01*(u²)
            self.slot_utility[self.slot_active] *= utility_decay
            
            # 🔥 v20.1: DECAY hit_count — КРИТИЧЕСКАЯ ПРОБЛЕМА!
            # ПРОБЛЕМА: hit_count и write_count ТОЛЬКО растут, никогда не уменьшаются.
            # Доминирующий слот с 86000 hits будет доминировать ВЕЧНО,
            # потому что hit_share не меняется. Anti-dominance penalty
            # зависит от hit_share, но без decay доля не уменьшается.
            # РЕШЕНИЕ: EMA decay hit_count — 0.999 за обслуживание.
            # При 50 обслуживаний: hits * 0.999^50 = hits * 0.951
            # Слот с 86000 hits через 100 обслуживаний: 86000 * 0.999^100 = 77795
            # Это позволяет новым слотам "догнать" и снизить доминирование.
            self.slot_hit_count[self.slot_active] = (
                self.slot_hit_count[self.slot_active].float() * 0.999
            ).long()
            self.slot_write_count[self.slot_active] = (
                self.slot_write_count[self.slot_active].float() * 0.999
            ).long()
            
            # 🔧 Безопасное копирование для нормализации
            row_sums = self.transition_matrix.sum(dim=1, keepdim=True) + 1e-8
            self.transition_matrix.data.copy_(self.transition_matrix.data / row_sums)
            
            self.slot_age[self.slot_active] += 1
            
            # Обрезаем membership
            active_indices_list = torch.where(self.slot_active)[0].cpu().tolist()
            for slot_idx in active_indices_list:
                if len(self.membership[slot_idx]) > 10:
                    self.membership[slot_idx] = self.membership[slot_idx][-10:]
        
        # Обновляем статистику
        self._stats['total_merges'] += stats['merged']
        self._stats['total_splits'] += stats['split']
        self._stats['total_evictions'] += stats['evicted']
        
        if self.slot_active.any():
            self._stats['avg_slot_utility'] = self.slot_utility[self.slot_active].mean().item()
        
        # ===================================================================
        # 🔥 ОБУЧЕНИЕ NEURAL LINKER
        # 🔥 v14.2: Добавлена проверка linker_train_frequency (раньше был dead code)
        # 🔥 v14.3: Добавлена диагностика — почему линкер не обучается
        # ===================================================================
        if self.enable_linker:
            hist_len = len(self.transition_history)
            # 🔥 v14.3: Логируем состояние линкера каждые 10 обслуживаний
            if self._maintenance_counter % 10 == 0:
                logger.info(f"🧠 Linker diag: history={hist_len}/24, "
                           f"optimizer={'yes' if self.linker_optimizer is not None else 'NO'}, "
                           f"updates={self.linker_updates}, "
                           f"counter={self._maintenance_counter}")
            
            if hist_len >= 24:
                # 🔥 v14.2: Проверяем частоту обучения
                if self.linker_train_frequency > 1 and self._maintenance_counter % self.linker_train_frequency != 0:
                    pass  # Пропускаем — не подошло время
                else:
                    # Убедимся, что оптимизатор создан
                    if self.linker_optimizer is None:
                        self._ensure_linker_optimizer()
                    
                    self._ensure_linker_device()
                    loss = self._train_linker()
                    if loss is not None:
                        logger.info(f"🧠 Linker: обучен 1 раз (loss={loss:.4f}, всего={self.linker_updates})")
                    else:
                        # 🔥 v14.3: Логируем причину неудачи
                        if self._maintenance_counter % 20 == 0:
                            logger.info(f"🧠 Linker: _train_linker() вернул None (history={hist_len}, updates={self.linker_updates})")
        
        return stats

    def _merge_slots(self, target_slot: int, source_slot: int):
        """ИСПРАВЛЕНИЕ 8: оптимизированный merge с обновлением last_activation"""
        with torch.no_grad():
            n_target = len(self.membership[target_slot]) + 1
            n_source = len(self.membership[source_slot]) + 1
            total = n_target + n_source
            
            target_centroid = self.centroids[target_slot]
            source_centroid = self.centroids[source_slot]
            
            merged = (target_centroid * (n_target / total) + 
                      source_centroid * (n_source / total))
            
            self.centroids.data[target_slot] = F.normalize(merged, dim=-1, eps=1e-8)
            
            self.membership[target_slot].extend(self.membership[source_slot])
            if len(self.membership[target_slot]) > MAX_MEMBERSHIP_PER_SLOT:
                self.membership[target_slot] = self.membership[target_slot][-MAX_MEMBERSHIP_PER_SLOT:]
            
            self.membership[source_slot] = []
            
            # 🔥 ИСПРАВЛЕНИЕ: обновляем last_activation
            self.slot_last_activation[target_slot] = max(
                self.slot_last_activation[target_slot].item(),
                self.slot_last_activation[source_slot].item()
            )
            
            self.slot_write_count[target_slot] += self.slot_write_count[source_slot]
            self.slot_hit_count[target_slot] += self.slot_hit_count[source_slot]
            self.slot_utility[target_slot] = max(
                self.slot_utility[target_slot].item(),
                self.slot_utility[source_slot].item()
            )
            
            # Обновляем transition matrix с нормализацией
            self.transition_matrix.data[target_slot] += self.transition_matrix[source_slot]
            self.transition_matrix.data[:, target_slot] += self.transition_matrix[:, source_slot]
            
            # Нормализуем
            row_sum = self.transition_matrix[target_slot].sum()
            if row_sum > 0:
                self.transition_matrix.data[target_slot] = self.transition_matrix[target_slot] / row_sum
            
            col_sum = self.transition_matrix[:, target_slot].sum()
            if col_sum > 0:
                self.transition_matrix.data[:, target_slot] = self.transition_matrix[:, target_slot] / col_sum
            
            self._evict_slot(source_slot)

    def _split_slot(self, slot_idx: int, new_slot_idx: int):
        """ИСПРАВЛЕНИЕ 6.4: УЛУЧШЕННЫЙ split с более разнообразными центроидами"""
        members = self.membership[slot_idx]
        if len(members) < 2:
            return
        
        # Разделяем membership
        mid = len(members) // 2
        new_members = members[mid:]
        old_members = members[:mid]
        
        self.membership[slot_idx] = old_members
        self.membership[new_slot_idx] = new_members
        
        with torch.no_grad():
            centroid = self.centroids[slot_idx]
            
            # Улучшенный split: разносим в ортогональные направления
            noise1 = F.normalize(torch.randn_like(centroid), dim=-1) * 0.2
            noise2 = F.normalize(torch.randn_like(centroid), dim=-1) * 0.2
            
            # Делаем noise2 ортогональным noise1
            noise2 = noise2 - (noise2 * noise1).sum() * noise1
            noise2 = F.normalize(noise2, dim=-1) * 0.2
            
            self.centroids.data[slot_idx] = F.normalize(centroid + noise1, dim=-1, eps=1e-8)
            self.centroids.data[new_slot_idx] = F.normalize(centroid + noise2, dim=-1, eps=1e-8)
            
            self.slot_active[new_slot_idx] = True
            self.slot_write_count[new_slot_idx] = len(new_members)
            self.slot_utility[new_slot_idx] = self.slot_utility[slot_idx].item() * 0.5
            self.slot_variance[new_slot_idx] = 0.0
            self.slot_age[new_slot_idx] = 0
            
            self.momentum.data[new_slot_idx] = torch.zeros_like(centroid)
            
            self.slot_variance[slot_idx] *= 0.5
            
            self._cache_dirty = True

    def _evict_slot(self, slot_idx: int):
        """Деактивировать слот"""
        with torch.no_grad():
            self.slot_active[slot_idx] = False
            self.centroids.data[slot_idx].zero_()
            self.slot_utility[slot_idx] = 0.0
            self.slot_hit_count[slot_idx] = 0
            self.slot_write_count[slot_idx] = 0
            self.slot_variance[slot_idx] = 0.0
            self.slot_age[slot_idx] = 0
            self.momentum.data[slot_idx].zero_()
            self.transition_matrix.data[slot_idx, :] = 0
            self.transition_matrix.data[:, slot_idx] = 0
            self._cache_dirty = True
        
        self.membership[slot_idx] = []

# ===================================================================
# СОВМЕСТИМОСТЬ С HEBB
# ===================================================================

    def consolidate_hebb_to_centroid(self, thought_data: Dict) -> bool:
        """Вызывается из Hebb-слоя для консолидации сильных паттернов"""
        if 'snapshot' not in thought_data:
            return False

        try:
            snapshot = thought_data['snapshot']
            if isinstance(snapshot, list):
                vector = torch.tensor(snapshot, dtype=torch.float32, device=self.device)
            else:
                vector = snapshot.to(self.device)

            vector = F.normalize(vector.view(-1), dim=-1)

            thought_id = thought_data.get('step', self.step_count)
            delta = thought_data.get('delta', 0.65)

            result = self.update_slot_centroid(
                thought_vector=vector,
                thought_id=thought_id,
                thought_delta=delta
            )

            if result['action'] != 'none':
                logger.debug(f"🔗 Hebb → Centroid: {result['action']} (sim={result['similarity']:.3f})")
                return True
            return False

        except Exception as e:
            logger.debug(f"⚠ Ошибка консолидации Hebb-паттерна: {e}")
            return False

# ===================================================================
# УТИЛИТЫ И АНАЛИЗ
# ===================================================================

    def get_character_graph(self) -> torch.Tensor:
        """Граф характера"""
        row_sums = self.transition_matrix.sum(dim=1, keepdim=True) + 1e-8
        return self.transition_matrix / row_sums

    def get_core_personality(self) -> torch.Tensor:
        """Ядро личности"""
        return self.centroids[:self.core_slots].clone()

    def freeze_core(self):
        """Заморозить ядро личности"""
        self.slot_frozen[:self.core_slots] = True
        logger.info(f"❄️ Ядро личности заморожено: {self.core_slots} слотов")

    def get_stats(self) -> Dict:
        """Статистика"""
        active_count = self.slot_active.sum().item()
        non_zero = (self.transition_matrix.abs() > 0.01).sum().item()
        total = self.num_slots ** 2
        
        stats = {
            'active_slots': active_count,
            'total_slots': self.num_slots,
            'utilization': active_count / self.num_slots if self.num_slots > 0 else 0,
            'avg_utility': self._stats['avg_slot_utility'],
            'total_writes': self._stats['total_writes'],
            'total_merges': self._stats['total_merges'],
            'total_splits': self._stats['total_splits'],
            'total_evictions': self._stats['total_evictions'],
            'transition_density': non_zero / total if total > 0 else 0,
            'transition_non_zero': non_zero,
            'transition_total': total,
            'avg_membership_size': sum(len(m) for m in self.membership) / max(1, active_count),
            'avg_curiosity': self.slot_curiosity.mean().item(),
        }
        
        if self.enable_linker:
            stats['linker_active'] = True
            stats['linker_updates'] = self.linker_updates
            stats['linker_loss'] = sum(self.linker_losses[-10:]) / max(1, len(self.linker_losses[-10:])) if self.linker_losses else 0
            stats['linker_history_size'] = len(self.transition_history)
        
        return stats

    def analyze_transitions(self):
        """Анализирует качество связей в центроидной памяти"""
        if not self.slot_active.any():
            logger.info("🔗 Нет активных слотов для анализа связей")
            return {
                'density': 0.0,
                'mean_strength': 0.0,
                'entropy': 0.0,
                'non_zero': 0,
                'total': 0
            }
        
        active_indices = torch.where(self.slot_active)[0]
        trans = self.transition_matrix[active_indices][:, active_indices]
        
        non_zero = (trans > 0.01).sum().item()
        total = active_indices.size(0) ** 2
        density = non_zero / total if total > 0 else 0
        
        if non_zero > 0:
            mean_strength = trans[trans > 0.01].mean().item()
        else:
            mean_strength = 0.0
        
        row_sums = trans.sum(dim=1, keepdim=True).clamp(min=1e-8)
        probs = trans / row_sums
        # 🔥 v14.8 FIX: entropy=nan когда probs содержит nan/inf
        # (нулевые строки → trans/1e-8 → огромные числа → nan)
        valid_rows = row_sums.squeeze() > 0.01
        if valid_rows.any():
            row_probs = probs[valid_rows]
            # Защита: только положительные probs для log, иначе nan
            safe_probs = row_probs.clamp(min=1e-10)
            log_probs = safe_probs.log()
            entropy = -(safe_probs * log_probs).sum(dim=1).mean().item()
            # Доп. проверка
            if math.isnan(entropy) or math.isinf(entropy):
                entropy = 0.0
        else:
            entropy = 0.0
        
        logger.info(f"🔗 Анализ связей: плотность={density:.4f} ({non_zero}/{total}), "
                    f"средняя сила={mean_strength:.3f}, энтропия={entropy:.3f}")
        
        return {
            'density': density,
            'mean_strength': mean_strength,
            'entropy': entropy,
            'non_zero': non_zero,
            'total': total,
            'active_slots': active_indices.size(0)
        }

    def show_hubs(self, top_k=5):
        """Показывает самые связные слоты (хабы)"""
        if not self.slot_active.any():
            logger.info("🌟 Нет активных слотов для анализа хабов")
            return []
        
        threshold = 0.01
        in_degree = (self.transition_matrix > threshold).sum(dim=0).float()
        out_degree = (self.transition_matrix > threshold).sum(dim=1).float()
        total_degree = in_degree + out_degree
        
        total_degree[~self.slot_active] = -1
        
        k = min(top_k, (self.slot_active).sum().item())
        if k == 0:
            return []
        
        values, indices = torch.topk(total_degree, k)
        
        logger.info(f"🌟 Топ-{k} хабов центроидной памяти:")
        hubs_info = []
        for i, (idx, val) in enumerate(zip(indices.tolist(), values.tolist())):
            utility = self.slot_utility[idx].item()
            age = self.slot_age[idx].item()
            write_count = self.slot_write_count[idx].item()
            hit_count = self.slot_hit_count[idx].item()
            
            logger.info(f"   #{i+1}: слот {idx}, связей={int(val)}, "
                       f"utility={utility:.3f}, age={age}, "
                       f"записей={write_count}, попаданий={hit_count}")
            
            hubs_info.append({
                'slot': idx,
                'connections': int(val),
                'utility': utility,
                'age': age,
                'write_count': write_count,
                'hit_count': hit_count
            })
        
        return hubs_info

    # Удаление мёртвого кода - оставляем как заглушку с предупреждением
    def visualize_transition_network(self, top_n=20):
        """ИСПРАВЛЕНИЕ 6.6: visualize_transition_network не реализован"""
        logger.warning("visualize_transition_network не реализован")
        return None

    def linker_status(self):
        """Показывает статус Neural Linker (БЕЗОПАСНАЯ ВЕРСИЯ)"""
        if not self.enable_linker or self.linker is None:
            logger.info("🧠 Neural Linker: ОТКЛЮЧЁН")
            return
        
        status = f"🧠 Neural Linker: "
        status += f"обновлений={self.linker_updates}, "
        status += f"история переходов={len(self.transition_history)}"
        
        # ✅ БЕЗОПАСНО проверяем наличие атрибутов
        quality_stats = self.get_transition_quality_stats() if hasattr(self, 'get_transition_quality_stats') else {}
        
        if quality_stats:
            avg_sim = quality_stats.get('avg_semantic_sim', 0.0)
            high_ratio = quality_stats.get('high_quality_ratio', 0.0)
            status += f", семантическое качество={avg_sim:.3f}"
            status += f", high-quality={high_ratio:.1%}"
        
        if self.linker_losses:
            avg_loss = sum(self.linker_losses[-10:]) / min(10, len(self.linker_losses))
            status += f", последний loss={self.linker_losses[-1]:.4f}"
            status += f", avg_loss={avg_loss:.4f}"
        else:
            status += f", ещё не обучался"
        
        logger.info(status)
        
        # Проверяем качество на свежих данных
        if len(self.transition_history) >= 32:
            valid_pairs = self._get_valid_transition_pairs(min_confidence=0.05)
            if len(valid_pairs) >= 16:
                logger.info(f"✅ Доступно {len(valid_pairs)} сильных пар для обучения")
            else:
                logger.info(f"   ⏳ Нужно ещё {16 - len(valid_pairs)} сильных пар")
        
        return {
            'updates': self.linker_updates,
            'history_size': len(self.transition_history),
            'losses': self.linker_losses[-10:] if self.linker_losses else [],
            'quality_stats': quality_stats
        }

    def get_transition_quality_stats(self) -> Dict:
        """БЕЗОПАСНО получает статистику качества переходов"""
        # Проверяем наличие всех необходимых атрибутов
        if not hasattr(self, '_transition_similarities') or not self._transition_similarities:
            return {
                'avg_semantic_sim': 0.0, 
                'transition_count': len(getattr(self, 'transition_history', [])),
                'high_quality_ratio': 0.0,
                'low_quality_ratio': 0.0
            }
        
        recent = list(self._transition_similarities)[-1000:]
        if not recent:
            return {
                'avg_semantic_sim': 0.0,
                'transition_count': len(self.transition_history),
                'high_quality_ratio': 0.0,
                'low_quality_ratio': 0.0
            }
        
        avg_sim = sum(recent) / len(recent)
        
        high_quality = sum(1 for s in recent if s > 0.5)
        low_quality = sum(1 for s in recent if s < 0.2)
        
        return {
            'avg_semantic_sim': avg_sim,
            'transition_count': len(self.transition_history),
            'high_quality_ratio': high_quality / len(recent),
            'low_quality_ratio': low_quality / len(recent),
            'recent_quality': recent[-10:] if recent else []
        }

    def state_dict_custom(self) -> Dict:
        """
        💾 СОХРАНЕНИЕ СОСТОЯНИЯ (с безопасной проверкой атрибутов)
        🔥 ИСПРАВЛЕНИЕ 2: правильное сохранение оптимизатора по индексу параметров
        """
        # Базовые тензоры
        state = {
            'centroids': self.centroids.data.clone(),
            'transition_matrix': self.transition_matrix.data.clone(),
            'slot_utility': self.slot_utility.clone(),
            'slot_hit_count': self.slot_hit_count.clone(),
            'slot_write_count': self.slot_write_count.clone(),
            'slot_variance': self.slot_variance.clone(),
            'slot_age': self.slot_age.clone(),
            'slot_frozen': self.slot_frozen.clone(),
            'slot_active': self.slot_active.clone(),
            'slot_last_activation': self.slot_last_activation.clone(),
            'momentum': self.momentum.clone(),
            'slot_curiosity': self.slot_curiosity.clone(),
            'slot_embeddings': self.slot_embeddings.state_dict(),
            'membership': [list(m) for m in self.membership],
            'stats': self._stats.copy(),
            'step_count': self.step_count,
            'buffer_size': self.buffer_size,
            'semantic_thresholds': list(self.semantic_thresholds),
            'activation_history': self._activation_history.copy(),
            'transition_history': list(self.transition_history) if hasattr(self, 'transition_history') else [],

            # 🔥 v21.0: Сохраняем _maintenance_counter!
            # РАНЬШЕ: не сохранялся → после загрузки чекпоинта сбрасывался в 0
            # → Projector обучение требовало _maintenance_counter % 50 == 0
            # → НИКОГДА не достигалось если модель перезагружалась чаще 50 циклов
            '_maintenance_counter': getattr(self, '_maintenance_counter', 0),

            # Параметры Linker
            'enable_linker': self.enable_linker,
            'linker_lr': self.linker_lr,
            'linker_weight_decay': self.linker_weight_decay,
            'linker_batch_size': self.linker_batch_size,
            'linker_train_frequency': self.linker_train_frequency,
        }
        
        # ===========================================================
        # 🔥 ДОБАВЛЯЕМ ПРОЕКТОР И ДЕКОДЕР
        # ===========================================================
        if hasattr(self, '_embedding_projector') and self._embedding_projector is not None:
            state['_embedding_projector'] = self._embedding_projector.state_dict()
        if hasattr(self, '_embedding_decoder') and self._embedding_decoder is not None:
            state['_embedding_decoder'] = self._embedding_decoder.state_dict()
        
        # Сохраняем атрибуты Linker
        if hasattr(self, 'linker_updates'):
            state['linker_updates'] = self.linker_updates
        else:
            state['linker_updates'] = 0
        
        if hasattr(self, 'linker_losses'):
            state['linker_losses'] = self.linker_losses.copy()
        else:
            state['linker_losses'] = []
        
        if hasattr(self, '_transition_similarities'):
            state['_transition_similarities'] = list(self._transition_similarities)
        else:
            state['_transition_similarities'] = []
        
        if hasattr(self, '_cache_dirty'):
            state['_cache_dirty'] = self._cache_dirty
        else:
            state['_cache_dirty'] = True
        
        # ===========================================================
        # 🔥🔥🔥 СОХРАНЕНИЕ LINKER (с правильной сериализацией оптимизатора)
        # ===========================================================
        if self.enable_linker and hasattr(self, 'linker') and self.linker is not None:
            try:
                # Сохраняем веса Linker
                state['linker_state'] = self.linker.state_dict()
                
                # ===========================================================
                # 🔥 ИСПРАВЛЕНИЕ 2: Сохраняем оптимизатор по индексу параметров
                # ===========================================================
                if hasattr(self, 'linker_optimizer') and self.linker_optimizer is not None:
                    # Получаем state_dict оптимизатора
                    opt_state = self.linker_optimizer.state_dict()
                    
                    # Создаём копию для сохранения с перемаппингом по индексу
                    saved_opt_state = {
                        'param_groups': opt_state['param_groups'],
                        'state': {}
                    }
                    
                    # Сохраняем состояние по индексу параметра вместо id
                    param_list = list(self.linker.parameters())
                    for idx, param in enumerate(param_list):
                        if param in opt_state['state']:
                            # Копируем состояние
                            param_state = {}
                            for k, v in opt_state['state'][param].items():
                                if isinstance(v, torch.Tensor):
                                    param_state[k] = v.cpu().clone()
                                else:
                                    param_state[k] = v
                            saved_opt_state['state'][idx] = param_state
                    
                    state['linker_optimizer'] = saved_opt_state
                    logger.debug(f"💾 Оптимизатор Linker сохранён по индексу (idx={len(param_list)})")
                
                # Сохраняем состояние scheduler (если есть)
                if hasattr(self, 'linker_scheduler') and self.linker_scheduler is not None:
                    try:
                        state['linker_scheduler'] = self.linker_scheduler.state_dict()
                        logger.debug(f"💾 Scheduler Linker сохранён")
                    except Exception as e:
                        logger.warning(f"⚠ Ошибка сохранения scheduler'а: {e}")
                
                logger.info(f"🧠 Linker сохранён: обновлений={state['linker_updates']}, "
                           f"история={len(state['transition_history'])}")
                
            except Exception as e:
                logger.warning(f"⚠ Ошибка сохранения Linker: {e}")
                import traceback
                logger.debug(traceback.format_exc())
        
        return state

    def load_state_dict_custom(self, state: Dict):
        """
        📂 ЗАГРУЗКА СОСТОЯНИЯ (с проверкой устройств)
        🔥 ИСПРАВЛЕНИЕ 2: правильное восстановление оптимизатора по индексу
        🔥 ИСПРАВЛЕНИЕ 10: сохранение defaultdict типа для optimizer.state
        """
        with torch.no_grad():
            # ЗАГРУЗКА БАЗОВЫХ ТЕНЗОРОВ с проверкой размерностей
            if not hasattr(self.centroids, 'is_meta') or not self.centroids.is_meta:
                if 'centroids' in state:
                    centroid_data = state['centroids'].to(self.device)
                    if centroid_data.shape == self.centroids.shape:
                        self.centroids.data.copy_(centroid_data)
                    else:
                        logger.warning(f"⚠ Несовпадение размеров centroids: загружаемый {centroid_data.shape} != {self.centroids.shape}")
                
                if 'transition_matrix' in state:
                    trans_data = state['transition_matrix'].to(self.device)
                    if trans_data.shape == self.transition_matrix.shape:
                        self.transition_matrix.data.copy_(trans_data)
                    else:
                        logger.warning(f"⚠ Несовпадение размеров transition_matrix")
                
                # Буферы с проверкой
                buffer_keys = ['slot_utility', 'slot_hit_count', 'slot_write_count',
                              'slot_variance', 'slot_age', 'slot_frozen',
                              'slot_active', 'slot_last_activation', 'momentum', 'slot_curiosity']
                
                for key in buffer_keys:
                    if key in state:
                        buffer_data = state[key].to(self.device)
                        if buffer_data.shape == getattr(self, key).shape:
                            getattr(self, key).copy_(buffer_data)
                        else:
                            logger.warning(f"⚠ Несовпадение размеров {key}")
                
                if 'slot_embeddings' in state:
                    try:
                        self.slot_embeddings.load_state_dict(state['slot_embeddings'])
                    except Exception as e:
                        logger.warning(f"⚠ Ошибка загрузки slot_embeddings: {e}")
            
            # Загружаем membership
            if 'membership' in state:
                self.membership = [list(m) for m in state['membership']]
            
            # Загружаем статистику
            if 'stats' in state:
                self._stats = state['stats'].copy()
            
            # Восстанавливаем buffer_size и semantic_thresholds из чекпоинта
            if 'buffer_size' in state:
                self.buffer_size = state['buffer_size']
            if 'semantic_thresholds' in state:
                loaded = state['semantic_thresholds']
                if isinstance(loaded, (list, tuple)) and len(loaded) == 3:
                    self.semantic_thresholds = list(loaded)

            # Загружаем счётчики
            if 'step_count' in state:
                self.step_count = state['step_count']
            if 'activation_history' in state:
                self._activation_history = state['activation_history'].copy()
            if 'transition_history' in state:
                self.transition_history = deque(state['transition_history'], maxlen=self.buffer_size)
            else:
                self.transition_history = deque(maxlen=self.buffer_size)
            
            # 🔥 v21.0: Восстанавливаем _maintenance_counter
            if '_maintenance_counter' in state:
                self._maintenance_counter = state['_maintenance_counter']
            else:
                self._maintenance_counter = 0
            
            # Загружаем атрибуты Linker
            if 'linker_updates' in state:
                self.linker_updates = state['linker_updates']
            else:
                self.linker_updates = 0
                
            if 'linker_losses' in state:
                self.linker_losses = state['linker_losses'].copy()
            else:
                self.linker_losses = []
            
            if '_transition_similarities' in state:
                self._transition_similarities = deque(state['_transition_similarities'], maxlen=self.buffer_size)
            else:
                self._transition_similarities = deque(maxlen=self.buffer_size)
            
            if '_cache_dirty' in state:
                self._cache_dirty = state['_cache_dirty']
            else:
                self._cache_dirty = True
            
            # Загружаем параметры Linker
            if 'enable_linker' in state:
                self.enable_linker = state['enable_linker']
            if 'linker_lr' in state:
                self.linker_lr = state['linker_lr']
            if 'linker_weight_decay' in state:
                self.linker_weight_decay = state['linker_weight_decay']
            if 'linker_batch_size' in state:
                self.linker_batch_size = state['linker_batch_size']
            if 'linker_train_frequency' in state:
                self.linker_train_frequency = state['linker_train_frequency']
            
            # ===========================================================
            # 🔥 ЗАГРУЖАЕМ ПРОЕКТОР И ДЕКОДЕР
            # ===========================================================
            if '_embedding_projector' in state and state['_embedding_projector'] is not None:
                if not hasattr(self, '_embedding_projector'):
                    embed_dim = self.slot_dim // 4
                    self._embedding_projector = nn.Linear(self.slot_dim, embed_dim, bias=False).to(self.device)
                try:
                    self._embedding_projector.load_state_dict(state['_embedding_projector'])
                    logger.info(f"✅ _embedding_projector загружен")
                except Exception as e:
                    logger.warning(f"⚠ Ошибка загрузки _embedding_projector: {e}")
            
            if '_embedding_decoder' in state and state['_embedding_decoder'] is not None:
                if not hasattr(self, '_embedding_decoder'):
                    embed_dim = self.slot_dim // 4
                    self._embedding_decoder = nn.Linear(embed_dim, self.slot_dim, bias=False).to(self.device)
                try:
                    self._embedding_decoder.load_state_dict(state['_embedding_decoder'])
                    logger.info(f"✅ _embedding_decoder загружен")
                except Exception as e:
                    logger.warning(f"⚠ Ошибка загрузки _embedding_decoder: {e}")
        
        # ===========================================================
        # 🔥 ЗАГРУЗКА LINKER И ОПТИМИЗАТОРА
        # ===========================================================
        if self.enable_linker and 'linker_state' in state:
            try:
                # Загружаем веса Linker
                self._ensure_linker_initialized()
                
                linker_state = state['linker_state']
                for key in linker_state:
                    if isinstance(linker_state[key], torch.Tensor):
                        linker_state[key] = linker_state[key].to(self.device)
                
                # 🔥 ИСПРАВЛЕНИЕ: сначала device, потом веса
                self.linker = self.linker.to(self.device)
                self.linker.load_state_dict(linker_state, strict=False)
                self.linker.eval()
                
                # ===========================================================
                # 🔥 ИСПРАВЛЕНИЕ 2: Правильное восстановление оптимизатора
                # ===========================================================
                if 'linker_optimizer' in state:
                    try:
                        saved_opt = state['linker_optimizer']
                        
                        # Создаём оптимизатор с НОВЫМИ параметрами
                        self.linker_optimizer = torch.optim.AdamW(
                            self.linker.parameters(),
                            lr=self.linker_lr,
                            weight_decay=self.linker_weight_decay
                        )
                        
                        # Создаём scheduler (v14.9: CosineAnnealingWarmRestarts)
                        self.linker_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                            self.linker_optimizer,
                            T_0=200,
                            T_mult=2,
                            eta_min=1e-4
                        )
                        self._linker_sched_step = 0
                        
                        # Восстанавливаем param_groups
                        if 'param_groups' in saved_opt:
                            for group, saved_group in zip(self.linker_optimizer.param_groups, saved_opt['param_groups']):
                                group['lr'] = saved_group.get('lr', group['lr'])
                                group['weight_decay'] = saved_group.get('weight_decay', group['weight_decay'])
                        
                        # Восстанавливаем state по индексу параметров
                        if 'state' in saved_opt:
                            new_state = {}
                            param_list = list(self.linker.parameters())
                            
                            for idx, param in enumerate(param_list):
                                if idx in saved_opt['state']:
                                    param_state = {}
                                    for k, v in saved_opt['state'][idx].items():
                                        if isinstance(v, torch.Tensor):
                                            param_state[k] = v.to(self.device)
                                        else:
                                            param_state[k] = v
                                    new_state[param] = param_state
                            
                            # 🔥 ИСПРАВЛЕНИЕ 10: сохраняем defaultdict тип
                            from collections import defaultdict
                            opt_state = defaultdict(dict)
                            opt_state.update(new_state)
                            self.linker_optimizer.state = opt_state
                            logger.info(f"✅ Оптимизатор Linker восстановлен (idx-маппинг)")
                        
                        # Восстанавливаем scheduler
                        if 'linker_scheduler' in state and self.linker_scheduler is not None:
                            try:
                                self.linker_scheduler.load_state_dict(state['linker_scheduler'])
                                logger.info(f"✅ Scheduler Linker восстановлен")
                            except Exception as e:
                                logger.warning(f"⚠ Не удалось загрузить scheduler: {e}")
                        
                    except Exception as e:
                        logger.warning(f"⚠ Ошибка восстановления оптимизатора: {e}")
                        logger.info(f"🔄 Использую свежесозданный оптимизатор")
                
                logger.info(f"🧠 Linker веса загружены: обновлений={self.linker_updates}, "
                           f"история={len(self.transition_history)}")
                           
            except Exception as e:
                logger.warning(f"⚠ Ошибка загрузки linker: {e}")
                import traceback
                logger.debug(traceback.format_exc())
        
        # Проверка консистентности устройств
        self._ensure_device_consistency()
        
        # Обновляем кэш
        self._cache_dirty = True
        self._update_cache()
        
        # Логируем результат
        if self.slot_active.any():
            active_utility = self.slot_utility[self.slot_active]
            logger.info(f"📊 После загрузки: активных={self.slot_active.sum().item()}, "
                       f"avg_utility={active_utility.mean().item():.4f}, "
                       f"linker_updates={self.linker_updates}")
                   
    def _ensure_linker_initialized(self):
        """
        Гарантирует, что Neural Linker инициализирован
        """
        if not self.enable_linker:
            return
        
        if self.linker is None:
            logger.info("🧠 Linker инициализируется при загрузке...")
            linker_hidden = getattr(self, 'linker_hidden_dim', None) or (self.slot_dim // 2)
            
            self.linker = NeuralLinker(self.slot_dim, self.num_slots, hidden_dim=linker_hidden)
            self.linker = self.linker.to(self.device)
            
            self.linker_optimizer = torch.optim.AdamW(
                self.linker.parameters(), 
                lr=self.linker_lr, 
                weight_decay=self.linker_weight_decay
            )
            self.linker.eval()
            logger.info(f"   ✅ Linker создан: {self.slot_dim} → {linker_hidden} → {self.num_slots}")
        
        if not hasattr(self, 'linker_updates'):
            self.linker_updates = 0
        if not hasattr(self, 'linker_losses'):
            self.linker_losses = []
        if not hasattr(self, 'transition_history'):
            self.transition_history = deque(maxlen=getattr(self, 'buffer_size', 2000))

    def get_slot_count(self):
        return self.num_slots

    def resize_slots(self, new_num_slots):
        if new_num_slots == self.num_slots:
            return
        logger.info(f"📏 Изменение размера центроидной памяти: {self.num_slots} → {new_num_slots}")

    def check_device_consistency(self):
        """🩺 Проверяет, все ли тензоры на одном устройстве"""
        devices = {
            'centroids': self.centroids.device,
            'transition_matrix': self.transition_matrix.device,
            'slot_utility': self.slot_utility.device,
            'slot_hit_count': self.slot_hit_count.device,
            'slot_active': self.slot_active.device,
            'momentum': self.momentum.device,
        }
        
        main_device = self.centroids.device
        all_ok = True
        
        for name, dev in devices.items():
            if dev != main_device:
                logger.warning(f"⚠ Device mismatch: {name} on {dev}, main on {main_device}")
                all_ok = False
        
        if all_ok:
            logger.info(f"✅ Все тензоры памяти на {main_device}")
        
        return all_ok

    def validate_cache_shape(self):
        """
        🔧  Валидирует и исправляет форму кэша если нужно
        """
        expected_dim = self.slot_dim
        
        if not hasattr(self, '_cached_active_centroids') or self._cached_active_centroids is None:
            self._cached_active_centroids = torch.zeros(0, expected_dim, device=self.device)
            self._cache_dirty = True
        elif self._cached_active_centroids.dim() != 2 or self._cached_active_centroids.shape[1] != expected_dim:
            logger.warning(f"⚠ Неправильная форма кэша: {self._cached_active_centroids.shape}, ожидалось [*, {expected_dim}]")
            self._cached_active_centroids = torch.zeros(0, expected_dim, device=self.device)
            self._cache_dirty = True
        
        if not hasattr(self, '_cached_active_indices') or self._cached_active_indices is None:
            self._cached_active_indices = torch.zeros(0, dtype=torch.long, device=self.device)
            self._cache_dirty = True
        
        if self._cache_dirty:
            self._update_cache()
        
        # 🔧  кэш валиден, если не грязный
        return not self._cache_dirty
        
    def reset_linker_optimizer(self, device=None):
        """Пересоздаёт оптимизатор linker'а на правильном устройстве"""
        if not self.enable_linker or self.linker is None:
            return
        
        if device is None:
            device = self.centroids.device
        
        # 🔥 ВАЖНО: сначала перемещаем linker на правильное устройство
        if self.linker is not None:
            linker_device = next(self.linker.parameters()).device
            if linker_device != device:
                logger.info(f"🔄 Перемещаю linker с {linker_device} на {device}")
                self.linker = self.linker.to(device)
        
        logger.info(f"🔄 Создание оптимизатора linker'а на {device}")
        
        # Сохраняем старые параметры если были
        old_lr = self.linker_lr
        old_wd = self.linker_weight_decay
        
        if self.linker_optimizer is not None:
            # Пробуем сохранить learning rate из старого оптимизатора
            for group in self.linker_optimizer.param_groups:
                old_lr = group.get('lr', old_lr)
                old_wd = group.get('weight_decay', old_wd)
                break
        
        # Создаём новый оптимизатор
        self.linker_optimizer = torch.optim.AdamW(
            self.linker.parameters(),
            lr=old_lr,
            weight_decay=old_wd
        )
        
        logger.info(f"✅ Оптимизатор linker'а создан на {device} (lr={old_lr}, wd={old_wd})")