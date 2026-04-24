# -*- coding: utf-8 -*-
# consolidation_bridge.py — Мост между Hebb-слоями (L1) и Центроидной памятью (L3)
# v1.1 — Двусторонний обмен: Hebb → Centroid (promotion) и Centroid → Hebb (top-down)
# 🔥 v1.1: снижен min_age для promotion (500→100), снижен stability_window (20→10)
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
from typing import Dict, List, Optional, Tuple
from collections import deque

logger = logging.getLogger(__name__)


# ===================================================================
# GRADIENT SCALER — безопасное масштабирование градиентов на стыках
# ===================================================================
class _BridgeGradientScaler(torch.autograd.Function):
    """Масштабирует градиенты при backward — предотвращает взрыв на стыках модулей"""
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


# ===================================================================
# CONSOLIDATION BRIDGE
# ===================================================================
class ConsolidationBridge(nn.Module):
    """
    🌉 Мост L1 (Hebb) ↔ L3 (Centroid)

    Двусторонний обмен:
      ▲ Promotion: стабильные Hebb-паттерны продвигаются в Centroid память
      ▼ Top-down:  центроиды транслируют "приоритеты" обратно в Hebb-слои

    Каждый модуль остаётся самостоятельным — мост только читает/пишет
    через их публичные API, не ломая инкапсуляцию.
    """

    def __init__(
        self,
        hebb_dim: int,
        centroid_dim: int,
        num_hebb_layers: int = 12,
        promotion_interval: int = 200,
        promotion_stability_threshold: float = 0.6,
        # 🔥 v14.2: Снижен с 0.15→0.05 — при boost 0.02 слоты никогда не
        # достигали 0.15. С новым boost 0.10, слот с 3 hits = 0.15, но
        # ранние слоты (1-2 hits) с utility 0.05-0.10 тоже заслуживают promotion.
        promotion_utility_threshold: float = 0.05,
        top_down_strength: float = 0.05,
        bridge_lr: float = 0.01,
        # 🔥 v15.0: ANTI-TSUNAMI — лимит продвижений за один вызов.
        # Без этого: все слоты копят историю синхронно (window=5), на 5-м
        # вызове bridge 3000+ слотов одновременно становятся stable →
        # 3204 promoted за 1 шаг → Centroid «чёрная дыра» (все сливаются
        # в 33 слота через semantic_merge). Теперь: max 50 за вызов,
        # выбирая слоты с наивысшей utility → плавное заполнение.
        max_promotions_per_step: int = 100,  # 🔥 v16.0: 50→100 — при 6.8% заполненности нужно быстрее расти
    ):
        super().__init__()
        self.hebb_dim = hebb_dim
        self.centroid_dim = centroid_dim
        self.num_hebb_layers = num_hebb_layers
        self.promotion_interval = promotion_interval
        self.promotion_stability_threshold = promotion_stability_threshold
        self.promotion_utility_threshold = promotion_utility_threshold
        self.top_down_strength = top_down_strength
        self.bridge_lr = bridge_lr
        self.max_promotions_per_step = max_promotions_per_step

        # ── Проекторы для перевода между размерностями ──
        # Hebb → Centroid space (для promotion)
        self.hebb_to_centroid_proj = nn.Sequential(
            nn.Linear(hebb_dim, centroid_dim, bias=False),
            nn.LayerNorm(centroid_dim),
        )
        nn.init.orthogonal_(self.hebb_to_centroid_proj[0].weight)

        # Centroid → Hebb space (для top-down)
        self.centroid_to_hebb_proj = nn.Sequential(
            nn.Linear(centroid_dim, hebb_dim, bias=False),
            nn.LayerNorm(hebb_dim),
        )
        nn.init.orthogonal_(self.centroid_to_hebb_proj[0].weight)

        # ── Гейт для top-down влияния (сколько центроид влияет на Hebb) ──
        self.top_down_gate = nn.Sequential(
            nn.Linear(hebb_dim + centroid_dim, hebb_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.top_down_gate[0].weight)
        if self.top_down_gate[0].bias is not None:
            # Начинаем с закрытого гейта (bias → 0 = sigmoid(0) = 0.5 → clamp)
            nn.init.zeros_(self.top_down_gate[0].bias)

        # ── Счётчики и статистика ──
        self.register_buffer("step_counter", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_promotions", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_top_down_signals", torch.tensor(0, dtype=torch.long))

        # История стабильности паттернов (для принятия решения о promotion)
        self._pattern_stability_history: Dict[int, deque] = {}
        # 🔥 v14.2: снижен window с 10→5 — раньше первый промоушн требовал
        # 2000 вызовов bridge (10 × 200 interval), но bridge работал только
        # в training (400 шагов = 0 промоушнов). С eval-mode bridge и
        # window=5, первый промоушн через 500 вызовов (~8 мин автономной работы).
        # 🔥 v16.0: СНИЖЕНЫ пороги для быстрого заполнения Centroid
        # ПРОБЛЕМА v15.0: low_stability=3251/5014 (65%!), too_young=1754 (35%)
        # НИ ОДНОГО promotion за первые 500 шагов! Centroid = 6.8%.
        # Причина: _stability_window=5 + cv<=0.1 — слишком строго.
        # Паттерны в Hebb НЕ изменяются (consolidation_lr=0.05, раз в 50 шагов)
        # → нормы флуктуируют из-за шума + Oja update → cv всегда > 0.1.
        # РЕШЕНИЕ: window=3 (быстрее), cv<=0.2 (мягче), age>=50 (быстрее).
        self._stability_window = 3

        # Кэш top-down сигналов
        self.register_buffer("_cached_top_down", torch.zeros(1, hebb_dim))
        # 🔥 ИСПРАВЛЕНО v1.2: убран дублированный Python bool _top_down_valid
        # Раньше было ДВА состояния: _top_down_valid (bool) + _top_down_valid_flag (buffer)
        # Они могли рассинхронизироваться. Теперь только buffer.
        self.register_buffer("_top_down_valid_flag", torch.tensor(False))

        # Статистика для reward_composer
        # 🔥 ИСПРАВЛЕНО: эти тоже должны быть persistent buffers
        self.register_buffer("_last_promotion_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_last_alignment_score", torch.tensor(0.0))

        logger.info(
            f"🌉 ConsolidationBridge v1.0: "
            f"hebb_dim={hebb_dim}, centroid_dim={centroid_dim}, "
            f"layers={num_hebb_layers}, "
            f"promote_every={promotion_interval}, "
            f"top_down={top_down_strength}"
        )

    # ================================================================
    # PROMOTION: Hebb → Centroid
    # ================================================================
    @torch.no_grad()
    def promote_stable_patterns(
        self,
        hebb_layers: nn.ModuleList,
        centroid_memory,
    ) -> Dict:
        """
        Продвигает стабильные Hebb-паттерны в Centroid память.
        🔥 v2.0: ВЕКТОРИЗОВАННАЯ версия — убран Python for-loop по слотам.
        Раньше: 409 слотов × 12 слоёв = ~5000 Python итераций (GIL-блокировка).
        Теперь: тензорные маски + batch projection.

        Критерии promotion:
          1. Слот ACTIVE (не CANDIDATE)
          2. utility >= threshold (полезный)
          3. Стабильность (паттерн не менялся > N консолидаций)
          4. Возраст > min_age (не слишком молодой)
        """
        self.step_counter.add_(1)
        step = self.step_counter.item()

        if step % self.promotion_interval != 0:
            return {"promoted": 0, "candidates": 0, "reason": "not_yet"}

        promoted = 0
        total_candidates = 0
        reasons = {"low_utility": 0, "low_stability": 0, "too_young": 0, "success": 0}

        # 🔥 v15.0: Собираем ВСЕХ стабильных кандидатов со всех слоёв,
        # сортируем по utility, продвигаем только top-K (anti-tsunami).
        # Раньше: слой за слоем без лимита → 3000+ за шаг.
        all_candidates = []  # [(utility, layer_idx, slot_idx)]

        for layer_idx, hebb_layer in enumerate(hebb_layers):
            if hebb_layer is None:
                continue

            n_init = int(hebb_layer.initialized_slots.item())
            if n_init == 0:
                continue

            # ── 1. ВЕКТОРИЗОВАННЫЙ ФИЛЬТР ──
            status = hebb_layer.slot_status[:n_init]
            utility = hebb_layer.slot_utility[:n_init]
            age = hebb_layer.slot_age[:n_init]

            active_mask = (status == hebb_layer.SLOT_ACTIVE)

            # 🔥 v15.0: total_candidates = ВСЕ active (включая молодых)
            # Раньше: считали только age_eligible → reasons sum > candidates
            total_candidates += int(active_mask.sum().item())
            reasons["low_utility"] += int((active_mask & (utility < self.promotion_utility_threshold)).sum().item())
            reasons["too_young"] += int((active_mask & (age < 50)).sum().item())  # 🔥 v16.0: 100→50

            eligible = (
                active_mask
                & (utility >= self.promotion_utility_threshold)
                & (age >= 50)  # 🔥 v16.0: снижен с 100→50 — 35% отклонялись по too_young!
            )

            if not eligible.any():
                continue

            eligible_idx = eligible.nonzero(as_tuple=True)[0]  # [k]

            # ── 2. Стабильность: batch norm-history ──
            patterns = hebb_layer.patterns[eligible_idx]       # [k, D]
            norms = patterns.norm(dim=-1)                      # [k]

            stable_flags = []
            for local_i, slot_idx in enumerate(eligible_idx.tolist()):
                key = (layer_idx, slot_idx)
                # 🔥 v16.0: РАССИНХРОНИЗАЦИЯ — +1 к window с вероятностью 30%
                effective_window = self._stability_window
                if hash(key) % 10 < 3:  # 30% слотов требуют на 1 больше
                    effective_window += 1
                hist = self._pattern_stability_history.setdefault(key, deque(maxlen=max(self._stability_window + 1, effective_window + 1)))
                hist.append(norms[local_i].item())
                if len(hist) < effective_window:
                    stable_flags.append(False)
                    continue
                hist_t = torch.tensor(list(hist))
                cv = hist_t.std() / (hist_t.mean().abs() + 1e-8)
                # 🔥 v16.0: CV порог с 0.1→0.2 — при noise+Oja update нормы
                # флуктуируют на 10-20%, cv=0.15-0.25 — при 0.1 ВСЕ unstable!
                stable_flags.append(cv.item() <= 0.2)

            stable_mask = torch.tensor(stable_flags, dtype=torch.bool)
            reasons["low_stability"] += int((~torch.tensor(stable_flags)).sum().item())

            if not stable_mask.any():
                continue

            final_idx = eligible_idx[stable_mask]
            final_utils = utility[final_idx]

            # Собираем кандидатов для глобального ранжирования
            for local_i, slot_idx in enumerate(final_idx.tolist()):
                all_candidates.append((final_utils[local_i].item(), layer_idx, slot_idx))

        # 🔥 v15.0: ANTI-TSUNAMI — сортируем по utility (descending),
        # берём только top max_promotions_per_step.
        # Раньше: все 3000+ стабильных слотов продвигались за 1 шаг
        # → Centroid «чёрная дыра» (3204 promoted → 33 слота через merge).
        # Теперь: только 50 лучших за шаг → Centroid успевает адаптироваться.
        if len(all_candidates) > self.max_promotions_per_step:
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            skipped = len(all_candidates) - self.max_promotions_per_step
            all_candidates = all_candidates[:self.max_promotions_per_step]
            reasons["rate_limited"] = skipped
            logger.debug(f"🌊 Anti-tsunami: {skipped} кандидатов отложено (lim={self.max_promotions_per_step})")

        # ── 3. BATCH-ПРОЕКЦИЯ и вставка ──
        for util_val, layer_idx, slot_idx in all_candidates:
            hebb_layer = hebb_layers[layer_idx]
            try:
                pattern = hebb_layer.patterns[slot_idx].detach().unsqueeze(0)  # [1, D]
                proj = self.hebb_to_centroid_proj(pattern)  # [1, C]
                proj = F.normalize(proj.squeeze(0), dim=-1)  # [C]

                link_str = hebb_layer.transition_matrix[slot_idx].sum().item()
                delta = (util_val * 0.7 + min(link_str * 0.1, 0.3))
                delta = min(delta, 1.0)

                thought_id = hash((layer_idx, slot_idx, step)) % (2**31)
                result = centroid_memory.update_slot_centroid(
                    thought_vector=proj,
                    thought_id=thought_id,
                    thought_delta=delta,
                )
                if result.get("action") in ("new_slot", "semantic_merge", "replace_weakest"):
                    promoted += 1
                    reasons["success"] += 1
            except Exception as e:
                logger.debug(f"⚠ Promotion error (layer={layer_idx}, slot={slot_idx}): {e}")

        self.total_promotions.add_(promoted)
        self._last_promotion_count.fill_(promoted)

        # 🔥 v20.1: debug — не спамим PROMOTION при каждом вызове
        if promoted > 0 or total_candidates > 0:
            logger.debug(
                f"🌉 PROMOTION: {promoted}/{total_candidates} паттернов продвинуто в Centroid "
                f"(reasons: {reasons})"
            )

        return {
            "promoted": promoted,
            "candidates": total_candidates,
            "reasons": reasons,
        }

    # ================================================================
    # TOP-DOWN: Centroid → Hebb
    # ================================================================
    @torch.no_grad()
    def compute_top_down_signal(
        self,
        centroid_memory,
        hebb_query: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Вычисляет top-down сигнал от Centroid памяти для Hebb-слоёв.

        Центроиды «подсказывают» Hebb-слоям, какие направления важны
        в семантическом пространстве.

        Args:
            centroid_memory: объект CentroidMemoryManager
            hebb_query: текущий запрос из Hebb-слоёв [batch, hebb_dim] или None

        Returns:
            top_down_signal: [batch, hebb_dim] — сигнал для Hebb-слоёв
        """
        device = self.centroid_to_hebb_proj[0].weight.device

        # Запрашиваем контекст из Centroid
        if hebb_query is not None:
            query_vec = hebb_query.detach()
            if query_vec.dim() == 1:
                query_vec = query_vec.unsqueeze(0)

            # Проецируем запрос в пространство центроидов
            query_proj = self.hebb_to_centroid_proj(query_vec)
            query_proj = F.normalize(query_proj, dim=-1, eps=1e-8)

            try:
                centroid_context, _ = centroid_memory.query(query_proj)
            except Exception:
                centroid_context = None

            if centroid_context is not None and centroid_context.numel() > 0:
                centroid_context = centroid_context.to(device)
                centroid_context = torch.nan_to_num(
                    centroid_context, nan=0.0, posinf=1.0, neginf=-1.0
                )
                
                # 🔥 ИСПРАВЛЕНО: query() возвращает 1D [slot_dim], но gate/proj ожидают 2D
                # Приводим к размерности batch: [slot_dim] → [batch, slot_dim]
                if centroid_context.dim() == 1:
                    centroid_context = centroid_context.unsqueeze(0).expand(query_vec.shape[0], -1)

                # Проецируем обратно в Hebb пространство
                hebb_signal = self.centroid_to_hebb_proj(centroid_context)
                hebb_signal = torch.nan_to_num(
                    hebb_signal, nan=0.0, posinf=1.0, neginf=-1.0
                )
                hebb_signal = F.normalize(hebb_signal, dim=-1, eps=1e-8)

                # Гейтирование: объединяем запрос и сигнал центроида
                gate_input = torch.cat([query_vec, centroid_context], dim=-1)
                gate = self.top_down_gate(gate_input)
                gate = torch.clamp(gate, 0.0, self.top_down_strength * 2)

                top_down = hebb_signal * gate * self.top_down_strength

                # Сохраняем в кэш
                self._cached_top_down = top_down.mean(dim=0, keepdim=True).detach()
                # 🔥 v1.2: только buffer, нет Python bool
                self._top_down_valid_flag.fill_(True)
                self.total_top_down_signals.add_(1)

                return top_down

        # Если нет запроса — возвращаем кэшированный сигнал или ноль
        if self._top_down_valid_flag.item():
            batch_size = hebb_query.shape[0] if hebb_query is not None else 1
            return self._cached_top_down.expand(batch_size, -1)

        return torch.zeros(
            hebb_query.shape[0] if hebb_query is not None else 1,
            self.hebb_dim,
            device=device,
        )

    # ================================================================
    # ALIGNMENT QUALITY (для RewardComposer)
    # ================================================================
    @torch.no_grad()
    def compute_alignment_quality(
        self,
        hebb_layers: nn.ModuleList,
        centroid_memory,
    ) -> float:
        """
        Измеряет качество alignment между Hebb и Centroid представлениями.

        Возвращает float 0..1 — чем выше, тем лучше согласованы уровни.
        """
        if not hasattr(centroid_memory, "centroids"):
            return 0.0

        device = centroid_memory.centroids.device
        n_active = int(centroid_memory.slot_active.sum().item()) if hasattr(centroid_memory, 'slot_active') else 0

        if n_active == 0:
            return 0.0

        # Собираем активные Hebb-паттерны (только последний слой для скорости)
        if hebb_layers is None or len(hebb_layers) == 0:
            return 0.0

        last_layer = hebb_layers[-1]
        n_init = int(last_layer.initialized_slots.item())
        if n_init == 0:
            return 0.0

        active_mask = last_layer.slot_status[:n_init] == last_layer.SLOT_ACTIVE
        if not active_mask.any():
            return 0.0

        hebb_patterns = last_layer.patterns[:n_init][active_mask]
        hebb_proj = self.hebb_to_centroid_proj(hebb_patterns)
        hebb_proj = F.normalize(hebb_proj, dim=-1, eps=1e-8)

        # Активные центроиды
        active_centroids = centroid_memory.centroids[centroid_memory.slot_active][:n_init]
        active_centroids = F.normalize(active_centroids, dim=-1, eps=1e-8)

        # Косинусное сходство матриц
        n_compare = min(hebb_proj.shape[0], active_centroids.shape[0], 32)
        if n_compare == 0:
            return 0.0

        sim_matrix = torch.mm(hebb_proj[:n_compare], active_centroids[:n_compare].T)
        # Берём максимальное сходство для каждого Hebb-паттерна
        max_sim = sim_matrix.max(dim=1).values.mean().item()

        # Clamp и сохраняем
        score = max(0.0, min(1.0, max_sim))
        self._last_alignment_score.fill_(score)

        return score

    # ================================================================
    # GRADIENT-FRIENDLY BRIDGE LOSS (для тренировки проекторов)
    # ================================================================
    def compute_bridge_loss(
        self,
        hebb_layers: nn.ModuleList,
        centroid_memory,
    ) -> torch.Tensor:
        """
        Loss для обучения проекторов моста.

        Два компонента:
          1. Reconstruction: Hebb → Centroid → Hebb (должны восстанавливаться)
          2. Diversity: проекции разных паттернов должны быть различимы
        """
        if hebb_layers is None or len(hebb_layers) == 0:
            return torch.tensor(0.0, device=self.hebb_to_centroid_proj[0].weight.device)

        last_layer = hebb_layers[-1]
        n_init = int(last_layer.initialized_slots.item())
        if n_init < 2:
            return torch.tensor(0.0, device=last_layer.patterns.device)

        active_mask = last_layer.slot_status[:n_init] == last_layer.SLOT_ACTIVE
        if not active_mask.any():
            return torch.tensor(0.0, device=last_layer.patterns.device)

        # Берём до 16 активных паттернов (для скорости)
        active_patterns = last_layer.patterns[:n_init][active_mask][:16]
        if active_patterns.shape[0] < 2:
            return torch.tensor(0.0, device=active_patterns.device)

        active_patterns = active_patterns.detach()  # не тянем градиенты из Hebb

        # 1. Reconstruction loss: round-trip должен сохранять информацию
        projected = self.hebb_to_centroid_proj(active_patterns)
        reconstructed = self.centroid_to_hebb_proj(projected)

        recon_loss = F.mse_loss(
            F.normalize(active_patterns, dim=-1, eps=1e-8),
            F.normalize(reconstructed, dim=-1, eps=1e-8),
        )

        # 2. Diversity loss: проекции должны быть различимы (анти-коллапс)
        proj_norm = F.normalize(projected, dim=-1, eps=1e-8)
        sim_matrix = torch.mm(proj_norm, proj_norm.T)
        n = sim_matrix.shape[0]
        # Штраф за сходство (кроме диагонали)
        mask = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
        diversity_loss = (sim_matrix[mask] ** 2).mean()

        total_loss = recon_loss * 0.5 + diversity_loss * 0.01

        # Защита
        if not torch.isfinite(total_loss):
            return torch.tensor(0.0, device=active_patterns.device)

        return total_loss

    # ================================================================
    # FULL TICK (вызывать раз в N шагов)
    # ================================================================
    def tick(
        self,
        hebb_layers: nn.ModuleList,
        centroid_memory,
        hebb_query: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = True,
    ) -> Dict:
        """
        Полный цикл моста: promotion + top-down + alignment.
        
        🔥 v10.0: добавлен gradient checkpointing для экономии VRAM.
        Bridge связывает L1 (Hebb) и L3 (Centroids), и если градиенты
        текут через мост сквозь слои трансформера, это требует хранения
        огромного графа вычислений. Gradient checkpointing позволяет
        не хранить промежуточные активации, а перевычислять их при backward.

        Returns:
            Словарь с результатами и статистикой
        """
        result = {}

        # 1. Promotion (каждые promotion_interval шагов)
        # 🔥 ПАТЧ 6: gradient_checkpointing не нужен: promote_stable_patterns
        # использует @torch.no_grad() и не хранит activations — checkpoint только
        # добавляет overhead без пользы (сохраняет промежуточные активации для
        # backward, но backward здесь НИКОГДА не вызывается).
        promo_result = self.promote_stable_patterns(hebb_layers, centroid_memory)
        result["promotion"] = promo_result

        # 2. Top-down signal (каждый вызов)
        top_down = self.compute_top_down_signal(centroid_memory, hebb_query)
        result["top_down_signal"] = top_down

        # 3. Alignment quality (для reward)
        alignment = self.compute_alignment_quality(hebb_layers, centroid_memory)
        result["alignment_quality"] = alignment

        return result

    # ================================================================
    # СЕРИАЛИЗАЦИЯ
    # ================================================================
    def get_bridge_state(self) -> Dict:
        """Состояние моста для сохранения"""
        return {
            "step_counter": self.step_counter.cpu().clone(),
            "total_promotions": self.total_promotions.cpu().clone(),
            "total_top_down_signals": self.total_top_down_signals.cpu().clone(),
            "_cached_top_down": self._cached_top_down.cpu().clone(),
            "_top_down_valid": self._top_down_valid_flag.item(),
            "_last_alignment_score": self._last_alignment_score.item(),
            "_last_promotion_count": self._last_promotion_count.item(),
        }

    def set_bridge_state(self, state: Dict, device: torch.device):
        """Восстановление состояния моста"""
        if "step_counter" in state:
            self.step_counter.data.copy_(state["step_counter"].to(device))
        if "total_promotions" in state:
            self.total_promotions.data.copy_(state["total_promotions"].to(device))
        if "total_top_down_signals" in state:
            self.total_top_down_signals.data.copy_(state["total_top_down_signals"].to(device))
        if "_cached_top_down" in state:
            self._cached_top_down.data.copy_(state["_cached_top_down"].to(device))
        if "_top_down_valid" in state:
            self._top_down_valid_flag.fill_(bool(state["_top_down_valid"]))
        if "_last_alignment_score" in state:
            val = state["_last_alignment_score"]
            self._last_alignment_score.fill_(float(val) if not isinstance(val, torch.Tensor) else val.item())
        if "_last_promotion_count" in state:
            val = state["_last_promotion_count"]
            self._last_promotion_count.fill_(int(val) if not isinstance(val, torch.Tensor) else val.item())

        logger.info(f"🌉 ConsolidationBridge состояние восстановлено: step={self.step_counter.item()}")
