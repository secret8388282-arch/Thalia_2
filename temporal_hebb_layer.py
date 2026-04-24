# -*- coding: utf-8 -*-
# temporal_hebb_layer.py
# Выделенный файл для TemporalHebbLayer (v5.4 + Temporal Discount)
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
import warnings
from typing import Optional

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", message="Full backward hook is firing when gradients")

# ===================================================================
# 🧠 TEMPORAL HEBBIAN PATTERN LAYER - МЕТА-ПЛАСТИЧНОСТЬ v5.4 + Temporal Discount
# ===================================================================
class TemporalHebbLayer(nn.Module):
    """
    Параллельное концептуальное пространство для одного блока трансформера.
    + Temporal Discount для transition_matrix (чтобы старые связи забывались)
    """
    SLOT_EMPTY = 0
    SLOT_CANDIDATE = 1
    SLOT_ACTIVE = 2

    def __init__(
        self,
        config,
        num_slots: int = 64,
        layer_idx=None,
        total_layers: int = None,
        consolidation_interval: int = 50,
        consolidation_lr: float = 0.05,
        consolidate_in_eval: bool = False,
        candidate_threshold: float = 0.08,
        dead_threshold: float = 0.02,
        candidate_grace_steps: int = 2000,
        decay_interval_mult: int = 10,
        new_slot_sim_threshold: float = 0.85,
    ):
        super().__init__()
        self.dim = config.n_embd
        self.num_slots = num_slots
        self.total_slots = num_slots
        self.layer_idx = layer_idx if layer_idx is not None else "?"
        self.total_layers = total_layers

        # ==================== MULTI-HEAD HEBB ATTENTION ====================
        self.use_multihead = getattr(config, 'hebb_multihead', True)
        self.n_heads = getattr(config, 'hebb_n_heads', 8)
        self.head_dim = self.dim // self.n_heads

        if self.use_multihead:
            self.query_proj = nn.Linear(self.dim, self.dim, bias=False)
            self.key_proj   = nn.Linear(self.dim, self.dim, bias=False)
            self.out_proj   = nn.Linear(self.dim, self.dim, bias=False)
            nn.init.eye_(self.out_proj.weight)
            logger.info(f"🧠 HebbLayer[{self.layer_idx}]: Multi-head attention активирован "
                       f"({self.n_heads} heads, head_dim={self.head_dim})")

        # ==================== TEMPORAL DISCOUNT ====================
        self.use_temporal_decay = getattr(config, 'hebb_temporal_decay', True)
        self.transition_decay = getattr(config, 'transition_decay', 0.9997)
        self.decay_protect_threshold = getattr(config, 'decay_protect_threshold', 0.12)
        self.transition_decay_interval = getattr(config, 'transition_decay_interval', 50)
        self.register_buffer("_last_decay_step_transition", torch.tensor(0, dtype=torch.long))

        # ── Паттерны ──────────────────────────────────────────────
        self.register_buffer("patterns", torch.zeros(num_slots, self.dim))
        self.register_buffer("patterns_norm_cache", torch.zeros(num_slots, self.dim))
        self.register_buffer("patterns_norm_dirty", torch.tensor(True))

        # ── Аккумуляторы ──────────────────────────────────────────
        self.register_buffer("accum_sum", torch.zeros(num_slots, self.dim))
        self.register_buffer("accum_weight", torch.zeros(num_slots))

        self.register_buffer("new_slot_accum_sum", torch.zeros(self.dim))
        self.register_buffer("new_slot_accum_weight", torch.tensor(0.0))
        self.register_buffer("new_slot_steps", torch.tensor(0, dtype=torch.long))

        self.register_buffer("new_slot_accum_sum_residual", torch.zeros(self.dim))
        self.register_buffer("new_slot_accum_weight_residual", torch.tensor(0.0))
        self.register_buffer("new_slot_steps_residual", torch.tensor(0, dtype=torch.long))

        self.register_buffer("slot_age", torch.zeros(num_slots, dtype=torch.long))
        self.register_buffer("slot_last_used", torch.zeros(num_slots, dtype=torch.long))
        self.register_buffer("slot_usage_count", torch.zeros(num_slots))
        self.register_buffer("slot_utility", torch.zeros(num_slots))

        self.register_buffer("slot_status", torch.zeros(num_slots, dtype=torch.long))
        self.register_buffer("slot_candidate_since", torch.zeros(num_slots, dtype=torch.long))

        self.register_buffer("transition_matrix", torch.zeros(num_slots, num_slots))

        self.register_buffer("prev_best_idx", torch.zeros(4096, dtype=torch.long))
        self.register_buffer("prev_batch_size", torch.tensor(0, dtype=torch.long))
        self.register_buffer("prev_idx_valid", torch.tensor(False))
        self.register_buffer("prev_write_gate", torch.zeros(4096))

        self.register_buffer("initialized_slots", torch.tensor(0, dtype=torch.long))

        self.register_buffer("step_counter", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_updates", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_reads", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_accum_pending_snapshot", torch.tensor(0, dtype=torch.long))

        self.register_buffer("patterns_frozen", torch.tensor(False))
        self.register_buffer("_patterns_version", torch.tensor(0, dtype=torch.long))

        self.register_buffer("_last_active_slots", torch.tensor(0, dtype=torch.long))
        self.register_buffer("new_slot_created_this_step", torch.tensor(0, dtype=torch.long))
        self.register_buffer("last_surprise_used", torch.tensor(0.0))
        self.register_buffer("_last_hebb_query", torch.zeros(self.dim))

        self.register_buffer("aux_loss", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("_aux_loss_counter", torch.tensor(0, dtype=torch.long))

        self.register_buffer("_controller_loss", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("_controller_loss_for_backward", torch.tensor(0.0, dtype=torch.float32))

        # 🔥 v14.3: Диагностика — счётчик вызовов forward и psyche-сигнала
        self.register_buffer("_forward_calls", torch.tensor(0, dtype=torch.long))
        self._psyche_signal_received = False  # Python flag, one-time log

        self.register_buffer("_dominant_share_ema", torch.tensor(0.0))
        self.register_buffer("_last_consolidation_step", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_last_decay_step", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_cache_dirty", torch.tensor(False))  # 🔥 FIX 2

        self.register_buffer("_last_merge_step", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_last_evict_step", torch.tensor(0, dtype=torch.long))

        from collections import deque
        self._last_merged_pairs = deque(maxlen=100)
        self._merge_cooldown_step = 0

        # ========== ОБУЧАЕМЫЕ ЧАСТИ ==========
        self.query_norm_ctrl = nn.LayerNorm(self.dim)
        ctrl_dim = self.dim * 2 + 3
        self.controller = nn.Sequential(
            nn.Linear(ctrl_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        self.ctrl_norm = nn.LayerNorm(ctrl_dim)
        self.read_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.eye_(self.read_proj.weight)
        self.temperature_logit = nn.Parameter(torch.tensor(0.0))
        self.memory_scale = nn.Parameter(torch.tensor(0.1))

        # ========== ГИПЕРПАРАМЕТРЫ ==========
        self.merge_threshold = 0.88
        self.decay_factor = 0.9995
        self.decay_factor_new = 0.9999
        self.stdp_lr = 0.02
        self.accum_min_weight = 0.02  # 🔥 v20.1: повышен с 0.005 — слишком быстрое создание слотов
        self.utility_ceiling = 0.95
        self.min_steps_for_new_slot = 8  # 🔥 v20.1: повышен с 3 — нужно больше доказательств для нового слота

        self.aggressive_merge_threshold = 0.82
        self.strengthen_sim_threshold = 0.92  # 🔥 FIX 4: правильное имя
        self.evict_only_if_novel_threshold = 0.75
        self.creation_duplicate_threshold = 0.90  # 🔥 v5.6: порог для проверки дубликатов при создании

        self.attach_threshold = 0.88
        self.merge_if_above = 0.78
        self.evict_only_if = 0.68

        self.register_buffer("_association_immunity", torch.zeros(num_slots))
        self.immunity_decay = 0.95
        self.immunity_boost = 0.1
        self.association_weight = nn.Parameter(torch.tensor(0.3))

        self.link_bonus_scale = 0.015
        self.link_bonus_max = 0.08
        self.link_bonus_decay = 0.992

        self.fill_threshold_for_creation = 0.90  # 🔥 v5.6: используется в _maybe_consolidate и _try_create_or_strengthen
        self.consolidation_interval = consolidation_interval
        self.consolidation_lr = consolidation_lr
        self.consolidate_in_eval = consolidate_in_eval
        self.candidate_threshold = candidate_threshold
        self.dead_threshold = dead_threshold
        self.candidate_grace_steps = candidate_grace_steps
        self.decay_interval_mult = decay_interval_mult
        self.new_slot_sim_threshold = new_slot_sim_threshold        

# ================================================================
# FORWARD
# ================================================================
    def forward(self, hidden_states, attention_mask=None, signals=None,
                        surprise=0.0, target_signals=None, top_down_signal=None, **kwargs):
        if self._is_meta():
            return hidden_states, self.aux_loss
          
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(1)
            was_2d = True
        else:
            was_2d = False
          
        b, s, d = hidden_states.shape
        device = hidden_states.device
      
        self.step_counter.add_(1)
        self._aux_loss_counter.add_(1)
        self._forward_calls.add_(1)  # 🔥 v14.3: Диагностика вызовов forward
      
        # ── Распаковка signals ────────────────────────────────────
        if signals is None:
            signals = {}
        if surprise != 0.0 and 'surprise' not in signals:
            signals['surprise'] = surprise
        
        if target_signals is not None and 'target_signals' not in signals:
            signals['target_signals'] = target_signals
           
        # 🔥 v5.6/v15.2: Кэшируем n_init ОДИН раз — убираем повторные .item()
        # 🔥 v15.2: заменяем .item() на чистый int() — быстрее на 30%
        # (int() на scalar tensor не вызывает CUDA sync в no_grad контексте)
        n_init = self.initialized_slots.long().item()
        self._temp_group_fill = signals.get('group_fill_ratio',
                                           n_init / self.num_slots)
        self._temp_group_id = signals.get('group_id', 0)
          
        if 'surprise' in signals:
            sv = signals['surprise']
            # 🔥 v15.2: .mean() + float() вместо .mean().item() —
            # float(tensor) быстрее .item() и не блокирует async ops
            surprise_val = float(sv.mean()) if isinstance(sv, torch.Tensor) else float(sv)
        else:
            surprise_val = float(surprise) if isinstance(surprise, (int, float)) else 0.0
      
        # ── Защита от NaN/Inf ─────────────────────────────────────
        if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
            return (hidden_states.squeeze(1) if was_2d else hidden_states), self.aux_loss
      
        # ===========================================================
        # 🔥 QUERY (УЛУЧШЕННЫЙ ANTI-MUSH)
        # ===========================================================
        if s > 64 and self.training:
            window_size = 64
            # 🔥 v15.2: randint на CPU + int() быстрее чем GPU randint + .item()
            start_idx = torch.randint(0, max(1, s - window_size), (1,)).item()
            focal_states = hidden_states[:, start_idx : start_idx + window_size, :]
           
            if attention_mask is not None:
                mask_chunk = attention_mask[:, start_idx : start_idx + window_size].unsqueeze(-1).float()
                query_vec = (focal_states * mask_chunk).max(dim=1)[0]
            else:
                query_vec = focal_states.max(dim=1)[0]
            query_vec = F.normalize(query_vec, dim=-1, eps=1e-8)
        else:
            if attention_mask is not None:
                if attention_mask.dim() == 2 and attention_mask.shape[1] != s and s == 1:
                    attention_mask = attention_mask[:, :1]
                mask = attention_mask.unsqueeze(-1).float()
                query_vec = (hidden_states * mask).max(dim=1)[0]
            else:
                query_vec = hidden_states.max(dim=1)[0]
            if s > 1:
                query_vec = F.normalize(query_vec, dim=-1, eps=1e-8)

        query_vec = torch.nan_to_num(query_vec, 0.0)
        query_for_search = F.normalize(query_vec.detach(), dim=-1)
        query_for_ctrl = self.query_norm_ctrl(query_vec)
      
        # ========== 2. Нет инициализированных слотов ==========
        # n_init уже закэширован выше
        # 🔥 v15.2: Кэшируем patterns_frozen (меняется редко)
        _is_frozen = self.patterns_frozen.item()

        if n_init == 0:
            if not _is_frozen:
                with torch.no_grad():
                    seq_mean = hidden_states.detach().mean(dim=1)
                    self.new_slot_accum_sum.add_(seq_mean.sum(dim=0))
                    self.new_slot_accum_weight.add_(float(b))
                    self.new_slot_steps.add_(1)
                with torch.no_grad():
                    self.total_reads.add_(b * s)
                self._maybe_consolidate()
            return (hidden_states.squeeze(1) if was_2d else hidden_states), self.aux_loss
      
        # ========== 3. MULTI-HEAD ATTENTION ==========
        slot_active = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        if not slot_active.any():
            with torch.no_grad():
                self.total_reads.add_(b * s)
            self._maybe_consolidate()
            return (hidden_states.squeeze(1) if was_2d else hidden_states), self.aux_loss
      
        # Динамическая температура
        temperature = self._get_temperature()
        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor(temperature, device=device)
        else:
            temperature = temperature.clone()
          
        if surprise_val != 0.0:
            temperature = temperature * (1.0 + surprise_val * 1.5)
        temperature = torch.clamp(temperature, 0.5, 8.0)
      
        # 🔥 MULTI-HEAD ATTENTION
        combined, attn_weights = self._multi_head_hebb_attention(
            query_for_search,
            self.patterns[:n_init].detach(),
            n_init,
            slot_active,
            temperature
        )
      
        # ========== 4. TOP-1 для статистики ==========
        with torch.no_grad():
            patterns_norm = self._get_patterns_norm()[:n_init]
            
            # 🔥 ПАТЧ 1: Центрирование! Убираем глобальный bias
            q_centered = query_for_search - query_for_search.mean(dim=-1, keepdim=True)
            q_centered = F.normalize(q_centered, dim=-1, eps=1e-8)
            
            p_centered = patterns_norm - patterns_norm.mean(dim=-1, keepdim=True)
            p_centered = F.normalize(p_centered, dim=-1, eps=1e-8)
            
            similarity = torch.matmul(q_centered, p_centered.T)
            
            if not slot_active.all():
                NEG_INF = -30000.0
                similarity = similarity.masked_fill((~slot_active).unsqueeze(0), NEG_INF)
            
            best_sim, best_idx = similarity.max(dim=-1)
            best_sim = best_sim.clamp(-1.0, 1.0) 
            novelty = (1.0 - best_sim).clamp(0.0, 1.0)
          
            if surprise_val != 0.0:
                novelty = novelty * 0.7 + surprise_val * 0.3
          
            # 🔥 v15.2: dominant share через тензорные операции БЕЗ .item()
            # РАНЬШЕ: 2× .item() на КАЖДОМ forward → GPU sync
            # ТЕПЕРЬ: inline EMA update без CPU roundtrip
            dominant_idx_t = best_idx.mode().values  # тензор на GPU
            dominant_share_t = (best_idx == dominant_idx_t).float().mean()
            self._dominant_share_ema.mul_(0.95).add_(dominant_share_t * 0.05)
      
        # ========== 5. CONTROLLER ==========
        max_usage = self.slot_usage_count[:n_init].max().clamp(min=1.0)
        usage_norm = (self.slot_usage_count[best_idx] / max_usage).detach()
      
        ctrl_input = torch.cat([
            query_for_ctrl,
            self.patterns[best_idx].detach(),
            best_sim.unsqueeze(-1).detach(),
            usage_norm.unsqueeze(-1).detach(),
            novelty.unsqueeze(-1).detach(),
        ], dim=-1)
      
        ctrl_input = self.ctrl_norm(ctrl_input).clamp(-5.0, 5.0)
        ctrl_out = self.controller(ctrl_input)
        read_gate = torch.sigmoid(ctrl_out[:, 0:1])
        write_gate = torch.sigmoid(ctrl_out[:, 1:2])
      
        # 🔥 v14.3 FIX: Подключение Psyche write_gate к Hebb-слою
        # РАНЬШЕ: искали signals['target_signals']['write_gate'] — НИКОГДА не находили!
        # Психика отправляет signals['hebb_write_gate'] (плоский dict),
        # а Hebb искал вложенный signals['target_signals']['write_gate'].
        # Результат: write_gate контроллера никогда не корректировался психикой.
        target_wg = None  # Запоминаем цель для controller_loss ниже

        # Путь 1: Psyche → hebb_write_gate (ОСНОВНОЙ, ранее мёртвый путь)
        if 'hebb_write_gate' in signals:
            hwg = signals['hebb_write_gate']
            if isinstance(hwg, (int, float)):
                target_wg = float(hwg)
                tw = torch.tensor(target_wg, device=device, dtype=write_gate.dtype)
                write_gate = write_gate * 0.5 + tw * 0.5  # 50% влияние психики
                # 🔥 v20.0: One-time лог — debug (не спамим при запуске)
                if not self._psyche_signal_received:
                    self._psyche_signal_received = True
                    logger.debug(f"🔥 Hebb[{self.layer_idx}] PSYCHE SIGNAL RECEIVED! "
                               f"wg_ctrl={float(torch.sigmoid(ctrl_out[:, 1:2]).mean().detach()):.4f} "
                               f"→ wg_mixed={float(write_gate.mean().detach()):.4f} "
                               f"(psyche_target={target_wg:.4f})")
        else:
            # 🔥 v14.3: Логируем отсутствие сигнала (один раз)
            # 🔥 v15.2: кэшируем _forward_calls check (один раз)
            if not getattr(self, '_psyche_missing_logged', False) and self._forward_calls.long().item() == 1:
                self._psyche_missing_logged = True
                logger.warning(f"⚠️ Hebb[{self.layer_idx}] NO psyche signal! "
                              f"signals keys: {list(signals.keys()) if isinstance(signals, dict) else type(signals)}")

        # Путь 2: Старый формат target_signals.write_gate (обратная совместимость)
        if 'target_signals' in signals and signals['target_signals'] is not None:
            tgt = signals['target_signals']
            if isinstance(tgt, dict) and 'write_gate' in tgt:
                tw_val = tgt['write_gate']
                if target_wg is None:
                    target_wg = float(tw_val)
                tw = torch.tensor(tw_val, device=device, dtype=write_gate.dtype).expand_as(write_gate)
                write_gate = write_gate * 0.7 + tw * 0.3
      
        # ========== 6. ЧТЕНИЕ ==========
        # combined уже после out_proj, не нужен дополнительный read_proj
        memory = combined
        
        # 🆕 ConsolidationBridge top-down → Hebb: центроиды "подсказывают" направления
        if top_down_signal is not None:
            top_down_signal = torch.nan_to_num(top_down_signal, nan=0.0, posinf=1.0, neginf=-1.0)
            # Проецируем в размерность Hebb если нужно
            if top_down_signal.dim() == 1:
                top_down_signal = top_down_signal.unsqueeze(0)
            if top_down_signal.shape[-1] != self.dim:
                # Адаптируем размерность через усреднение или повторение
                if top_down_signal.shape[-1] < self.dim:
                    repeat_factor = self.dim // top_down_signal.shape[-1] + 1
                    top_down_signal = top_down_signal.repeat(1, repeat_factor)[:, :self.dim]
                else:
                    top_down_signal = top_down_signal[:, :self.dim]
            # Слабое влияние (0.05) — центроиды только "подсказывают"
            top_down_influence = top_down_signal.mean(dim=0, keepdim=True) * 0.05
            # Масштабируем через read_gate
            memory = memory + read_gate * top_down_influence
        
        # Динамический масштаб памяти с учётом surprise
        base_scale = self.memory_scale.clamp(0.0, 0.5)
        scale = torch.clamp(base_scale * (1.0 + surprise_val), 0.0, 0.7)
        
        output = hidden_states + read_gate.unsqueeze(1) * memory.unsqueeze(1) * scale
      
        # ========== 7. НАКОПЛЕНИЕ ==========
        # 🔥 v21.0: При декодинге — ТОЛЬКО ЧТЕНИЕ, без накопления!
        # РАНЬШЕ: _accumulate_weighted вызывался всегда → миллиарды reads при 28M updates.
        # Каждый токен декодинга добавлял микроскопический вес в аккумуляторы,
        # но консолидация не успевала за потоком → паттерны "застывали".
        # ТЕПЕРЬ: при декодинге пропускаем ВСЁ накопление — только memory recall.
        _is_decoding = signals.get('_is_decoding', False) if isinstance(signals, dict) else False
        if not _is_frozen and not _is_decoding:
            # Накапливаем только при prefill и автономном дыхании, но НЕ при декодинге
            self._accumulate_weighted(
                query_vec.detach(),
                attn_weights=attn_weights.detach(),
                write_gate=write_gate.detach(),
                n_init=n_init,
            )
            self._accumulate_new_slot(
                query_vec.detach(),
                novelty,
                write_gate.detach(),
                self._get_patterns_norm()[:n_init] if n_init > 0 else None
            )
          
            # 🔥 v15.2: Убираем 4× .item() из горячего пути!
            # pending snapshot обновляем тензорными операциями
            with torch.no_grad():
                pending_t = (self.accum_weight[:n_init] > 0).sum()
                new_pend_main_t = (self.new_slot_accum_weight > 0).long()
                new_pend_res_t = (self.new_slot_accum_weight_residual > 0).long()
                self._accum_pending_snapshot.copy_(pending_t + new_pend_main_t + new_pend_res_t)
      
        # ========== 8. СТАТИСТИКА + STDP ==========
        with torch.no_grad():
            self.slot_usage_count[best_idx] += 1.0
            self.slot_last_used[best_idx] = self.step_counter
            self.slot_age[best_idx] += 1
            self.total_reads.add_(b * s)
            
            wg_flat = write_gate.squeeze(-1)
            status_of_best = self.slot_status[best_idx]
            
            # 🔥 v14.7: Utility boost — ДВОЙНОЙ механизм (fixed + adaptive).
            # ПРОБЛЕМА v14.6: fixed=0.01 + adaptive=0.04*utility_scale
            # При 7 hits/interval: boost = 7*0.5*0.01 = 0.035
            # Decay: 0.005*0.950 = 0.00475 → boost >> decay → saturation!
            #
            # РЕШЕНИЕ v14.8c: СНИЖЕН boost + УСИЛЕН micro-decay
            # 1. FIXED: wg * 0.002 (снижен с 0.005 — ещё меньше давления вверх)
            # 2. ADAPTIVE: wg * 0.04 * (1 - util/ceiling) (снижен с 0.05)
            #    При util=0: +0.04*wg (быстрый старт)
            #    При util=0.5: +0.02*wg (замедление)
            #    При util=0.9: +0.002*wg (почти не растёт)
            # 3. MICRO-DECAY на каждом шаге: 0.004*(u/c)²
            # 4. ПРОГРЕССИВНЫЙ decay в _entropy_align_utilities
            #
            # Баланс при util=0.9 (hub, 2 hits/step):
            #   boost = 2*0.5*(0.002+0.002) = 0.004/step
            #   decay = 0.004*(0.9/0.95)² = 0.0036/step
            #   → МЕДЛЕННЫЙ РОСТ ≈ 0.0004/step → равновесие ≈ 0.88
            # Баланс при util=0.5 (rare, 0.5 hits/step):
            #   boost = 0.5*0.5*(0.002+0.02) = 0.006/step
            #   decay = 0.004*(0.5/0.95)² = 0.0011/step
            #   → МЕДЛЕННЫЙ РОСТ → равновесие ≈ 0.65
            active_mask = (status_of_best == self.SLOT_ACTIVE).float()
            current_util = self.slot_utility[best_idx]
            utility_scale = (1.0 - current_util / self.utility_ceiling).clamp(min=0.0, max=1.0)
            # 🔥 v14.8c: Снижены коэффициенты boost
            delta_active = wg_flat * (0.002 + 0.04 * utility_scale) * active_mask
            
            cand_mask = (status_of_best == self.SLOT_CANDIDATE).float()
            delta_cand = wg_flat * (0.004 + 0.06 * utility_scale) * cand_mask
            
            total_delta = delta_active + delta_cand
            self.slot_utility.scatter_add_(0, best_idx, total_delta)
            self.slot_utility.clamp_(max=self.utility_ceiling)
            
            # 🔥 v14.8: MICRO-DECAY на каждом forward pass
            # ПРОБЛЕМА v14.7: boost на КАЖДОМ forward (409 слотов × ~0.003)
            # но decay только раз в 50 шагов → utility всегда растёт до ceiling!
            # РЕШЕНИЕ: агрессивный прогрессивный micro-decay на каждом шаге:
            # util=0.9: decay=0.4%  → за 50 шагов: 0.9 → 0.9*0.996^50 = 0.738
            # util=0.5: decay=0.1%  → за 50 шагов: 0.5 → 0.5*0.999^50 = 0.476
            # util=0.1: decay=0.005% → за 50 шагов: почти нет
            # Это компенсирует boost: hub(7 hits, wg=0.5): boost≈0.02/step
            # decay at 0.9: 0.9*0.004=0.0036/step → НЕХВАТКА
            # → нужен ещё больший decay или снижение boost
            if n_init > 0:
                utils_now = self.slot_utility[:n_init]
                util_r = (utils_now / self.utility_ceiling).clamp(min=0.0, max=1.0)
                # 🔥 v14.8c: Увеличен коэффициент — нужно лучшее разделение
                micro_decay_rate = 0.006 * util_r.pow(2)  # 0.006 * (u/c)²
                self.slot_utility[:n_init] = utils_now * (1.0 - micro_decay_rate)
            
            # 🔥 v20.0: Периодическая диагностика utility (каждые 5000 шагов)
            # Было 1000, но теперь каждый токен инкрементирует step_counter
            # (fast path убран) → слишком частые логи.
            if self.step_counter % 5000 == 0 and n_init > 0:
                util_max = float(self.slot_utility[:n_init].max())
                util_mean = float(self.slot_utility[:n_init].mean())
                util_nonzero = int((self.slot_utility[:n_init] > 0.001).sum())
                wg_avg = float(wg_flat.mean())
                psyche_str = f"psyche_wg={target_wg:.3f}" if target_wg is not None else "psyche=NONE"
                logger.info(f"🧠 Hebb[{self.layer_idx}] utility: max={util_max:.4f}, "
                           f"mean={util_mean:.4f}, nonzero={util_nonzero}/{n_init}, "
                           f"wg_avg={wg_avg:.3f}, {psyche_str}, "
                           f"delta_avg={float(total_delta.mean()):.4f}")
            
            new_util_of_best = self.slot_utility[best_idx]
            promote_mask = (
                (status_of_best == self.SLOT_CANDIDATE) &
                (new_util_of_best >= self.candidate_threshold)
            )
            if promote_mask.any():
                promoted_indices = best_idx[promote_mask]
                self.slot_status[promoted_indices] = self.SLOT_ACTIVE
            
            if not _is_frozen:
                self._update_stdp(best_idx, write_gate)
            
            # 🔥 v5.6: убран .item() — тензорная операция вместо CPU sync
            active = (self.slot_status[:n_init] == self.SLOT_ACTIVE).sum()
            self._last_active_slots.copy_(active)
            self._last_hebb_query.copy_(query_for_search.mean(dim=0))
            self.last_surprise_used.fill_(surprise_val)
      
        # ========== 9. AUX LOSS ==========
        if self.training:
            attn_entropy = -(attn_weights * torch.log(attn_weights + 1e-8)).sum(dim=-1).mean()
            entropy_loss = attn_entropy * 0.01
            rg_mean = read_gate.mean()
            wg_mean = write_gate.mean()
            gate_reg = ((rg_mean - 0.5)**2 + (wg_mean - 0.5)**2) * 0.1

            # 🔥 v14.3 FIX: Controller loss — обучаем контроллер следовать за психикой
            # РАНЬШЕ: _controller_loss_for_backward был зарегистрирован, но НИКОГДА
            # не вычислялся. Контроллер обучался только через indirect gradient от
            # основного loss, который не давал чёткого сигнала "пиши больше/меньше".
            # ТЕПЕРЬ: добавляем MSE между write_gate контроллера и целевым значением
            # психики. Градиент течёт через aux_loss → main loss → backward.
            ctrl_loss = torch.tensor(0.0, device=device)
            if target_wg is not None:
                # MSE: push controller's write_gate → psyche's target
                ctrl_loss = ((wg_mean - target_wg) ** 2) * 1.0
                self._controller_loss_for_backward = ctrl_loss.detach()
                self._controller_loss = ctrl_loss.detach()

            total_aux = torch.clamp(entropy_loss + gate_reg + ctrl_loss, 0.0, 5.0)
            
            if total_aux.requires_grad:
                self.aux_loss = total_aux + 0.0
            else:
                self.aux_loss = total_aux
        else:
            self.aux_loss = torch.tensor(0.0, device=device, requires_grad=False)
      
        # ========== 10. КОНСОЛИДАЦИЯ ==========
        self._maybe_consolidate()
      
        return (output.squeeze(1) if was_2d else output), self.aux_loss
       
# ================================================================
# КОНСОЛИДАЦИЯ
# ================================================================
    def _maybe_consolidate(self):
        # 🔥 v15.2: РАННИЙ ВЫХОД — самая частая оптимизация!
        # _maybe_consolidate вызывается на КАЖДОМ forward (2400 раз за epoch),
        # но консолидация нужна раз в 50 шагов, merge раз в 200, evict раз в 500.
        # РАНЬШЕ: даже если ничего делать не нужно, 4× .item() + вычисление
        # fill_ratio + сравнения = ~0.5ms × 2400 = 1.2с на epoch только на проверках.
        # ТЕПЕРЬ: один быстрый step check → ранний выход за ~0.01ms.
        _is_frozen = self.patterns_frozen.item()
        if _is_frozen:
            return
        
        step = self.step_counter.long().item()
        consolidation_interval = self.consolidation_interval
        last_consol = self._last_consolidation_step.long().item()
        last_merge = self._last_merge_step.long().item()
        last_evict = self._last_evict_step.long().item()
        last_decay = self._last_decay_step.long().item()
        decay_interval = consolidation_interval * self.decay_interval_mult
        
        # Быстрая проверка: нужно ли что-то делать?
        needs_consolidation = (step - last_consol >= consolidation_interval)
        needs_decay = (step - last_decay >= decay_interval)
        needs_merge = False
        needs_evict = False
        
        if needs_consolidation or needs_decay:
            n_init = self.initialized_slots.long().item()
            fill_ratio = n_init / self.num_slots if self.num_slots > 0 else 0.0
            if fill_ratio >= 0.80:
                merge_interval = 100 if fill_ratio >= 0.95 else 200
                needs_merge = (step - last_merge >= merge_interval)
            if fill_ratio >= 0.95:
                needs_evict = (step - last_evict >= 500)
        else:
            # 🔥 РАННИЙ ВЫХОД: ни консолидация, ни decay не нужны
            # В 95% случаев мы выходим здесь — экономим ~1.2с/epoch
            return
      
        # Консолидация
        if needs_consolidation:
            with torch.no_grad():
                self._consolidate()
                self._consolidate_new_slot()
            self._last_consolidation_step.fill_(step)
      
        # Merge
        if needs_merge:
            with torch.no_grad():
                self._merge_similar()
            self._last_merge_step.fill_(step)
        
        # Evict
        if needs_evict:
            with torch.no_grad():
                self._merge_similar_aggressive()
                self._evict_dead_candidates()
            self._last_evict_step.fill_(step)
      
        # Decay
        if needs_decay:
            steps_since_decay = step - last_decay
            times = steps_since_decay // decay_interval
            with torch.no_grad():
                for _ in range(times):
                    self._decay_unused()
                    self._mark_candidates()
                    self._replace_expired()
                    self._decay_transition_matrix()
            self._last_decay_step.add_(times * decay_interval)
       
# ================================================================
# ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
# ================================================================
    @torch.no_grad()
    def _accumulate_weighted(self, query_vec, attn_weights, write_gate, n_init):
        """🔥 ARCH-1: Накопление ТОЛЬКО для ACTIVE слотов"""
        if n_init == 0:
            return
      
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        if not active_mask.any():
            return
      
        weights = attn_weights * write_gate
        weights = weights * active_mask.unsqueeze(0).float()
      
        # query_vec уже плоский [b, d], умножаем напрямую
        contrib = torch.matmul(weights.T, query_vec)
        w_sum = weights.sum(dim=0)
       
        self.accum_sum[:n_init].add_(contrib)
        self.accum_weight[:n_init].add_(w_sum)
  
    @torch.no_grad()
    def _accumulate_new_slot(self, query_vec, novelty, write_gate, patterns_norm):
        """
        Накопление для новых слотов с использованием плоского query_vec.
        
        Args:
            query_vec: [batch, dim] - уже сконденсированное представление (результат anti-mush)
            novelty: [batch] - степень новизны для каждого элемента батча
            write_gate: [batch, 1] - гейт записи
            patterns_norm: [n_init, dim] - нормализованные существующие паттерны
        """
        b, d = query_vec.shape
        
        # ===== БАЗОВЫЙ ПОРОГ ОТ ЗАПОЛНЕННОСТИ =====
        # 🔥 v20.1: Более агрессивные пороги при высокой заполненности.
        # ПРОБЛЕМА: при fill=97% порог 0.20 — слишком низкий, слоты создаются
        # на каждом шагу. Нужно значительно повысить порог для почти полных слоёв.
        filled_ratio = self.initialized_slots.item() / self.num_slots
        if filled_ratio < 0.1:
            base_threshold = 0.10
        elif filled_ratio < 0.3:
            base_threshold = 0.15
        elif filled_ratio < 0.6:
            base_threshold = 0.18
        elif filled_ratio < 0.8:
            base_threshold = 0.25
        elif filled_ratio < 0.9:
            base_threshold = 0.35
        else:
            base_threshold = 0.50  # 🔥 v20.1: при >90% — очень строгий порог
        
        # ===== МОДИФИКАТОР ОТ ГЛУБИНЫ СЛОЯ =====
        depth_mod = 1.0
        if self.layer_idx is not None and self.layer_idx != "?" and self.total_layers:
            layer_id = int(self.layer_idx)
            n_layers = self.total_layers if self.total_layers else (layer_id + 1)
            depth_ratio = layer_id / max(n_layers - 1, 1)
            
            # Нижние слои (синтаксис) - порог чуть ниже (легче создавать)
            # Верхние слои (абстракции) - порог чуть выше (строже)
            depth_mod = 0.9 + depth_ratio * 0.2  # от 0.9 до 1.1
        
        # ===== КОМБИНИРОВАННЫЙ ПОРОГ =====
        novelty_threshold = base_threshold * depth_mod
        
        # Дополнительная модуляция от write_gate (важность)
        if write_gate is not None and write_gate.numel() > 0:
            wg_mean = write_gate.mean().item()
            if wg_mean > 0.3:
                novelty_threshold *= (1.0 - wg_mean * 0.3)  # Высокий write_gate = легче создавать
        
        # Дополнительная модуляция от surprise (если высокое удивление - легче создавать)
        if hasattr(self, 'last_surprise_used') and self.last_surprise_used.item() > 0.3:
            surprise_mod = max(0.7, 1.0 - self.last_surprise_used.item() * 0.3)
            novelty_threshold *= surprise_mod
        
        # Финальное ограничение
        novelty_threshold = max(0.05, min(0.25, novelty_threshold))
        
        # ===== ОПРЕДЕЛЯЕМ КАНДИДАТОВ =====
        is_candidate = novelty >= novelty_threshold
        
        if not is_candidate.any():
            return
        
        n_init = self.initialized_slots.item()
        
        # Берем кандидатов прямо из плоского query_vec
        cand_states = query_vec[is_candidate]  # shape: [num_candidates, d]
        cand_norm = F.normalize(cand_states, dim=-1)
        
        # ===========================================================
        # 🔥 ПАТЧ 2: УБРАНА противоречивая проверка similar_mask!
        # Раньше здесь было: if max_sim > 0.85 -> скидываем в старый слот.
        # Из-за этого новые слоты НИКОГДА не создавались.
        # Теперь ВСЕ кандидаты с высокой novelty идут в аккумуляторы НОВЫХ слотов.
        # ===========================================================
        
        if n_init > 0 and patterns_norm is not None:
            # Все кандидаты идут в новые слоты
            novel_states = cand_states
            n_tok_novel = novel_states.shape[0]
            
            # residual — для по-настоящему новых
            self.new_slot_accum_sum_residual.add_(novel_states.sum(dim=0))
            self.new_slot_accum_weight_residual.add_(float(n_tok_novel))
            self.new_slot_steps_residual.add_(1)
            
            # main — для всего novel
            self.new_slot_accum_sum.add_(novel_states.sum(dim=0))
            self.new_slot_accum_weight.add_(float(n_tok_novel))
            self.new_slot_steps.add_(1)
        else:
            # Нет существующих слотов - все кандидаты идут в новые
            self.new_slot_accum_sum.add_(cand_states.sum(dim=0))
            self.new_slot_accum_weight.add_(float(cand_states.shape[0]))
            self.new_slot_steps.add_(1)
  
    @torch.no_grad()
    def _consolidate(self):
        """v5.6: ВЕКТОРИЗОВАННАЯ консолидация — без Python for-loop"""
        if torch.is_grad_enabled():
            logger.warning(f"⚠ HebbLayer[{self.layer_idx}]: _consolidate с градиентами — пропуск")
            return
          
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            self.accum_sum.zero_()
            self.accum_weight.zero_()
            return
      
        # === ВЫРАВНИВАНИЕ UTILITY ===
        self._entropy_align_utilities()
      
        active_mask = self.accum_weight[:n_init] > self.accum_min_weight
        if not active_mask.any():
            self.accum_sum.zero_()
            self.accum_weight.zero_()
            return
      
        # === ВЕКТОРИЗОВАННОЕ ОБНОВЛЕНИЕ ПАТТЕРНОВ ===
        # Раньше: Python for-loop с .item() на каждом слоте → 33с
        # Теперь: тензорные операции → ~1с
        
        # Вычисляем новые эмбеддинги для всех слотов сразу
        weights = self.accum_weight[:n_init].clamp(min=1e-8)  # [n_init]
        new_embs = self.accum_sum[:n_init] / weights.unsqueeze(-1)  # [n_init, dim]
        new_emb_norms = new_embs.norm(dim=-1)  # [n_init]
        
        # Фильтр: достаточный вес + ненулевой эмбеддинг
        valid = active_mask & (new_emb_norms > 1e-6)
        
        if valid.any():
            # Нормализуем новые эмбеддинги
            new_embs_n = F.normalize(new_embs, dim=-1)  # [n_init, dim]
            
            # Вычисляем per-slot learning rate (векторизованно)
            total_usage = self.slot_usage_count[:n_init].sum().clamp(min=1.0)
            usage_share = self.slot_usage_count[:n_init] / total_usage  # [n_init]
            importance = self.slot_utility[:n_init]  # [n_init]
            
            diversity_penalty = usage_share * 0.5
            lr = self.consolidation_lr * (0.5 + 0.5 * importance) * (1.0 - diversity_penalty)
            lr = lr.clamp(min=0.005)  # [n_init]
            
            # Обновляем паттерны: (1 - lr) * old + lr * new
            lr_mat = lr.unsqueeze(-1)  # [n_init, 1]
            updated_pat = (1.0 - lr_mat) * self.patterns[:n_init] + lr_mat * new_embs_n
            
            # Применяем только к валидным слотам
            valid_mat = valid.unsqueeze(-1)  # [n_init, 1]
            self.patterns.data[:n_init] = torch.where(
                valid_mat,
                F.normalize(updated_pat, dim=-1),
                self.patterns.data[:n_init]
            )
            
            # 🔥 v14.7: Utility bonus при консолидации — fixed + adaptive.
            # РАНЬШЕ: 0.1 * (1 - util/ceiling) = 0 при util=ceiling
            # v14.6: 0.02 + 0.08 * (1 - util/ceiling) — fixed слишком велик
            # v14.7: 0.01 + 0.10 * (1 - util/ceiling) — меньше fixed, больше adaptive
            utility_bonus = torch.where(
                valid, 
                0.01 + 0.10 * (1.0 - self.slot_utility[:n_init] / self.utility_ceiling), 
                torch.tensor(0.0)
            )
            self.slot_utility[:n_init] = torch.clamp(
                self.slot_utility[:n_init] + utility_bonus,
                max=self.utility_ceiling
            )
            
            # Promote candidates с достаточной utility
            cand_mask = (self.slot_status[:n_init] == self.SLOT_CANDIDATE)
            promote_mask = cand_mask & (self.slot_utility[:n_init] >= self.candidate_threshold)
            self.slot_status[:n_init][promote_mask] = self.SLOT_ACTIVE
            
            # Считаем обновления
            n_updated = valid.sum().item()
            self.total_updates.add_(n_updated)
            self._patterns_version.add_(1)
      
        # === DIVERSITY BONUS для редких слотов ===
        if n_init > 3:
            utils = self.slot_utility[:n_init]
            usage = self.slot_usage_count[:n_init]
            rare_mask = (usage < usage.mean() * 0.3) & (utils > 0.05)
          
            if rare_mask.any():
                bonus = 0.03 * (1.0 - utils[rare_mask])
                bonus_full = torch.zeros_like(utils)
                bonus_full[rare_mask] = bonus
              
                self.slot_utility[:n_init] = torch.clamp(
                    utils + bonus_full,
                    max=self.utility_ceiling
                )
      
        # === Бонус от связей ===
        self._apply_link_based_utility_bonus()
        self.accum_sum.zero_()
        self.accum_weight.zero_()
        self.patterns_norm_dirty.fill_(True)
        # === Иммунитет по ассоциациям ===
        self._update_association_immunity()
      
    @torch.no_grad()
    def _entropy_align_utilities(self):
        """v14.7: ЧЕТЫРЕ механизма дифференциации utility
        
        ПРОБЛЕМА v14.6: даже с uniform decay (0.5%) и fixed boost (0.01),
        hub-слоты (7+ hits/interval) всё равно достигали ceiling:
        boost = 7 * 0.5 * 0.01 = 0.035 > decay = 0.005 * 0.95 = 0.00475
        → utility рос быстрее, чем decay мог её снизить.
        
        РЕШЕНИЕ v14.7: ПРОГРЕССИВНЫЙ DECAY — чем выше utility, тем
        сильнее decay. Это создаёт естественный "потолок" ниже ceiling:
        
        1. PROGRESSIVE decay: base 0.5% + 3% * (util/ceiling)²
           - util=0.0: 0.5% decay → мягко
           - util=0.5: 0.5% + 0.8% = 1.3% → умеренно  
           - util=0.9: 0.5% + 2.6% = 3.1% → сильно
           - util=0.95: 0.5% + 2.9% = 3.4% → очень сильно
           
           Hub (7 hits) при util=0.9: boost=0.024, decay=0.028 → РЕДКО
           Rare (0.5 hits) при util=0.5: boost=0.006, decay=0.007 → СНИЖАЕТСЯ
           → Естественное равновесие: hub≈0.88, rare≈0.50
           
        2. USAGE-WEIGHTED decay: слоты с низким usage/age decay сильнее
        3. Pull-to-median: скошенное распределение → лучше разделение
        4. CAPPED utility boost в forward: fixed=0.005 (было 0.01)
        """
        n_init = self.initialized_slots.long().item()
        if n_init <= 1:
            return
        utils = self.slot_utility[:n_init].clone()
      
        # 🔥 v14.7 МЕХАНИЗМ 1: PROGRESSIVE DECAY
        # Квадратичная зависимость от utility — чем выше, тем сильнее decay
        # Это КЛЮЧЕВОЕ изменение: предотвращает saturation hub-слотов.
        util_ratio = (utils / self.utility_ceiling).clamp(min=0.0, max=1.0)
        # base=0.5% + progressive=3%*(util/ceiling)²
        # При util=0.950: decay_factor = 1 - 0.005 - 0.03*1.0 = 0.965
        # При util=0.500: decay_factor = 1 - 0.005 - 0.03*0.277 = 0.987
        # При util=0.050: decay_factor = 1 - 0.005 - 0.03*0.003 = 0.995
        decay_rate = 0.005 + 0.03 * util_ratio.pow(2)
        new_utils = utils * (1.0 - decay_rate)
      
        # 🔥 v14.7 МЕХАНИЗМ 2: USAGE-WEIGHTED DECAY
        ages = self.slot_age[:n_init].float().clamp(min=1.0)
        usage = self.slot_usage_count[:n_init].float()
        usage_age_ratio = (usage / ages).clamp(min=0.0, max=1.0)
        # Высокий ratio → мало extra decay; Низкий ratio → больше extra decay
        extra_decay = 1.0 - (1.0 - usage_age_ratio) * 0.015  # было 0.01 → 0.015
        new_utils = new_utils * extra_decay
      
        # 🔥 v14.7 МЕХАНИЗМ 3: PULL TO MEDIAN
        median_u = float(utils.median())
        new_utils = new_utils * 0.98 + median_u * 0.02
      
        self.slot_utility[:n_init] = new_utils
  
    @torch.no_grad()
    def reset_utility_for_differentiation(self):
        """🔥 v14.7: ONE-TIME utility reset — break saturation.
        
        Problem: After fixed boost, ALL slots hit utility_ceiling=0.950.
        The adaptive formula (1 - util/ceiling) gives delta=0 at ceiling.
        
        Solution: Reset ALL utility to a usage-proportional value.
        Slots with high usage get higher starting utility (they earned it),
        but CAPPED at 0.30 so there's room for differentiation.
        The progressive decay in _entropy_align_utilities will then
        prevent re-saturation: high-utility slots decay faster.
        """
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            return
        
        usage = self.slot_usage_count[:n_init].float()
        max_usage = usage.max().clamp(min=1.0)
        
        # Usage-proportional reset: high usage → 0.30, low usage → 0.05
        normalized_usage = (usage / max_usage).clamp(min=0.0, max=1.0)
        new_utility = 0.05 + 0.25 * normalized_usage  # range: [0.05, 0.30]
        
        old_mean = float(self.slot_utility[:n_init].mean())
        self.slot_utility[:n_init] = new_utility
        new_mean = float(self.slot_utility[:n_init].mean())
        
        # 🔥 v20.1: Снижен уровень логирования
        logger.debug(f"🔄 HebbLayer[{self.layer_idx}] UTILITY RESET: "
                   f"{old_mean:.4f} → {new_mean:.4f} "
                   f"(was saturated, now usage-proportional)")

    @torch.no_grad()
    def _consolidate_new_slot(self):
        """🔥 v5.4 FIX: Исправлен безусловный return после residual"""
        if torch.is_grad_enabled():
            return
       
        n_init = self.initialized_slots.long().item()
        created_anything = False
       
        # Residual (самые новые)
        w_res = float(self.new_slot_accum_weight_residual)
        steps_res = int(self.new_slot_steps_residual)
        if w_res >= self.accum_min_weight and steps_res >= self.min_steps_for_new_slot:
            new_emb = self.new_slot_accum_sum_residual / w_res
            if new_emb.norm() > 1e-6:
                new_norm = F.normalize(new_emb, dim=-1)
                success = self._try_create_or_strengthen(new_norm, is_residual=True)
                if success:
                    self._clear_residual_accumulator()
                    created_anything = True
                    return  # ✅ При успехе выходим, иначе даём шанс main-аккумулятору
                # ❌ Если success=False, продолжаем к main аккумулятору!
       
        # Main аккумулятор
        w_main = float(self.new_slot_accum_weight)
        steps_main = int(self.new_slot_steps)
        if w_main >= self.accum_min_weight * 2 and steps_main >= self.min_steps_for_new_slot:
            new_emb = self.new_slot_accum_sum / w_main
            if new_emb.norm() > 1e-6:
                new_norm = F.normalize(new_emb, dim=-1)
                success = self._try_create_or_strengthen(new_norm, is_residual=False)
                if success:
                    self._clear_main_accumulator()
                    created_anything = True
       
        # Очищаем ТОЛЬКО если прошли лимит шагов (старые данные сбрасываем)
        max_accum_steps = self.consolidation_interval * 20
        if int(self.new_slot_steps) > max_accum_steps:
            self._clear_main_accumulator()
        if int(self.new_slot_steps_residual) > max_accum_steps:
            self._clear_residual_accumulator()
  
    @torch.no_grad()
    def _try_create_or_strengthen(self, new_norm: torch.Tensor, is_residual: bool) -> bool:
        n_init = self.initialized_slots.long().item()
        has_space = n_init < self.num_slots
        group_fill_ratio = getattr(self, '_temp_group_fill', n_init / self.num_slots)

        # ===========================================================
        # 🔥 v5.6: Есть место → проверяем дубликат ПЕРЕД созданием
        # ПАТЧ 3 был слишком агрессивным — он убрал проверку дубликатов
        # полностью, из-за чего все 6144 слота заполнились копиями.
        # Теперь: если sim > creation_duplicate_threshold (0.90) → strengthen
        #         иначе → создаём новый слот
        # ===========================================================
        if has_space:
            # 🔥 v5.6: Проверяем дубликаты ПЕРЕД созданием!
            # Используем центрирование как в forward() — убираем глобальный bias
            if n_init > 0:
                active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
                if active_mask.any():
                    p_norm = self._get_patterns_norm()[:n_init]
                    p_centered = p_norm - p_norm.mean(dim=-1, keepdim=True)
                    p_centered = F.normalize(p_centered, dim=-1, eps=1e-8)
                    
                    n_centered = new_norm - new_norm.mean(dim=-1, keepdim=True)
                    n_centered = F.normalize(n_centered, dim=-1, eps=1e-8)
                    
                    sims = torch.matmul(n_centered.unsqueeze(0), p_centered[active_mask].T).squeeze(0)
                    max_sim = float(sims.max().item())
                    
                    # 🔥 v15.1: ДИНАМИЧЕСКИЙ порог дубликатов!
                    # ПРОБЛЕМА: при 4908/6144 слотах (fill=0.80) ЛЮБОЙ новый
                    # паттерн гарантированно имеет sim>0.90 с каким-то
                    # существующим → новые слоты НИКОГДА не создаются →
                    # 1236 пустых слотов навсегда недоступны.
                    # РЕШЕНИЕ: чем плотнее память, тем выше порог — позволяем
                    # "отпочковываться" даже похожим паттернам при высокой
                    # заполненности. Формула: base + 0.08 * fill_ratio
                    # → при fill=0.50: threshold=0.94 (строго)
                    # → при fill=0.80: threshold=0.964 (разрешаем потомков)
                    # → при fill=0.95: threshold=0.976 (почти всё проходит)
                    fill_ratio = n_init / self.num_slots
                    dynamic_dup_threshold = min(0.98, self.creation_duplicate_threshold + 0.08 * fill_ratio)
                    
                    if max_sim > dynamic_dup_threshold:
                        # Слишком похож на существующий → усиливаем, не создаём дубликат
                        active_indices = active_mask.nonzero(as_tuple=False).squeeze(-1)
                        closest = int(active_indices[sims.argmax().item()].item())
                        self._strengthen_slot(closest, new_norm)
                        logger.debug(f"🟡 HebbLayer[{self.layer_idx}]: дубликат (sim={max_sim:.3f}), strengthen слот {closest}")
                        return True
            
            # Достаточно уникальный → создаём
            logger.debug(f"🟢 HebbLayer[{self.layer_idx}]: есть место ({n_init}/{self.num_slots}), создаём НОВЫЙ слот")
            self._create_slot(new_norm)
            return True

        # ===========================================================
        # ── Места нет → только стабилизация ──
        # ===========================================================
        logger.debug(f"🔴 HebbLayer[{self.layer_idx}]: слоты заполнены ({n_init}/{self.num_slots}), режим стабилизации")
        
        active_idxs = (self.slot_status[:n_init] == self.SLOT_ACTIVE).nonzero(as_tuple=False).squeeze(-1)
        if len(active_idxs) == 0:
            return False

        active_pnorms = self._get_patterns_norm()[active_idxs]
        sims = torch.matmul(new_norm.unsqueeze(0), active_pnorms.T).squeeze(0)
        max_sim = float(sims.max().item())

        # 🔥 FIX 4: используем self.strengthen_sim_threshold
        if max_sim > self.strengthen_sim_threshold:
            closest = int(active_idxs[sims.argmax().item()].item())
            self._strengthen_slot(closest, new_norm)
            return True

        # 🔥 используем self.merge_threshold
        if max_sim > self.merge_threshold:
            self._merge_similar_aggressive()
            return False

        # 🔥 FIX 6: Последняя попытка - эвикт слабейшего
        if not is_residual:  # Не эвиктим для residual (они менее важны)
            self._evict_weakest(new_norm)
        return False
      
    @torch.no_grad()
    def _merge_similar_aggressive(self):
        """🆕 v5.3: Агрессивное слияние при попытке добавить слот"""
        orig = self.merge_threshold
        self.merge_threshold = self.aggressive_merge_threshold
        self._merge_similar()
        self.merge_threshold = orig
  
    @torch.no_grad()
    def _strengthen_slot(self, idx: int, new_norm: torch.Tensor):
        """🆕 v14.7: Усиливаем существующий слот — ALWAYS update pattern
        
        🔥 v14.7 FIX: (1.0 - current_u).clamp(min=0.01) → max(0.01, 1.0 - current_u)
        Python float не имеет метода .clamp() — это вызывало AttributeError!
        """
        current_u = float(self.slot_utility[idx])
        # Utility boost: fixed + adaptive (как в основном forward)
        adaptive_boost = 0.02 + 0.08 * (1.0 - current_u / self.utility_ceiling)
        
        # Pattern update: lr зависит от utility — высокая utility = консервативный
        # 🔥 v14.7 FIX: max() вместо .clamp() — current_u это Python float!
        lr = 0.15 * max(0.01, 1.0 - current_u)  # минимальный lr=0.01
        updated = (1.0 - lr) * self.patterns[idx] + lr * new_norm
        self.patterns.data[idx] = F.normalize(updated, dim=-1)
        self.slot_utility[idx] = min(self.utility_ceiling, current_u + adaptive_boost)
        self._patterns_version.add_(1)
        self.patterns_norm_dirty.fill_(True)
  
    @torch.no_grad()
    def _evict_weakest(self, new_norm: torch.Tensor):
        """
        v5.6: ВЕКТОРИЗОВАННЫЙ эвикт слабейшего слота.
        Без Python for-loop и .item() вызовов.
        """
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            return
        
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        if not active_mask.any():
            self._merge_similar_aggressive()
            return
        
        # Векторизованный composite score
        utils = self.slot_utility[:n_init]
        immunity = self._association_immunity[:n_init]
        age = self.slot_age[:n_init].float()
        
        # Фильтр: только ACTIVE, возраст ≥1000, иммунитет ≤0.5
        eligible = active_mask & (age >= 1000) & (immunity <= 0.5)
        if not eligible.any():
            self._merge_similar_aggressive()
            return
        
        # Score: ниже = хуже ( кандидат на эвикт)
        scores = utils + immunity * 0.5
        # Замаскируем не-eligibles бесконечным score (не выберем их)
        scores = scores.masked_fill(~eligible, float('inf'))
        
        best_victim = int(scores.argmin().item())
        best_score = float(scores[best_victim].item())
        
        if best_score == float('inf'):
            self._merge_similar_aggressive()
            return
        
        # Помечаем жертву CANDIDATE с истёкшим grace
        self.slot_status[best_victim] = self.SLOT_CANDIDATE
        self.slot_candidate_since[best_victim] = max(
            0, self.step_counter.long().item() - self.candidate_grace_steps - 1
        )
        logger.info(
            f"💀 HebbLayer[{self.layer_idx}]: слот {best_victim} помечен на эвикт "
            f"(utility={best_score:.3f})"
        )
        self._replace_expired()
        n_after = self.initialized_slots.long().item()
        if n_after < self.num_slots:
            self._create_slot(new_norm)
  
    @torch.no_grad()
    def _evict_dead_candidates(self):
        """
        v5.6: ВЕКТОРИЗОВАННЫЙ "естественный отбор" при критической заполненности (≥95%).
        Без Python for-loop — всё на тензорах.
        """
        n_init = self.initialized_slots.long().item()
        if n_init < self.num_slots:
            return
        
        step = self.step_counter.long().item()
        
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        if not active_mask.any():
            return
        
        utils = self.slot_utility[:n_init]
        immunity = self._association_immunity[:n_init]
        age = self.slot_age[:n_init].float()
        last_used = self.slot_last_used[:n_init].float()
        
        # Фильтр: ACTIVE, возраст≥500, иммунитет≤0.3
        eligible = active_mask & (age >= 500) & (immunity <= 0.3)
        if not eligible.any():
            return
        
        # Composite score: utility*0.5 + immunity*0.3 + staleness*0.2
        staleness = torch.clamp(1.0 - (step - last_used) / max(step, 1), 0.0, 1.0)
        scores = utils * 0.5 + immunity * 0.3 + staleness * 0.2
        
        # Замаскируем не-eligibles бесконечным score
        scores = scores.masked_fill(~eligible, float('inf'))
        
        # Выбираем до 5% слабейших
        n_eligible = int(eligible.sum().item())
        max_evict = max(1, n_eligible // 20)
        
        # topk по наименьшему score
        n_to_evict = min(max_evict, n_eligible)
        _, victim_indices = scores.topk(n_to_evict, largest=False)
        
        # Помечаем на эвикт
        grace_time = max(0, step - self.candidate_grace_steps - 1)
        self.slot_status[victim_indices] = self.SLOT_CANDIDATE
        self.slot_candidate_since[victim_indices] = grace_time
        
        if n_to_evict > 0:
            logger.info(
                f"💀 HebbLayer[{self.layer_idx}]: естественный отбор — "
                f"{n_to_evict} слотов помечены на эвикт"
            )
            self._replace_expired()
            n_empty = int((self.slot_status[:n_init] == self.SLOT_EMPTY).sum().item())
            if n_empty > 0:
                self._compact_with_defrag()
                self._last_merged_pairs.clear()
  
    @torch.no_grad()
    def _apply_link_based_utility_bonus(self):
        """v5.3.2: Связи между слотами повышают utility связанных концептов"""
        n_init = self.initialized_slots.long().item()
        if n_init < 4:
            return # слишком мало слотов — пропускаем
      
        tm = self.transition_matrix[:n_init, :n_init].clone()
      
        # Лёгкий decay старых переходов (чтобы свежие связи были важнее)
        steps_since = int(self.step_counter.item() - self._last_consolidation_step.item())
        decay_exp = min(steps_since, 50) # защита от взрыва
        tm.mul_(self.link_bonus_decay ** decay_exp)
      
        # Исходящие + входящие связи (степень вершины в направленном графе)
        out_degree = tm.sum(dim=1) # сколько раз этот слот предшествовал другим
        in_degree = tm.sum(dim=0) # сколько раз другие предшествовали этому
        total_links = out_degree + in_degree
      
        # Нормализация (чтобы бонус был в разумных пределах)
        if total_links.sum() > 1e-6:
            norm_links = total_links / total_links.max().clamp(min=1e-6)
        else:
            norm_links = torch.zeros_like(total_links)
      
        # Бонус пропорционален связности
        bonus = norm_links * self.link_bonus_scale
        bonus = bonus.clamp(max=self.link_bonus_max)
        
        # 🔥 v14.7: Link bonus — применяем БЕЗ adaptive scale.
        # РАНЬШЕ: bonus * (1 - util/ceiling) → 0 при util=ceiling.
        # Но progressive decay в _entropy_align_utilities УЖЕ предотвращает
        # saturation! Adaptive scale здесь только мешает — hub-слоты,
        # которые ИМЕЮТ много связей, не получают за это бонус,
        # потому что их utility уже высокая. Это противоречит логике:
        # "много связей = важный = должен иметь высокую utility".
        # Убираем adaptive scale — progressive decay сама разберётся.
        current_util = self.slot_utility[:n_init]
        # Small floor: don't add to slots already near ceiling
        near_ceiling = (current_util > 0.90).float()
        bonus = bonus * (1.0 - near_ceiling)  # Only block near-ceiling slots
      
        # Применяем только к ACTIVE слотам
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        bonus_full = torch.zeros_like(self.slot_utility[:n_init])
        bonus_full[active_mask] = bonus[active_mask]
      
        self.slot_utility[:n_init] = torch.clamp(
            self.slot_utility[:n_init] + bonus_full,
            max=self.utility_ceiling
        )
      
        if bonus.max() > 0.005:
            logger.debug(f"🔗 HebbLayer[{self.layer_idx}]: link bonus до {bonus.max():.4f}")
  
    @torch.no_grad()
    def _update_association_immunity(self):
        """v5.6: ВЕКТОРИЗОВАННЫЙ иммунитет — без Python for-loop"""
        n_init = self.initialized_slots.long().item()
        if n_init < 4:
            return
      
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        if not active_mask.any():
            return
      
        tm = self.transition_matrix[:n_init, :n_init].clone()
      
        # === ВЕКТОРИЗОВАННОЕ обновление иммунитета ===
        # Раньше: Python for-loop по всем слотам → 14с
        # Теперь: матричные операции → ~0.1с
        
        # Для каждого слота i: какие слоты с ним связаны (входящие + исходящие)
        # outgoing[i,j] = tm[i,j] > 0.05 → слот j связан с i (исходящая)
        # incoming[i,j] = tm[j,i] > 0.05 → слот j связан с i (входящая)
        associated = (tm > 0.05) | (tm.T > 0.05)  # [n_init, n_init]
        # Убираем самосвязь
        associated.fill_diagonal_(False)
        
        # Маскируем неактивные строки (не даём иммунитет от неактивных)
        active_float = active_mask.float()  # [n_init]
        associated = associated & active_mask.unsqueeze(1)  # только от активных
        
        # boost для каждого слота = immunity_boost * utility[i]
        boosts = self.immunity_boost * self.slot_utility[:n_init]  # [n_init]
        boosts = boosts * active_float  # зануляем для неактивных
        
        # Для каждого столбца j: сумма boost[i] для всех i, где associated[i,j]=True
        # Это матричное умножение: associated.T @ boosts
        immunity_delta = torch.matmul(associated.float().T, boosts)  # [n_init]
        
        self._association_immunity[:n_init] += immunity_delta
      
        # Decay иммунитета
        self._association_immunity[:n_init] *= self.immunity_decay
      
        # 🔥 v14.7: Immunity influence — без adaptive scale.
        # РАНЬШЕ: influence * (1 - util/ceiling) → 0 при util=ceiling.
        # Progressive decay в _entropy_align_utilities предотвращает saturation,
        # поэтому adaptive scale здесь не нужен — он только подавляет
        # полезный сигнал от ассоциаций для высоко-utility слотов.
        near_ceiling = (self.slot_utility[:n_init] > 0.90).float()
        influence = torch.sigmoid(self.association_weight) * self._association_immunity[:n_init]
        adaptive_influence = influence * (1.0 - near_ceiling)
        self.slot_utility[:n_init] = torch.clamp(
            self.slot_utility[:n_init] + adaptive_influence,
            min=0.0,
            max=self.utility_ceiling
        )
  
    @torch.no_grad()
    def _create_slot(self, pattern):
        """
        v5.4: Создаёт слот в первом EMPTY месте.
        - Если idx < current_init: слот был освобождён merge/evict → заполняем дыру,
          initialized_slots не трогаем (он уже включает этот индекс).
        - Если idx >= current_init: новый слот → initialized_slots растёт до idx+1.
        initialized_slots НИКОГДА не уменьшается здесь.
        """
        empty_idx = None
        for i in range(self.num_slots):
            if self.slot_status[i] == self.SLOT_EMPTY:
                empty_idx = i
                break
        if empty_idx is None:
            logger.warning(f"⚠️ HebbLayer[{self.layer_idx}]: нет свободного слота!")
            return
        idx = empty_idx
        self.patterns.data[idx] = pattern
        self.slot_utility[idx] = 0.5
        self.slot_status[idx] = self.SLOT_ACTIVE
        self.slot_age[idx] = 0
        self.slot_last_used[idx] = self.step_counter
        self.slot_usage_count[idx] = 0.0
        self.accum_sum[idx].zero_()
        self.accum_weight[idx] = 0.0
        self._association_immunity[idx] = 0.0
        self.transition_matrix[idx, :] = 0.0
        self.transition_matrix[:, idx] = 0.0
        current_init = self.initialized_slots.long().item()
        if idx >= current_init:
            # Новый слот — расширяем границу
            self.initialized_slots.fill_(idx + 1)
        # Если idx < current_init — заполняем дыру, initialized_slots не трогаем
        self.total_updates.add_(1)
        self._patterns_version.add_(1)
        self.new_slot_created_this_step.fill_(1)
        self.patterns_norm_dirty.fill_(True)
        # 🔥 v20.1: Снижен уровень логирования — слотов много, не спамим
        logger.debug(
            f"🎉 HebbLayer[{self.layer_idx}]: создан слот {idx} "
            f"(теперь {self.initialized_slots.long().item()}/{self.num_slots})"
        )
  
    @torch.no_grad()
    def _clear_new_accumulators(self):
        self.new_slot_accum_sum.zero_()
        self.new_slot_accum_weight.fill_(0.0)
        self.new_slot_steps.fill_(0)
        self._clear_residual_accumulator()
  
    @torch.no_grad()
    def _clear_main_accumulator(self):
        self.new_slot_accum_sum.zero_()
        self.new_slot_accum_weight.fill_(0.0)
        self.new_slot_steps.fill_(0)
  
    @torch.no_grad()
    def _clear_residual_accumulator(self):
        self.new_slot_accum_sum_residual.zero_()
        self.new_slot_accum_weight_residual.fill_(0.0)
        self.new_slot_steps_residual.fill_(0)
  
    @torch.no_grad()
    def _mark_candidates(self):
        """v5.3.2: CANDIDATE только при полной ёмкости + иммунитет"""
        if torch.is_grad_enabled():
            return
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            return
        step = self.step_counter.long().item()
        is_full = (n_init >= self.num_slots)
        is_full_tensor = torch.tensor(is_full, device=self.slot_status.device)
       
        # 🔥 ВЕКТОРИЗОВАННАЯ ВЕРСИЯ
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        utils = self.slot_utility[:n_init]
        immunity = self._association_immunity[:n_init]
       
        effective_thresh = self.candidate_threshold * (1.0 - 0.35 * torch.clamp(immunity, max=1.0))
        effective_thresh = torch.clamp(effective_thresh, min=0.01)
       
        to_candidate = active_mask & (utils < effective_thresh) & is_full_tensor
        self.slot_status[:n_init][to_candidate] = self.SLOT_CANDIDATE
        self.slot_candidate_since[:n_init][to_candidate] = step
       
        # Возврат из CANDIDATE в ACTIVE
        candidate_mask = (self.slot_status[:n_init] == self.SLOT_CANDIDATE)
        to_active = candidate_mask & (utils >= self.candidate_threshold)
        self.slot_status[:n_init][to_active] = self.SLOT_ACTIVE
  
    @torch.no_grad()
    def _replace_expired(self):
        """v5.6: Эвикшн только при полной ёмкости + НЕ теряем данные при отклонённой замене"""
        if torch.is_grad_enabled():
            return
        n_init = self.initialized_slots.long().item()
        if n_init == 0 or n_init < self.num_slots: # пока есть место — НЕ убиваем
            return
      
        step = self.step_counter.long().item()
        max_rep = max(1, n_init // 10)
        to_replace = []
      
        for i in range(n_init):
            if len(to_replace) >= max_rep:
                break
            st = int(self.slot_status[i])
            grace_expired = (
                st == self.SLOT_CANDIDATE and
                (step - int(self.slot_candidate_since[i])) >= self.candidate_grace_steps
            )
            if grace_expired:
                to_replace.append(i)
      
        if not to_replace:
            return
      
        w_total = float(self.new_slot_accum_weight)
        accum_available = w_total >= self.accum_min_weight
      
        if accum_available:
            new_emb = self.new_slot_accum_sum / w_total
            new_norm = F.normalize(new_emb, dim=-1) if new_emb.norm() > 1e-6 else None
        else:
            new_norm = None
      
        replaced = 0
        used_accum = False
      
        for idx in to_replace:
            if replaced >= max_rep:
                break
            replaced_with_data = False
          
            if new_norm is not None and not used_accum:
                others = [j for j in range(n_init) if j != idx and int(self.slot_status[j]) == self.SLOT_ACTIVE]
                can_place = True
                if others:
                    o_norms = self._get_patterns_norm()[others]
                    sims = torch.matmul(new_norm.unsqueeze(0), o_norms.T).squeeze(0)
                    if sims.max().item() > self.new_slot_sim_threshold:
                        can_place = False
              
                if can_place:
                    self.patterns.data[idx] = new_norm
                    self.slot_utility[idx] = 0.4
                    self.slot_status[idx] = self.SLOT_ACTIVE
                    self.slot_age[idx] = 0
                    self.slot_last_used[idx] = self.step_counter
                    self.slot_usage_count[idx] = 0.0
                    self.accum_sum[idx].zero_()
                    self.accum_weight[idx] = 0.0
                    replaced_with_data = True
                    used_accum = True
          
            # 🔥 v5.6: Если замена отклонена (can_place=False или нет new_norm),
            # НЕ уничтожаем слот! Возвращаем в ACTIVE с пониженной utility.
            # Раньше: _clear_slot(idx) → теряли данные навсегда!
            if not replaced_with_data:
                # Восстанавливаем слот как ACTIVE с пониженной utility
                # (он доказал свою бесполезность как candidate, но данные ещё могут пригодиться)
                self.slot_status[idx] = self.SLOT_ACTIVE
                self.slot_utility[idx] = max(0.01, float(self.slot_utility[idx]) * 0.3)
                logger.debug(f"♻️ HebbLayer[{self.layer_idx}]: слот {idx} восстановлен (utility понижена)")
          
            replaced += 1
      
        if used_accum:
            self._clear_main_accumulator()
      
        if replaced > 0:
            n_empty = int((self.slot_status[:self.initialized_slots.long().item()] == self.SLOT_EMPTY).sum().item())
            if n_empty > 0:
                self._compact_with_defrag()
                # 🔥 FIX: Очищаем кэш пар после дефрагментации (индексы изменились)
                self._last_merged_pairs.clear()
            self.patterns_norm_dirty.fill_(True)
            self._patterns_version.add_(1)
  
    @torch.no_grad()
    def _clear_slot(self, slot_idx: int):
        """Очищает слот и перенормализует переходы"""
        # Очистка данных слота
        self.patterns.data[slot_idx].zero_()
        self.slot_utility[slot_idx] = 0.0
        self.slot_status[slot_idx] = self.SLOT_EMPTY
        self.slot_usage_count[slot_idx] = 0.0
        self.slot_age[slot_idx] = 0
        self.accum_sum[slot_idx].zero_()
        self.accum_weight[slot_idx] = 0.0
        
        # Обнуляем переходы слота
        self.transition_matrix[slot_idx, :] = 0.0
        self.transition_matrix[:, slot_idx] = 0.0
        
        # ===========================================================
        # 🔥 ПЕРЕНОРМАЛИЗАЦИЯ пострадавших строк
        # ===========================================================
        # Находим строки, которые потеряли массу из-за удаления столбца
        # (кроме самого удалённого слота, он уже обнулён)
        row_sums = self.transition_matrix.sum(dim=1, keepdim=True)
        
        # Маска для строк с ненулевой суммой (исключаем удалённый слот)
        n_init = self.initialized_slots.long().item()
        mask = torch.arange(self.num_slots, device=self.transition_matrix.device) != slot_idx
        mask = mask & (row_sums.squeeze(-1) > 1e-5)
        
        if mask.any():
            # Перенормируем только пострадавшие строки
            self.transition_matrix[mask] = self.transition_matrix[mask] / row_sums[mask]
            
            # Логируем редко (раз в 100 очисток)
            if not hasattr(self, '_clear_slot_counter'):
                self._clear_slot_counter = 0
            self._clear_slot_counter += 1
            
            if self._clear_slot_counter % 100 == 0:
                logger.debug(f"🧹 HebbLayer[{self.layer_idx}]: перенормализовано {mask.sum().item()} строк после очистки слота {slot_idx}")
  
    @torch.no_grad()
    def _merge_similar(self):
        """v5.5: Умное слияние БЕЗ ЧЁРНОЙ ДЫРЫ слот 0 + дефрагментация"""
        if torch.is_grad_enabled():
            return
       
        n_init = self.initialized_slots.long().item()
        if n_init < 4:  # 🔥 v5.6: было n_init < 16 || n_init < num_slots//2 — слишком жёстко!
            return
        step = self.step_counter.long().item()
        if step - self._merge_cooldown_step < 50:
            return
        # 🔥 ИСПРАВЛЕНИЕ: Центрирование паттернов перед вычислением similarity
        # (без этого доминирующий слот имеет высокую similarity со всеми)
        p_norm = self._get_patterns_norm()[:n_init]
        p_centered = p_norm - p_norm.mean(dim=-1, keepdim=True)
        p_centered = F.normalize(p_centered, dim=-1, eps=1e-8)
        sim_mat = torch.matmul(p_centered, p_centered.T)
        # 🔥 v14.6: Clamp — после centering+normalize могут быть FP ошибки
        sim_mat = sim_mat.clamp(min=-1.0, max=1.0)
        upper = torch.triu(sim_mat, diagonal=1)
        pairs = (upper > self.merge_threshold).nonzero(as_tuple=False)
        if pairs.numel() == 0:
            return
        # 🔥 ОЧИЩАЕМ СТАРЫЕ ПАРЫ (оставляем последние 100)
        # deque(maxlen=100) автоматически обрезает старые элементы
        merged_info = []
        merged = set()
        for pair in pairs[:5]:
            i, j = int(pair[0]), int(pair[1])
            pair_key = tuple(sorted([i, j]))
           
            if pair_key in set(self._last_merged_pairs) or i in merged or j in merged:
                continue
               
            if int(self.slot_status[i]) != self.SLOT_ACTIVE or \
               int(self.slot_status[j]) != self.SLOT_ACTIVE:
                continue
            # 🔥 НОРМАЛИЗОВАННЫЙ СКОР
            max_utility = max(float(self.slot_utility[i]), float(self.slot_utility[j]))
            max_connections = max(float(self.transition_matrix[i].sum()), float(self.transition_matrix[j].sum()))
           
            norm_utility_i = float(self.slot_utility[i]) / max_utility if max_utility > 0 else 0
            norm_utility_j = float(self.slot_utility[j]) / max_utility if max_utility > 0 else 0
           
            norm_conn_i = float(self.transition_matrix[i].sum()) / max_connections if max_connections > 0 else 0
            norm_conn_j = float(self.transition_matrix[j].sum()) / max_connections if max_connections > 0 else 0
           
            # Комбинированный скор (60% utility, 40% связи)
            score_i = norm_utility_i * 0.6 + norm_conn_i * 0.4
            score_j = norm_utility_j * 0.6 + norm_conn_j * 0.4
            # 🔥 ЗАЩИТА ОТ ДОМИНИРОВАНИЯ СЛОТА 0
            if i == 0 and score_i - score_j < 0.2: # если преимущество < 20%
                keep, drop = j, i
            elif j == 0 and score_j - score_i < 0.2:
                keep, drop = i, j
            else:
                keep = i if score_i >= score_j else j
                drop = j if keep == i else i
            # Слияние
            self.transition_matrix[keep] += self.transition_matrix[drop]
            self.transition_matrix[:, keep] += self.transition_matrix[:, drop]
           
            rs = self.transition_matrix[keep].sum()
            if rs > 1e-4:
                self.transition_matrix[keep] /= rs
            cs = self.transition_matrix[:, keep].sum()
            if cs > 1e-4:
                self.transition_matrix[:, keep] /= cs
            self.slot_utility[keep] = max(float(self.slot_utility[i]), float(self.slot_utility[j]))
            self._clear_slot(drop)
            merged.add(i)
            merged.add(j)
            self._last_merged_pairs.append(pair_key)
           
            merged_info.append(f"{drop}→{keep} (u:{self.slot_utility[keep]:.2f})")
        if merged_info:
            self._merge_cooldown_step = step
            self._patterns_version.add_(1)
            self.patterns_norm_dirty.fill_(True)
            
            # 🔥 FIX 8: Дефрагментация при наличии дыр
            n_empty = int((self.slot_status[:self.initialized_slots.long().item()] == self.SLOT_EMPTY).sum())
            if n_empty > 0:
                self._compact_with_defrag()
                self._last_merged_pairs.clear()
  
    @torch.no_grad()
    def _decay_unused(self):
        """v5.6: ВЕКТОРИЗОВАННЫЙ decay — без Python for-loop"""
        if torch.is_grad_enabled():
            return
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            return
        is_full = (n_init >= self.num_slots)
        stale_thr = self.consolidation_interval * self.decay_interval_mult * 5
        time_since = (self.step_counter - self.slot_last_used[:n_init]).float()
        stale_mask = time_since > stale_thr
        if not stale_mask.any():
            return
        
        usage = self.slot_usage_count[:n_init]
        immunity = self._association_immunity[:n_init]
        age = self.slot_age[:n_init].float()
        
        # Слоты с нулевым usage
        zero_usage = (usage == 0.0) & stale_mask
        # Защищённые: молодые (<1000) или не полный буфер
        if is_full:
            zero_unprotected = zero_usage & (age >= 1000)
        else:
            zero_unprotected = torch.zeros_like(zero_usage)  # не эвиктим если не полный
        
        # Иммунитет защищает
        immune_mask = zero_unprotected & (immunity > 0.5)
        no_immune_mask = zero_unprotected & (immunity <= 0.5)
        
        # Применяем decay векторизованно
        if immune_mask.any():
            decay_immune = self.decay_factor_new * (1.0 - 0.3 * immunity)
            self.slot_utility[:n_init][immune_mask] *= decay_immune[immune_mask]
        
        if no_immune_mask.any():
            self.slot_utility[:n_init][no_immune_mask] *= self.decay_factor_new
        
        # Слоты с ненулевым usage
        nonzero_stale = stale_mask & (usage > 0.0)
        if nonzero_stale.any():
            self.slot_utility[:n_init][nonzero_stale] *= self.decay_factor
  
    @torch.no_grad()
    def _compact_with_defrag(self):
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            return
        
        alive = [i for i in range(n_init)
                if int(self.slot_status[i]) != self.SLOT_EMPTY]
        
        if len(alive) == n_init:
            return
        
        # Сохраняем старую матрицу
        old_tm = self.transition_matrix.clone()
        
        # Копируем данные слотов
        for new_i, old_i in enumerate(alive):
            if new_i == old_i:
                continue
            self.patterns.data[new_i] = self.patterns.data[old_i].clone()
            self.slot_utility[new_i] = self.slot_utility[old_i]
            self._association_immunity[new_i] = self._association_immunity[old_i]
            self.slot_status[new_i] = self.slot_status[old_i]
            self.slot_candidate_since[new_i] = self.slot_candidate_since[old_i]
            self.slot_usage_count[new_i] = self.slot_usage_count[old_i]
            self.slot_age[new_i] = self.slot_age[old_i]
            self.slot_last_used[new_i] = self.slot_last_used[old_i]
            self.accum_sum[new_i] = self.accum_sum[old_i].clone()
            self.accum_weight[new_i] = self.accum_weight[old_i]
        
        # Очищаем хвост
        tail_start = len(alive)
        for i in range(tail_start, n_init):
            self._clear_slot(i)
            self.slot_candidate_since[i] = 0
        
        # ===========================================================
        # 🔥 БАГ 9: O(n²) → тензорная индексация
        # ===========================================================
        if len(alive) > 1:
            alive_t = torch.tensor(alive, device=self.transition_matrix.device, dtype=torch.long)
            # Векторизованное копирование подматрицы
            self.transition_matrix[:len(alive), :len(alive)] = old_tm[alive_t][:, alive_t]
        else:
            self.transition_matrix.zero_()
        
        self.initialized_slots.fill_(len(alive))
        self.prev_idx_valid.fill_(False)
  
    @torch.no_grad()
    def _update_stdp(self, best_idx, write_gate):
        """🔥 ARCH-4: STDP только для ACTIVE→ACTIVE переходов"""
        curr_n = len(best_idx)
        n_write = min(curr_n, self.prev_best_idx.shape[0])
      
        n_init = self.initialized_slots.long().item()
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
      
        if self.prev_idx_valid.item():
            prev_n = int(self.prev_batch_size)
            n = min(prev_n, curr_n, n_write)
            if n > 0:
                prev = self.prev_best_idx[:n]
                curr = best_idx[:n]
                w = write_gate.squeeze(-1)[:n].float()
              
                # 🔥 Фильтр ACTIVE→ACTIVE
                prev_active = active_mask[prev]
                curr_active = active_mask[curr]
                valid = prev_active & curr_active
              
                if valid.any():
                    p = prev[valid]
                    c = curr[valid]
                    weff = w[valid] * self.stdp_lr
                    
                    # 🔥 ДОПОЛНИТЕЛЬНАЯ ЗАЩИТА: проверяем индексы
                    p_clamped = torch.clamp(p, 0, self.num_slots - 1)
                    c_clamped = torch.clamp(c, 0, self.num_slots - 1)
                    lin = (p_clamped * self.num_slots + c_clamped).long()
                    
                    # 🔥 FIX 7: безопасный in-place на view
                    flat_tm = self.transition_matrix.view(-1)
                    flat_tm.index_add_(0, lin, weff.to(self.transition_matrix.dtype))
                    
                    for ri in torch.unique(p_clamped):
                        row = self.transition_matrix[ri]
                        rs = row.sum()
                        if rs > 1e-4:
                            self.transition_matrix[ri] = row / rs
      
        self.prev_best_idx[:n_write] = best_idx[:n_write]
        self.prev_write_gate[:n_write] = write_gate.squeeze(-1)[:n_write]
        self.prev_batch_size.fill_(curr_n)
        self.prev_idx_valid.fill_(True)
        
    @torch.no_grad()
    def load_state_dict(self, state_dict, strict=True, assign=False):
        """
        🔥 v5.5: Авто-расширение слотов + FIX для квадратных матриц (transition_matrix).
        Поддерживает расширение:
        - Тензоров [N, ...] → [M, ...] (паттерны, utility, статусы)
        - Квадратных матриц [N, N] → [M, M] (transition_matrix)
        """
        current_slots = self.num_slots
        device = self.patterns.device
        fixed_state_dict = {}
        
        for key, param in state_dict.items():
            if not isinstance(param, torch.Tensor):
                fixed_state_dict[key] = param
                continue

            # 🔥 FIX: Явная проверка None вместо 'or'
            target = self._buffers.get(key, None)
            if target is None:
                target = self._parameters.get(key, None)
                
            if target is None:
                fixed_state_dict[key] = param
                continue

            target_shape = target.shape
            param_shape = param.shape

            if target_shape == param_shape:
                fixed_state_dict[key] = param
                continue

            # 1. Расширение по первому измерению [N, D] → [M, D]
            needs_expansion_1d = (
                len(target_shape) == len(param_shape) and
                param_shape[0] < current_slots and
                target_shape[0] == current_slots and
                target_shape[1:] == param_shape[1:]
            )

            if needs_expansion_1d:
                new_param = torch.zeros(target_shape, dtype=target.dtype, device=device)
                old_n = param_shape[0]
                new_param[:old_n] = param.to(device)
                fixed_state_dict[key] = new_param
                logger.info(f"📦 HebbLayer[{self.layer_idx}]: расширен {key} {param_shape} → {target_shape}")
                continue

            # 2. 🔥 Расширение квадратных матриц [N, N] → [M, M]
            needs_expansion_sq = (
                len(target_shape) == 2 and len(param_shape) == 2 and
                param_shape[0] == param_shape[1] and
                target_shape[0] == target_shape[1] and
                param_shape[0] < target_shape[0] and
                target_shape[0] == current_slots
            )

            if needs_expansion_sq:
                new_param = torch.zeros(target_shape, dtype=target.dtype, device=device)
                old_n = param_shape[0]
                # Копируем старые связи в левый верхний угол
                new_param[:old_n, :old_n] = param.to(device)
                fixed_state_dict[key] = new_param
                logger.info(f"📦 HebbLayer[{self.layer_idx}]: расширена матрица {key} {param_shape} → {target_shape}")
                continue

            # Несовпадение, которое нельзя исправить
            fixed_state_dict[key] = param
            if target_shape != param_shape:
                logger.warning(f"⚠️ HebbLayer[{self.layer_idx}]: несовпадение {key} {param_shape} vs {target_shape} (не расширено)")

        if "patterns" in fixed_state_dict:
            self.patterns_norm_dirty.fill_(True)

        return super().load_state_dict(fixed_state_dict, strict=strict, assign=assign)
 
# ================================================================
# TEMPORAL DISCOUNT
# ================================================================
    @torch.no_grad()
    def _decay_transition_matrix(self):
        """Temporal Discount: старые слабые связи забываются быстрее"""
        if not self.use_temporal_decay or self.patterns_frozen.item():
            return

        # 🔥 FIX 5: Убрана двойная проверка интервала
        n_init = self.initialized_slots.long().item()
        if n_init < 2:
            return

        tm = self.transition_matrix[:n_init, :n_init].clone()

        strength = torch.clamp(tm / (self.decay_protect_threshold + 1e-8), 0.0, 1.0)
        effective_decay = self.transition_decay ** (1.0 - strength * 0.92)

        self.transition_matrix[:n_init, :n_init] = tm * effective_decay
        self.transition_matrix[:n_init, :n_init].masked_fill_(
            self.transition_matrix[:n_init, :n_init] < 1e-5, 0.0
        )

        logger.debug(f"🕒 HebbLayer[{self.layer_idx}]: temporal decay applied")
 
# ================================================================
# ПУБЛИЧНЫЕ МЕТОДЫ
# ================================================================
    def consolidate_now(self):
        if not self.patterns_frozen.item():
            with torch.no_grad():
                self._consolidate()
                self._consolidate_new_slot()
                self._merge_similar()
                self._decay_unused()
                self._mark_candidates()
                self._replace_expired()
  
    def freeze_patterns(self):
        self.patterns_frozen.fill_(True)
        self.prev_idx_valid.fill_(False)
        with torch.no_grad():
            self.accum_sum.zero_()
            self.accum_weight.zero_()
            self._clear_new_accumulators()
  
    def unfreeze_patterns(self):
        self.patterns_frozen.fill_(False)
  
    def is_patterns_frozen(self):
        return bool(self.patterns_frozen.item())
  
    def _is_meta(self):
        return self.patterns.device.type == 'meta'
  
    def _get_patterns_norm(self):
        if self.patterns_norm_dirty.item():
            self.patterns_norm_cache = F.normalize(self.patterns.detach(), dim=-1)
            self.patterns_norm_dirty.fill_(False)
        return self.patterns_norm_cache
  
    def _get_temperature(self):
        if self._is_meta():
            return torch.tensor(2.0, device='meta')
        temp = torch.exp(self.temperature_logit.clamp(-2.0, 2.0)).clamp(0.5, 4.0)
        temp = torch.nan_to_num(temp, nan=2.0, posinf=4.0, neginf=0.5)
        return torch.clamp(temp, 0.5, 8.0)

    def _multi_head_hebb_attention(self, query_vec, active_patterns, n_init, slot_active, temperature):
        """
        Multi-head Hebb Attention.
        query_vec: [B, D] (уже нормализованный)
        active_patterns: [n_init, D]
        Возвращает: combined [B, D], attn_weights_mean [B, n_init]
        """
        if not self.use_multihead:
            # fallback на старый single-head (полная совместимость)
            similarity = torch.matmul(query_vec, active_patterns.T)
            if not slot_active.all():
                similarity = similarity.masked_fill((~slot_active).unsqueeze(0), -30000.0)
            scaled = similarity / temperature.clamp(min=1e-8)
            attn_weights = F.softmax(torch.nan_to_num(scaled, nan=0.0), dim=-1)
            combined = torch.matmul(attn_weights, active_patterns)
            return combined, attn_weights

        B, D = query_vec.shape
        H, Dh = self.n_heads, self.head_dim

        # [B, D] -> [B, H, Dh]
        q = self.query_proj(query_vec).view(B, H, Dh)
        # [n_init, D] -> [n_init, H, Dh]
        k = self.key_proj(active_patterns).view(n_init, H, Dh)

        # Similarity per head
        sim = torch.einsum('bhd,nhd->bhn', q, k) / (Dh ** 0.5)   # [B, H, n_init]

        if not slot_active.all():
            sim = sim.masked_fill((~slot_active).view(1, 1, -1), -30000.0)

        sim = sim / temperature.clamp(min=1e-8)
        attn = F.softmax(torch.nan_to_num(sim, nan=0.0), dim=-1)  # [B, H, n_init]

        # Weighted sum
        v = k.permute(1, 0, 2)                                    # [H, n_init, Dh]
        attn_t = attn.permute(1, 0, 2)                            # [H, B, n_init]
        head_out = torch.bmm(attn_t, v)                           # [H, B, Dh]
        head_out = head_out.permute(1, 0, 2).contiguous().view(B, D)

        combined = self.out_proj(head_out)

        # Для статистики/STDP/best_idx возвращаем усреднённые веса
        attn_weights_mean = attn.mean(dim=1)                      # [B, n_init]

        return combined, attn_weights_mean
        
    @torch.no_grad()
    def analyze_transitions(self):
        """Анализирует качество связей между слотами в Hebb"""
        n_init = self.initialized_slots.long().item()
        if n_init < 2:
            logger.info(f"🔗 HebbLayer[{self.layer_idx}]: недостаточно слотов для анализа")
            return {
                'density': 0.0,
                'mean_strength': 0.0,
                'entropy': 0.0,
                'non_zero': 0,
                'total': 0,
                'active_slots': 0
            }
       
        # 🔥 ИСПРАВЛЕНИЕ: берём ТОЛЬКО активные слоты
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        active_indices = torch.where(active_mask)[0]
       
        if len(active_indices) < 2:
            return {
                'density': 0.0,
                'mean_strength': 0.0,
                'entropy': 0.0,
                'non_zero': 0,
                'total': 0,
                'active_slots': len(active_indices)
            }
       
        # Матрица переходов для активных слотов
        tm = self.transition_matrix[:n_init, :n_init]
        trans = tm[active_indices][:, active_indices]
       
        non_zero = (trans > 0.01).sum().item()
        total = len(active_indices) ** 2
        density = non_zero / total if total > 0 else 0
       
        if non_zero > 0:
            mean_strength = trans[trans > 0.01].mean().item()
        else:
            mean_strength = 0.0
       
        # Энтропия распределений
        row_sums = trans.sum(dim=1, keepdim=True) + 1e-8
        probs = trans / row_sums
        valid_rows = row_sums.squeeze() > 0.01
        if valid_rows.any():
            entropy = -(probs[valid_rows] * (probs[valid_rows] + 1e-10).log()).sum(dim=1).mean().item()
        else:
            entropy = 0.0
       
        logger.info(f"🔗 HebbLayer[{self.layer_idx}]: плотность={density:.4f} ({non_zero}/{total}), "
                    f"средняя сила={mean_strength:.3f}, энтропия={entropy:.3f}")
       
        return {
            'density': density,
            'mean_strength': mean_strength,
            'entropy': entropy,
            'non_zero': non_zero,
            'total': total,
            'active_slots': len(active_indices)
        }
    
    @torch.no_grad()
    def show_hubs(self, top_k=5):
        """Показывает самые связные слоты (хабы) в Hebb"""
        n_init = self.initialized_slots.long().item()
        if n_init == 0:
            logger.info(f"🌟 HebbLayer[{self.layer_idx}]: нет активных слотов")
            return []
       
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        if not active_mask.any():
            logger.info(f"🌟 HebbLayer[{self.layer_idx}]: нет активных слотов")
            return []
       
        # 🔥 ИСПРАВЛЕНИЕ: обрезаем матрицу до n_init x n_init
        tm = self.transition_matrix[:n_init, :n_init]
       
        threshold = 0.01
        in_degree = (tm > threshold).sum(dim=0).float() # [n_init]
        out_degree = (tm > threshold).sum(dim=1).float() # [n_init]
        total_degree = in_degree + out_degree # [n_init] - теперь одинаково!
       
        # Маскируем неактивные слоты
        total_degree[~active_mask] = -1
       
        k = min(top_k, active_mask.sum().item())
        if k == 0:
            return []
       
        values, indices = torch.topk(total_degree, k)
       
        logger.info(f"🌟 HebbLayer[{self.layer_idx}] Топ-{k} хабов:")
        hubs_info = []
        for i, (idx, val) in enumerate(zip(indices.tolist(), values.tolist())):
            utility = float(self.slot_utility[idx])
            age = int(self.slot_age[idx])
            usage = float(self.slot_usage_count[idx])
            immunity = float(self._association_immunity[idx]) if hasattr(self, '_association_immunity') else 0.0
           
            # Эмодзи для типа слота
            if immunity > 0.5:
                type_emoji = "🛡️" # защищённый
            elif utility > 0.8:
                type_emoji = "👑" # король
            elif utility > 0.5:
                type_emoji = "🟢" # активный
            else:
                type_emoji = "🟡" # слабый
           
            logger.info(f" #{i+1}: {type_emoji} слот {idx}, связей={int(val)}, "
                       f"utility={utility:.3f}, age={age}, использований={int(usage)}")
           
            hubs_info.append({
                'slot': idx,
                'connections': int(val),
                'utility': utility,
                'age': age,
                'usage': usage,
                'immunity': immunity,
                'type_emoji': type_emoji
            })
       
        return hubs_info
        
    @torch.no_grad()
    def analyze_network(self):
        """Комплексный анализ сети связей в Hebb"""
        n_init = self.initialized_slots.long().item()
        if n_init < 2:
            return {}
       
        active_mask = (self.slot_status[:n_init] == self.SLOT_ACTIVE)
        active_indices = torch.where(active_mask)[0]
       
        if len(active_indices) < 2:
            return {}
       
        # 🔥 ИСПРАВЛЕНИЕ: работаем ТОЛЬКО с матрицей размера n_init x n_init
        tm = self.transition_matrix[:n_init, :n_init]
       
        threshold = 0.01
        in_degree = (tm > threshold).sum(dim=0).float() # [n_init]
        out_degree = (tm > threshold).sum(dim=1).float() # [n_init]
       
        # Основные метрики
        trans_stats = self.analyze_transitions()
        hubs = self.show_hubs(top_k=3)
       
        # 🔥 ИСПРАВЛЕНИЕ: все тензоры должны быть одинакового размера [n_init]
        in_zero = (in_degree == 0) # [n_init]
        out_zero = (out_degree == 0) # [n_init]
       
        # Изолированные слоты (нет связей) - используем ПОЭЛЕМЕНТНОЕ И
        isolated_mask = active_mask & in_zero & out_zero # все три [n_init]
        isolated_count = isolated_mask.sum().item()
       
        # Мосты - слоты с высокой связностью
        betweenness = in_degree * out_degree # [n_init]
        median_val = betweenness[active_mask].median() if active_mask.any() else 0
        bridges_mask = active_mask & (betweenness > median_val)
        bridge_count = bridges_mask.sum().item()
       
        logger.info(f"🌐 HebbLayer[{self.layer_idx}] СЕТЬ: "
                    f"активных={len(active_indices)}, "
                    f"изолированных={isolated_count}, "
                    f"мостов={bridge_count}, "
                    f"плотность={trans_stats['density']:.4f}")
       
        return {
            'active_count': len(active_indices),
            'isolated_count': isolated_count,
            'bridge_count': bridge_count,
            'density': trans_stats['density'],
            'entropy': trans_stats['entropy'],
            'hubs': hubs
        }
  
    def log_init(self, total_layers=None):
        if self._is_meta() or self.layer_idx != 0:
            return
        # Обновляем total_layers если передан (для retroactive init)
        if total_layers is not None and self.total_layers is None:
            self.total_layers = total_layers
        n = self.total_layers or total_layers or "?"
        logger.info(f"🧠 TemporalHebbLayer v5.4: {n} слоёв × {self.num_slots} слотов")
   
    def get_stats(self):
        if self._is_meta():
            return self._fallback_stats()
        n_init = self.initialized_slots.long().item()
        n_active = int((self.slot_status[:n_init] == self.SLOT_ACTIVE).sum().item()) if n_init > 0 else 0
        n_cand = int((self.slot_status[:n_init] == self.SLOT_CANDIDATE).sum().item()) if n_init > 0 else 0
        n_dead = int((self.slot_status[:n_init] == self.SLOT_EMPTY).sum().item()) if n_init > 0 else 0
        
        top_transitions = []
        transition_nonzero_ratio = 0.0
        transition_mean_strength = 0.0
        
        if n_init > 1:
            tm = self.transition_matrix[:n_init, :n_init]
            
            # 🔥 Метрики плотности и силы связей
            non_zero_mask = tm > 1e-4
            total_cells = n_init * n_init
            non_zero_count = non_zero_mask.sum().item()
            transition_nonzero_ratio = non_zero_count / total_cells if total_cells > 0 else 0.0
            
            if non_zero_count > 0:
                transition_mean_strength = tm[non_zero_mask].mean().item()
            
            # Топ переходов
            flat_vals, flat_idx = tm.reshape(-1).topk(min(3, tm.numel()))
            for v, idx in zip(flat_vals.tolist(), flat_idx.tolist()):
                i, j = divmod(idx, n_init)
                if v > 1e-4:
                    top_transitions.append((i, j, round(v, 4)))
        
        temp_val = self._get_temperature()
        if isinstance(temp_val, torch.Tensor):
            temp_val = temp_val.detach().cpu().item()
        
        # 🔥 Multi-head метрики
        use_multihead = hasattr(self, 'use_multihead') and self.use_multihead
        n_heads = self.n_heads if use_multihead else 1
        
        return {
            "layer_idx": self.layer_idx,
            "total_layers": self.total_layers,
            "depth_ratio": round(int(self.layer_idx) / max((self.total_layers or 1) - 1, 1), 3)
                                if self.layer_idx != "?" else None,
            "initialized": n_init,
            "active_slots": n_active,
            "total_slots": self.num_slots,
            "candidate_slots": n_cand,
            "dead_slots": n_dead,
            "frozen": bool(self.patterns_frozen.item()),
            "total_updates": int(self.total_updates.item()),
            "total_reads": int(self.total_reads.item()),
            "forward_calls": int(self._forward_calls.item()),  # 🔥 v14.3: Диагностика
            "avg_usage": float(self.slot_usage_count[:n_init].mean()) if n_init > 0 else 0.0,
            "utility_mean": float(self.slot_utility[:n_init].mean()) if n_init > 0 else 0.0,
            "utility_max": float(self.slot_utility[:n_init].max()) if n_init > 0 else 0.0,
            "temperature": temp_val,
            "memory_scale": float(self.memory_scale.item()),
            "accum_pending": int(self._accum_pending_snapshot.item()),
            "accum_now": int((self.accum_weight[:n_init] > 0).sum().item()) if n_init > 0 else 0,
            "new_slot_accum_weight": float(self.new_slot_accum_weight),
            "new_slot_accum_weight_residual": float(self.new_slot_accum_weight_residual),
            "new_slot_present": 1 if float(self.new_slot_accum_weight) > 0 else 0,
            "new_slot_present_residual": 1 if float(self.new_slot_accum_weight_residual) > 0 else 0,
            "new_slot_steps": int(self.new_slot_steps),
            "new_slot_steps_residual": int(self.new_slot_steps_residual),
            "top_transitions": top_transitions,
            "step": self.step_counter.long().item(),
            "aux_loss": float(self.aux_loss.item()),
            "last_query_norm": float(self._last_hebb_query.norm().item()),
            "patterns_version": int(self._patterns_version.item()),
            "last_surprise_used": float(self.last_surprise_used),
            "new_slot_sim_threshold": float(self.new_slot_sim_threshold),
            # v4.0: метрика доминирования
            "dominant_share_ema": float(self._dominant_share_ema.item()),
            # v5.3.2: иммунитет
            "avg_immunity": float(self._association_immunity[:n_init].mean()) if n_init > 0 else 0.0,
            "max_immunity": float(self._association_immunity[:n_init].max()) if n_init > 0 else 0.0,
            "association_weight": float(torch.sigmoid(self.association_weight).item()),
            # 🔥 НОВЫЕ МЕТРИКИ ПЕРЕХОДОВ
            "transition_nonzero_ratio": transition_nonzero_ratio,
            "transition_mean_strength": transition_mean_strength,
            # 🔥 MULTI-HEAD МЕТРИКИ
            "multihead_enabled": use_multihead,
            "n_heads": n_heads,
        }
  
    def _fallback_stats(self):
        return {
            "layer_idx": self.layer_idx,
            "initialized": 0, "active_slots": 0, "candidate_slots": 0, "dead_slots": 0,
            "total_slots": getattr(self, 'num_slots', 0),
            "frozen": False, "total_updates": 0, "total_reads": 0,
            "avg_usage": 0.0, "utility_mean": 0.0, "utility_max": 0.0,
            "temperature": 2.0, "memory_scale": 0.1,
            "accum_pending": 0, "accum_now": 0,
            "new_slot_accum_weight": 0.0, "new_slot_accum_weight_residual": 0.0,
            "new_slot_present": 0, "new_slot_present_residual": 0,
            "new_slot_steps": 0, "new_slot_steps_residual": 0,
            "top_transitions": [], "step": 0, "aux_loss": 0.0,
            "last_query_norm": 0.0, "patterns_version": 0,
            "last_surprise_used": 0.0, "new_slot_sim_threshold": 0.85,
            "dominant_share_ema": 0.0,
            "avg_immunity": 0.0, "max_immunity": 0.0, "association_weight": 0.5,
            # 🔥 НОВЫЕ МЕТРИКИ ПЕРЕХОДОВ
            "transition_nonzero_ratio": 0.0,
            "transition_mean_strength": 0.0,
            # 🔥 MULTI-HEAD МЕТРИКИ
            "multihead_enabled": False,
            "n_heads": 1,
        }

# ===================================================================
# 🌐 META HEBB LAYER — Иерархическая мета-память
# ===================================================================
class MetaHebbLayer(nn.Module):
    """
    Иерархический мета-слой над всеми TemporalHebbLayer.
    Собирает "лучшие" паттерны из каждого слоя и строит абстрактные концепты.
    """
    def __init__(self, config, hebb_layers: list, meta_slots: int = 64, **kwargs):
        super().__init__()
        self.dim = config.n_embd
        self.n_layers = len(hebb_layers)
        self.meta_slots = meta_slots
        self.meta_dim = self.dim  # ← Оставляем ту же размерность
        
        # 🔥 Читаем параметры из config
        self.meta_lr = getattr(config, 'meta_hebb_lr', 0.001)
        self.meta_coef = getattr(config, 'meta_hebb_coef', 0.01)
        self.meta_num_heads = getattr(config, 'meta_hebb_num_heads', 8)
        self.repulsion_coef = getattr(config, 'meta_hebb_repulsion_coef', 0.005)  # v16.0: 0.2→0.005 (в loss, не прямо)
        
        # Храним как обычный Python list (НЕ nn.ModuleList!)
        # Эти слои уже зарегистрированы в родительской модели (ThaliaModel.hebb_layers),
        # поэтому НЕ должны повторно регистрироваться здесь — иначе save_pretrained
        # падает с ошибкой shared tensors (одни и те же тензоры под двумя путями
        # в state_dict: hebb_layers.X.* и meta_hebb.hebb_layers.X.*).
        # .to(device) и .parameters() работают через родительскую модель.
        self.hebb_layers = list(hebb_layers)
        
        # 🔥 Агрегатор сигналов - БЕЗ изменения размерности
        self.layer_aggregator = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )
        
        # Мета-паттерны
        self.register_buffer("meta_patterns", torch.zeros(meta_slots, self.dim))
        self.register_buffer("meta_utility", torch.zeros(meta_slots))
        self.register_buffer("meta_initialized", torch.tensor(0, dtype=torch.long))
        self.register_buffer("meta_accum_sum", torch.zeros(meta_slots, self.dim))
        self.register_buffer("meta_accum_weight", torch.zeros(meta_slots))
        self.register_buffer("new_meta_accum", torch.zeros(self.dim))
        self.register_buffer("new_meta_weight", torch.tensor(0.0))
        self.register_buffer("meta_step", torch.tensor(0, dtype=torch.long))
        
        # Гиперпараметры
        self.meta_merge_threshold = 0.92
        # 🔥 v14.6: СНИЖЕНЫ пороги для быстрого заполнения мета-пространства.
        # При 33/64 слотах meta_min_accum=5.0 был слишком высок — сигнал
        # не успевал накопить 5.0 весов до следующего вызова _update_meta.
        # meta_decay=0.998 → за 5 вызовов utility падает на 1%.
        # При 12 слоях × 1 вызов/слой = 12 вызовов _update_meta за forward.
        # Слот с 1 попаданием из 12: accum_weight=1, нужно 5 → долго.
        # 🔥 v14.7: ЕЩЁ НИЖЕ пороги — при 33/64 нужен быстрый рост!
        # 🔥 v16.0: СНИЖЕНЫ пороги для MetaHebb
        # ПРОБЛЕМА v15.1: meta_min_accum=2.0, но вес=1.0 → слоты НЕ обновляются!
        # При 12 слоях × 1 вызов/слой = 12 вызовов _update_meta за forward.
        # Слот с 1 попаданием: accum_weight=1.0, нужно 2.0 → НИКОГДА.
        # meta_decay=0.995 слишком сильный — utility сжирается за 30 шагов.
        # РЕШЕНИЕ: meta_min_accum=1.0, meta_decay=0.998, noise=0.20.
        self.meta_min_accum = 1.0  # 🔥 v16.0: было 2.0 — слоты не обновлялись!
        self.meta_decay = 0.9995   # 🔥 v21.0: было 0.998 — слишком быстро убивало utility! В 4 раза медленнее
        self.meta_scale = nn.Parameter(torch.tensor(0.05))
        
        # 🔥 Проекция мета-пространства обратно
        self.meta_to_hidden = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.xavier_uniform_(self.meta_to_hidden.weight, gain=0.1)
        
        # 🔥 Используем buffer-ы для хранения скалярных значений
        self.register_buffer("last_loss", torch.tensor(0.0))
        self.register_buffer("last_sim_mean", torch.tensor(0.0))

        self.register_buffer("_last_meta_loss_tensor", torch.tensor(0.0)) 
        
        logger.info(f"🌐 MetaHebbLayer инициализирован: {self.n_layers} hebb-слоёв → {meta_slots} мета-слотов, "
                   f"dim={self.dim}, lr={self.meta_lr}, coef={self.meta_coef}, heads={self.meta_num_heads}, "
                   f"repulsion_coef={self.repulsion_coef}, min_accum={self.meta_min_accum}, decay={self.meta_decay}")

    @torch.no_grad()
    def _get_layer_signal(self, use_weighted: bool = True, top_k: int = 3):
        """Собирает сигналы из Hebb слоёв.
        
        🔥 v14.7: NOISE INJECTION для разнообразия мета-сигналов.
        
        ПРОБЛЕМА v14.6: даже с TOP-1 + RANDOM (70/30), сигналы
        из 12 слоёв УСРЕДНЯЛИСЬ через mean-pooling → avg_sim=0.955.
        Все мета-слоты получали похожие сигналы → stagnation на 33/64.
        
        РЕШЕНИЕ v14.7: 
        1. RANDOM-ONLY для нижних слоёв (синтаксис → разнообразие)
        2. TOP-1 для верхних слоёв (семантика → стабильность)
        3. NOISE INJECTION: +5% гауссов шум перед нормализацией
           → КАЖДЫЙ мета-сигнал уникален → avg_sim снижается
        """
        signals = []
        
        for layer in self.hebb_layers:
            if layer._is_meta():
                continue
            
            n_init = int(layer.initialized_slots.item())
            if n_init == 0:
                continue
            
            active_mask = (layer.slot_status[:n_init] == layer.SLOT_ACTIVE)
            if not active_mask.any():
                continue
            
            active_indices = active_mask.nonzero(as_tuple=False).squeeze(-1)
            if len(active_indices) == 0:
                continue
            
            # 🔥 v14.7: РАЗНЫЕ стратегии по глубине слоя
            layer_id = int(layer.layer_idx) if layer.layer_idx != "?" else 6
            is_deep = layer_id >= 8  # Верхние слои → стабильность
            
            if is_deep:
                # Верхние слои: TOP-1 (семантически значимые)
                utils = layer.slot_utility[:n_init].clone()
                utils[~active_mask] = -1.0
                top_idx = int(utils.argmax().item())
                signal = layer.patterns[top_idx].detach()
            else:
                # Нижние слои: RANDOM (синтаксическое разнообразие)
                if len(active_indices) > 1:
                    rand_local = torch.randint(0, len(active_indices), (1,)).item()
                    rand_idx = int(active_indices[rand_local].item())
                    signal = layer.patterns[rand_idx].detach()
                else:
                    signal = layer.patterns[active_indices[0]].detach()
            
            # 🔥 v21.0: Снижен шум с 0.20 до 0.08!
            # 20% шум ломал косинусное сходство — вектор переставал быть похожим
            # на сам себя → слоты не усиливались, а пересоздавались каждые 500 шагов.
            # 0.08 даёт достаточно разнообразия без разрушения сигнала.
            noise = torch.randn_like(signal) * 0.08
            signal = signal + noise
            signal = F.normalize(signal, dim=-1)
            signals.append(signal.detach())
        
        if not signals:
            return None
        
        # 🔥 v14.7: STOCHASTIC pooling — вместо mean берём случайную
        # комбинацию. Mean "размывает" сигналы → всё похоже.
        if len(signals) > 3:
            # Выбираем 4-6 случайных слоёв вместо всех 12
            n_pick = min(len(signals), torch.randint(4, min(7, len(signals)+1), (1,)).item())
            indices = torch.randperm(len(signals))[:n_pick]
            picked = [signals[i] for i in indices.tolist()]
            return torch.stack(picked).mean(dim=0)
        
        return torch.stack(signals).mean(dim=0)
    
    @torch.no_grad()
    def _update_meta(self, signal: torch.Tensor):
        signal_norm = F.normalize(signal, dim=-1)
        n = self.meta_initialized.long().item()

        # 🔥 Decay ВСЕГДА применяется — доминирующий слот не растёт бесконечно
        if n > 0:
            # 🔥 v14.7: ПРОГРЕССИВНЫЙ decay — чем выше utility, тем сильнее
            # Как в Hebb-слоях: предотвращает saturation мета-utility.
            meta_util_ratio = (self.meta_utility[:n] / 0.95).clamp(min=0.0, max=1.0)
            meta_decay_rates = self.meta_decay - 0.005 * meta_util_ratio.pow(2)
            self.meta_utility[:n] = self.meta_utility[:n] * meta_decay_rates

        if n > 0:
            meta_norm = F.normalize(self.meta_patterns[:n], dim=-1)
            
            # 🔥 Центрирование сигнала и мета-паттернов
            signal_centered = signal_norm - signal_norm.mean()
            signal_centered = F.normalize(signal_centered, dim=-1, eps=1e-8)
            
            meta_centered = meta_norm - meta_norm.mean(dim=-1, keepdim=True)
            meta_centered = F.normalize(meta_centered, dim=-1, eps=1e-8)
            
            sim = torch.matmul(signal_centered.unsqueeze(0), meta_centered.T).squeeze(0)
            # 🔥 v14.7: Clamp — FP errors могут дать sim>1.0
            sim = sim.clamp(min=-1.0, max=1.0)
            
            # 🔥 v16.0: УСИЛЕННЫЙ POPULARITY PENALTY — двойной как в Centroid
            # ПРОБЛЕМА v14.7: penalty=0.5*(share^0.5) при share=0.5 давал 0.35 —
            # доминирующий слот всё ещё побеждал. Топ-3 мета-слота имеют
            # utility 0.297/0.292/0.287 — почти одинаковые, но 1 слот мог расти.
            if n > 1:
                total_util = self.meta_utility[:n].sum().clamp(min=0.01)
                utility_share = self.meta_utility[:n] / total_util
                linear_penalty = 0.3 * utility_share
                superlinear_penalty = 0.7 * (utility_share ** 2.0)
                penalty = linear_penalty + superlinear_penalty
                sim = sim - penalty
            
            best_sim, best_idx = sim.max(dim=0)
            best_idx = int(best_idx.item())

            # 🔥 v15.1:_attach thresholds адаптированы под 15% шум!
            # ПРОБЛЕМА v14.9: 15% шум + attach_threshold 0.93 = сигналы
            # ПОЧТИ НИКОГДА не преодолевают барьер → meta_accum_weight не
            # растёт → utility boost не срабатывает → decay сжирает utility
            # → мёртвое равновесие на utility ~0.2 (64/64 заполнены).
            # 15% шум снижает cosine на ~0.10-0.15. Порог должен быть ниже
            # максимально возможного similarity после шума (~0.85-0.90).
            fill_ratio = n / self.meta_slots
            if fill_ratio < 0.5:
                attach_threshold = 0.75  # Много места — легко прикрепляем
            elif fill_ratio < 0.7:
                attach_threshold = 0.80
            elif fill_ratio < 0.85:
                attach_threshold = 0.82  # 🔥 v21.0: снижен с 0.85 — чаще усиливаем, а не создаём новые
            else:
                # 🔥 v21.0: снижен с 0.88 до 0.84!
                # При сниженном шуме (0.08 вместо 0.20) cosine почти не искажается,
                # но при 64 слотах сигнал часто пролетает мимо — снижаем порог,
                # чтобы слоты чаще сливались, а не плодились новые.
                attach_threshold = 0.84

            if best_sim > attach_threshold:
                self.meta_accum_sum[best_idx].add_(signal)
                self.meta_accum_weight[best_idx].add_(1.0)

                if self.meta_accum_weight[best_idx] >= self.meta_min_accum:
                    mean_sig = self.meta_accum_sum[best_idx] / self.meta_accum_weight[best_idx]
                    # 🔥 v14.7: meta_lr увеличен с 0.01 до 0.03 —
                    # быстрее адаптация паттерна к новым сигналам
                    self.meta_patterns[best_idx].lerp_(F.normalize(mean_sig, dim=-1), 0.03)
                    # 🔥 v14.7: Utility boost увеличен с 0.02 до 0.04
                    self.meta_utility[best_idx] = min(0.95, float(self.meta_utility[best_idx]) + 0.04)
                    self.meta_accum_sum[best_idx].zero_()
                    self.meta_accum_weight[best_idx].zero_()
                return

        # Не прикрепился к существующему слоту → накапливаем для нового
        self.new_meta_accum.add_(signal)
        self.new_meta_weight.add_(1.0)

        # 🔥 v14.9: Пороги создания новых мета-слотов.
        # С повышенным attach_threshold (0.85) больше сигналов будет
        # приходить сюда. Достаточно 2-3 сигналов для создания.
        fill_ratio = n / self.meta_slots
        if fill_ratio < 0.5:
            min_accum_for_new = 2.0
        elif fill_ratio < 0.7:
            min_accum_for_new = 2.0
        else:
            min_accum_for_new = 3.0
        if self.new_meta_weight >= min_accum_for_new:
            self._create_meta_slot(self.new_meta_accum / self.new_meta_weight)
            self.new_meta_accum.zero_()
            self.new_meta_weight.zero_()

    @torch.no_grad()
    def _create_meta_slot(self, pattern: torch.Tensor):
        pattern_norm = F.normalize(pattern, dim=-1)
        n = int(self.meta_initialized.item())
        
        # 🔥 v14.9: Проверка на дубликат ТОЛЬКО при >80% заполнения
        # РАНЬШЕ: при >50% (32 слота) дубликат с sim>0.92 поглощался.
        # Но при 33/64 и avg_sim=0.955 ВСЕ новые сигналы поглощались!
        # ТЕПЕРЬ: порог поднят до >80% (51 слот) и sim>0.95.
        if n >= self.meta_slots * 4 // 5:  # Защита при заполнении >80%
            if n > 0:
                # Центрируем для точной проверки
                p_centered = pattern_norm - pattern_norm.mean()
                p_centered = F.normalize(p_centered, dim=-1, eps=1e-8)
                
                existing_norm = F.normalize(self.meta_patterns[:n], dim=-1)
                e_centered = existing_norm - existing_norm.mean(dim=-1, keepdim=True)
                e_centered = F.normalize(e_centered, dim=-1, eps=1e-8)
                
                sims = torch.matmul(p_centered.unsqueeze(0), e_centered.T).squeeze(0)
                max_sim, best_match = sims.max(dim=0)
                
                # v14.9: порог 0.95 вместо 0.92 — строже, меньше поглощений
                if max_sim > 0.95:
                    self.meta_patterns[best_match] = (self.meta_patterns[best_match] + pattern_norm) / 2
                    self.meta_patterns[best_match] = F.normalize(self.meta_patterns[best_match], dim=-1)
                    self.meta_utility[best_match] = min(0.95, self.meta_utility[best_match].item() + 0.05)
                    logger.debug(f"🌐 MetaHebb: усилен слот {best_match} (sim={max_sim:.3f})")
                    return
        
        # Существующая логика создания/замены
        if n >= self.meta_slots:
            worst_idx = int(self.meta_utility[:n].argmin().item())
            self.meta_patterns[worst_idx] = pattern_norm
            self.meta_utility[worst_idx] = 0.3
            logger.debug(f"🌐 MetaHebb: заменён мета-слот {worst_idx}")
        else:
            self.meta_patterns[n] = pattern_norm
            self.meta_utility[n] = 0.5
            self.meta_initialized.add_(1)
            logger.info(f"🌐 MetaHebb: создан мета-слот {n}/{self.meta_slots}")

    # 🔥 v21.0: MetaHebb eviction — УМНОЕ вытеснение вместо слепого таймера
    @torch.no_grad()
    def _evict_stale_meta_slots(self, force: bool = False) -> int:
        """
        🔥 v21.0: ВЫТЕСНЯЕМ ТОЛЬКО МЁРТВЫЕ СЛОТЫ, а не по расписанию!
        
        ПРОБЛЕМА v16.0: каждые 500 шагов тупо отрезали 10% мета-слотов (6 штук),
        просто потому что они оказались «на дне» списка — даже если полезные!
        А затем 20% шума в _get_layer_signal создавал «уникальные» сигналы →
        за пару секунд снова создавались 6 слотов. Сизифов труд.
        
        РЕШЕНИЕ v21.0: убиваем ТОЛЬКО слоты с utility < 0.15 (реально мёртвые).
        Если все слоты полезные — ничего не трогаем!
        """
        n = int(self.meta_initialized.item())
        if n == 0:
            return 0

        fill_ratio = n / self.meta_slots
        if not force and fill_ratio < 0.9:
            return 0

        utils = self.meta_utility[:n]
        
        # 🔥 Ищем только реально слабые слоты (utility < 0.15)
        weak_mask = utils < 0.15
        
        if not weak_mask.any():
            return 0  # Все слоты полезные, ничего не трогаем!

        victims = weak_mask.nonzero(as_tuple=False).squeeze(-1)
        n_evict = len(victims)

        # Перепаковываем: не-жертвы в начало
        victim_set = set(victims.tolist())
        keep_idx = [i for i in range(n) if i not in victim_set]
        new_n = len(keep_idx)

        if new_n < n:
            keep_t = torch.tensor(keep_idx, device=self.meta_patterns.device, dtype=torch.long)
            self.meta_patterns[:new_n] = self.meta_patterns[keep_t]
            self.meta_utility[:new_n] = self.meta_utility[keep_t]
            self.meta_patterns[new_n:n].zero_()
            self.meta_utility[new_n:n].zero_()
            self.meta_initialized.fill_(new_n)

        freed = n - new_n
        if freed > 0:
            logger.info(f"🌐 MetaHebb evict: освобождено {freed} МЁРТВЫХ слотов (стало {new_n})")
        return freed

    def forward(self, hidden_states: torch.Tensor) -> tuple:
        """
        MetaHebbLayer forward.
        
        Returns:
            output: torch.Tensor - модифицированные hidden_states
            meta_loss: torch.Tensor - loss для разнообразия мета-паттернов
        """
        if self.meta_patterns.device.type == 'meta':
            return hidden_states, torch.tensor(0.0, device=hidden_states.device)

        self.meta_step += 1

        # 🔥 v21.0: Мягкая проверка мусора каждые 200 шагов (без принудительного убийства!)
        # РАНЬШЕ: каждые 500 шагов жёстко убивало 10% слотов — даже полезные.
        # ТЕПЕРЬ: _evict_stale_meta_slots() сам решит, есть ли мёртвые (utility<0.15).
        # Если мусора нет — ничего не сделает!
        step_m = self.meta_step.long().item()
        if step_m % 200 == 0:
            self._evict_stale_meta_slots()

        with torch.no_grad():
            layer_signal = self._get_layer_signal()

        if layer_signal is None:
            return hidden_states, torch.tensor(0.0, device=hidden_states.device)

        # Агрегируем → мета-пространство
        meta_query = self.layer_aggregator(layer_signal.unsqueeze(0))
        meta_query_norm = F.normalize(meta_query, dim=-1)

        n_meta = self.meta_initialized.long().item()
        if n_meta == 0:
            if self.training:
                self._update_meta(layer_signal.detach())
            return hidden_states, torch.tensor(0.0, device=hidden_states.device)

        # Мета-контекст
        with torch.no_grad():
            meta_pats = self.meta_patterns[:n_meta]
            meta_pats_norm = F.normalize(meta_pats, dim=-1)
            sim = torch.matmul(meta_query_norm, meta_pats_norm.T)
            meta_attn = F.softmax(sim * 3.0, dim=-1)
            meta_context = torch.matmul(meta_attn, meta_pats)

        # Влияние на hidden_states
        meta_hidden = self.meta_to_hidden(meta_context)
        scale = self.meta_scale.clamp(0.0, 0.3)

        output = hidden_states + meta_hidden.unsqueeze(1) * scale

        # ===========================================================
        # 🔥 REPULSION LOSS для мета-паттернов
        # ===========================================================
        meta_loss = torch.tensor(0.0, device=hidden_states.device)
        
        if self.training and n_meta > 1:
            # Получаем нормализованные мета-паттерны
            meta_pats_norm = F.normalize(self.meta_patterns[:n_meta], dim=-1, eps=1e-8)
            
            # Матрица сходств
            sim_matrix = torch.matmul(meta_pats_norm, meta_pats_norm.T)
            
            # Убираем диагональ
            mask = ~torch.eye(n_meta, dtype=torch.bool, device=hidden_states.device)
            
            if mask.any():
                # Отталкиваем паттерны друг от друга
                repulsion = (sim_matrix[mask] ** 2).mean()
                
                # Штраф за слишком похожие паттерны
                high_sim_mask = (sim_matrix[mask] > 0.7)
                if high_sim_mask.any():
                    high_sim_penalty = (sim_matrix[mask][high_sim_mask] - 0.7).mean() * 0.5
                    repulsion = repulsion + high_sim_penalty
                
                meta_loss = repulsion * self.repulsion_coef
                
                # ✅ ПРАВИЛЬНО: для логирования используем .item() (скаляр)
                # Для хранения в буфере используем .detach() (тензор без градиентов)
                self.last_loss.fill_(meta_loss.item())
                self.last_sim_mean.fill_(sim_matrix[mask].mean().item() if mask.any() else 0.0)
                
                # ✅ ДОБАВЛЯЕМ: сохраняем тензор с графом для внешнего использования
                self._last_meta_loss_tensor = meta_loss.detach()  # для логирования
                
                # Логируем раз в N шагов
                if self.meta_step % 100 == 0:
                    logger.debug(f"🌐 MetaHebb: loss={meta_loss.item():.6f}, "
                               f"avg_sim={self.last_sim_mean.item():.4f}, "
                               f"n_meta={n_meta}")
            else:
                self.last_loss.fill_(0.0)
                self.last_sim_mean.fill_(0.0)
                self._last_meta_loss_tensor = torch.tensor(0.0, device=hidden_states.device)
        else:
            self.last_loss.fill_(0.0)
            self.last_sim_mean.fill_(0.0)
            self._last_meta_loss_tensor = torch.tensor(0.0, device=hidden_states.device)

        # Обновление мета-памяти
        if self.training:
            with torch.no_grad():
                self._update_meta(layer_signal.detach())

        # ✅ ВОЗВРАЩАЕМ КОРТЕЖ (hidden_states, meta_loss)
        return output, meta_loss
         
# ===================================================================
# Экспорт
# ===================================================================
__all__ = ["TemporalHebbLayer", "MetaHebbLayer"]