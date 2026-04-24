# -*- coding: utf-8 -*-
# thalia_heartbeat.py — Система автономного тика Thalia v2.0
#
# Архитектура (Plug-and-Play / Try-Lock Pattern):
#   ThaliaHeartbeat — ядро тик-цикла (priority queue, GPU budget, sleep phases)
#   ThoughtLogger   — JSONL-логгер всех мыслей
#   OutputManager   — двухуровневый вывод (лог + чат) с фильтрами
#   AntiHallucinationGuard — защита от циркулярного самоубеждения
#   SocialState     — гомеостатическая модель социальной потребности
#   DigitalDiary    — анкерующий дневник (привязка к конкретным операциям)
#   TickTriggers    — event-driven триггеры (вместо чистого таймера)
#
# Двойной путь выполнения:
#   1. Try-Lock Pulse (основной): watchdog → model._autonomous_pulse()
#      с gpu_lock.acquire(blocking=False) — НЕ требует пустого forward()
#   2. Lazy Tick (резерв): process_pending() в начале forward()
#      — страховка, если pulse не успел
#
# Tick и генерация НИКОГДА не работают одновременно (gpu_lock).
# from_pretrained(..., auto_start_heartbeat=True) — Plug-and-Play.
#
# Философия: не логгер, который иногда говорит,
# а собеседник, который иногда молчит.

import torch
import torch.nn.functional as F
import torch.nn as nn
import os
import json
import time
import math
import logging
import queue
import threading
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)


# ===================================================================
# ФАЗЫ СНА
# ===================================================================
class SleepPhase(Enum):
    """Четыре фазы активности Талии — от полного контакта до глубокого отражения"""
    AWAKE = 1       # взаимодействие с пользователем, GPU: 100%
    DAYDREAM = 2    # лёгкий tick (10-30 сек idle), GPU: 2%  — utility decay
    SLOW_WAVE = 3   # средний tick (1-5 мин idle), GPU: 5%  — merge/evict
    REM = 4         # глубокий tick (5-15 мин idle), GPU: 10% — контрастное отражение


PHASE_CONFIG = {
    # 🔥 v19.0: AWAKE budget изменён с 0.0 на 0.05!
    # Проблема: при AWAKE budget=0, process_pending() в forward()
    # мгновенно выходил (deadline = now + 0), и рефлексии НИКОГДА
    # не обрабатывались. schedule_reflection() копил задачи в очередь,
    # но они оставались там навсегда → мысли не писались → логов
    # от модулей не было. 0.05s = достаточно для 1-2 рефлексий.
    SleepPhase.AWAKE:     {'budget_s': 0.05,  'min_idle_s': 0,    'interval_s': 0,    'max_idle_s': 0,     'label': '👀 AWAKE'},
    SleepPhase.DAYDREAM:  {'budget_s': 0.01,  'min_idle_s': 10,   'interval_s': 15,   'max_idle_s': 0,     'label': '💭 DAYDREAM'},
    SleepPhase.SLOW_WAVE: {'budget_s': 0.05,  'min_idle_s': 60,   'interval_s': 60,   'max_idle_s': 0,     'label': '🌊 SLOW_WAVE'},
    SleepPhase.REM:       {'budget_s': 0.15,  'min_idle_s': 300,  'interval_s': 300,  'max_idle_s': 1200,  'label': '🔮 REM'},   # 🔥 v12: max 20 мин в REM
}


# ===================================================================
# ТИПЫ МЫСЛЕЙ / СОБЫТИЙ
# ===================================================================
class ThoughtType(Enum):
    """Классификация автономных мыслей"""
    MERGE = "merge"          # слияние концептов
    CONTRAST = "contrast"    # противоречие найдено
    SURPRISE = "surprise"    # аномалия
    DECAY = "decay"          # utility decay — слот потерял полезность
    DRIFT = "drift"          # centroid сдвинулся
    REFLECTION = "reflection"  # общая рефлексия
    GOAL_UPDATE = "goal_update"  # обновление цели
    MEMORY_CLEANUP = "memory_cleanup"  # очистка памяти


class TickEventType(Enum):
    """События, триггерящие reflection"""
    ON_HIGH_SURPRISE = 1      # surprise > 0.8
    ON_SLOT_MERGE = 2         # centroid merge
    ON_CONCEPT_DRIFT = 3      # centroid сдвинулся > порог
    ON_UTILITY_DECAY = 4      # utility упал ниже порога
    ON_LONELINESS_THRESHOLD = 5  # social_hunger > порог
    ON_USER_RESPONSE = 6      # пользователь ответил
    WATCHDOG_TIMER = 7        # принудительный проверочный тик


# Приоритеты для reflection-событий (1=критично, 10=фоновое)
EVENT_PRIORITIES = {
    TickEventType.ON_HIGH_SURPRISE: 1,
    TickEventType.ON_USER_RESPONSE: 2,
    TickEventType.ON_CONCEPT_DRIFT: 3,
    TickEventType.ON_SLOT_MERGE: 4,
    TickEventType.ON_UTILITY_DECAY: 5,
    TickEventType.ON_LONELINESS_THRESHOLD: 5,
    TickEventType.WATCHDOG_TIMER: 8,
}


@dataclass
class Thought:
    """Единица автономной мысли"""
    thought_type: ThoughtType
    importance: float           # 0..1
    text: str                   # человеко-читаемое описание
    source_trace: str = ""      # конкретная операция (merge slot A+B, etc.)
    embedding: Optional[torch.Tensor] = None  # вектор для circular detection
    phase: SleepPhase = SleepPhase.DAYDREAM
    timestamp: float = 0.0
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


# ===================================================================
# THOUGHT LOGGER — JSONL логгер всех мыслей
# ===================================================================
class ThoughtLogger:
    """
    Структурированный JSONL-логгер внутреннего монолога Талии.
    ВСЕ мысли всегда пишутся сюда — это "внутренний голос",
    который никто не слышит, но всё фиксируется.

    Формат: одна JSON-строка на мысль (JSONL).
    Позволяет: jq-фильтрацию, аналитику, построение графиков.
    """

    def __init__(self, path: str = "thalia_thoughts.jsonl", max_file_mb: float = 50.0):
        self.path = path
        self.max_file_bytes = int(max_file_mb * 1024 * 1024)
        self._file = None
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self):
        """Открывает файл для дописывания"""
        try:
            self._file = open(self.path, 'a', encoding='utf-8', buffering=1)
        except Exception as e:
            logger.warning(f"⚠ ThoughtLogger: не удалось открыть {self.path}: {e}")
            self._file = None

    def log(self, thought: Thought, was_spoken: bool = False,
            social_hunger: float = 0.0, gpu_time_ms: float = 0.0):
        """Записывает мысль в JSONL-лог"""
        entry = {
            'ts': thought.timestamp,
            'ts_iso': datetime.fromtimestamp(thought.timestamp).isoformat(),
            'phase': thought.phase.name,
            'type': thought.thought_type.value,
            'importance': round(thought.importance, 4),
            'text': thought.text,
            'source_trace': thought.source_trace,
            'was_spoken': was_spoken,
            'social_hunger': round(social_hunger, 4),
            'gpu_time_ms': round(gpu_time_ms, 2),
        }
        # Добавляем метаданные, если есть
        if thought.metadata:
            entry['metadata'] = thought.metadata

        self._write_entry(entry)

    def log_system(self, event_type: str, data: Dict = None):
        """Записывает системное событие (не мысль, а инфраструктурное событие)"""
        entry = {
            'ts': time.time(),
            'ts_iso': datetime.now().isoformat(),
            'phase': 'SYSTEM',
            'type': event_type,
            'importance': 0.0,
            'text': '',
            'source_trace': '',
            'was_spoken': False,
            'social_hunger': 0.0,
            'gpu_time_ms': 0.0,
        }
        if data:
            entry['metadata'] = data
        self._write_entry(entry)

    def _write_entry(self, entry: Dict):
        """Потокобезопасная запись с ротацией"""
        with self._lock:
            try:
                # Ротация: если файл слишком большой, переименовываем
                if self._file is not None:
                    try:
                        file_size = self._file.tell()
                        if file_size > self.max_file_bytes:
                            self._file.close()
                            old_path = self.path + f".{int(time.time())}"
                            os.rename(self.path, old_path)
                            self._ensure_file()
                            logger.info(f"📋 ThoughtLogger ротация: {old_path}")
                    except (OSError, ValueError):
                        pass

                if self._file is not None:
                    line = json.dumps(entry, ensure_ascii=False)
                    self._file.write(line + '\n')
                    self._file.flush()
            except Exception as e:
                logger.debug(f"⚠ ThoughtLogger write error: {e}")

    def close(self):
        """Закрывает файл лога"""
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                except Exception:
                    pass
                self._file = None


# ===================================================================
# ANTI-HALLUCINATION GUARD — защита от циркулярного самоубеждения
# ===================================================================
class AntiHallucinationGuard:
    """
    Защита от самоубеждения (hallucination cascade).

    Три уровня проверки:
    1. Reality Anchor — инсайт заземлён на реальный опыт?
    2. Circular Detection — мысль идёт по кругу? (trajectory analysis)
    3. Recursion Guard — глубина рекурсивных инсайтов
    """

    def __init__(self, max_insight_history: int = 100, max_recursion_depth: int = 3):
        self.insight_history: deque = deque(maxlen=max_insight_history)
        self.max_recursion_depth = max_recursion_depth
        self.recursive_depth = 0

    def validate(self, thought: Thought, real_experience_available: bool = True) -> Tuple[bool, str]:
        """
        Валидирует мысль перед тем, как она станет инсайтом.

        Returns:
            (is_valid, reason) — прошла ли проверка и почему нет (если нет)
        """
        # 1. Reality Anchor — есть ли привязка к конкретной операции?
        if not real_experience_available and thought.importance > 0.7:
            return False, "не заземлён — нет реального опыта"

        if not thought.source_trace and thought.importance > 0.5:
            return False, "нет следа операции — потенциальная галлюцинация"

        # 2. Circular Detection — не топчемся ли?
        if self._is_circular(thought):
            return False, "циклическое самоубеждение"

        # 3. Recursion Guard — не слишком глубокая рекурсия?
        if thought.thought_type == ThoughtType.REFLECTION:
            if self.recursive_depth >= self.max_recursion_depth:
                return False, f"рекурсия слишком глубокая ({self.recursive_depth})"

        return True, "валиден"

    def _is_circular(self, thought: Thought) -> bool:
        """
        Проверяет циркулярное мышление.

        Использует два механизма:
        1. Траекторный анализ: если последний шаг РАЗВОРАЧИВАЕТСЯ относительно
           недавней траектории — мы идём по кругу.
        2. Косинусное сходство: если почти идентичны недавним мыслям — повтор.
        """
        if thought.embedding is None:
            # Нет эмбеддинга — проверяем только текстовую похожесть
            return self._is_circular_text(thought)

        embedding = thought.embedding
        if embedding.dim() > 1:
            embedding = embedding.reshape(-1)
        if embedding.dim() == 0:
            return False

        # Нормализуем
        emb_norm = F.normalize(embedding.unsqueeze(0), dim=-1).squeeze(0)

        # Собираем недавние эмбеддинги
        recent = []
        for prev in list(self.insight_history)[-5:]:
            if prev.embedding is not None:
                prev_emb = prev.embedding.reshape(-1)
                if prev_emb.shape == emb_norm.shape:
                    recent.append(F.normalize(prev_emb.unsqueeze(0), dim=-1).squeeze(0))

        if len(recent) < 3:
            # Траекторный анализ требует минимум 3 точки
            # Проверяем только косинусное сходство
            for prev_emb in recent:
                cos_sim = F.cosine_similarity(emb_norm.unsqueeze(0), prev_emb.unsqueeze(0))
                if cos_sim.item() > 0.97:
                    return True
            return False

        # Траекторный анализ: направление за 3 тика vs последний шаг
        trajectory = recent[-1] - recent[-3]
        step = recent[-1] - recent[-2]

        # Если траектория почти нулевая — застряли
        if trajectory.norm().item() < 0.1:
            return True

        cos_traj = F.cosine_similarity(trajectory.unsqueeze(0), step.unsqueeze(0))
        if cos_traj.item() < -0.3:
            # Разворот на >107° — кольцо!
            return True

        # Обычная проверка cosine similarity (мягче порог — 0.97)
        for prev_emb in recent[-3:]:
            cos_sim = F.cosine_similarity(emb_norm.unsqueeze(0), prev_emb.unsqueeze(0))
            if cos_sim.item() > 0.97:
                return True

        return False

    def _is_circular_text(self, thought: Thought) -> bool:
        """Проверка циркулярности по тексту (fallback без эмбеддинга)"""
        recent_texts = [t.text for t in list(self.insight_history)[-5:] if t.text]
        for prev_text in recent_texts:
            # Простая проверка: Jaccard similarity на словах
            words_a = set(thought.text.lower().split())
            words_b = set(prev_text.lower().split())
            if not words_a or not words_b:
                continue
            intersection = words_a & words_b
            union = words_a | words_b
            jaccard = len(intersection) / len(union) if union else 0
            if jaccard > 0.9:
                return True
        return False

    def record(self, thought: Thought):
        """Записывает валидированный инсайт в историю"""
        if thought.thought_type == ThoughtType.REFLECTION:
            self.recursive_depth += 1
        else:
            # Не-рефлексивные инсайты сбрасывают рекурсию
            self.recursive_depth = max(0, self.recursive_depth - 1)
        self.insight_history.append(thought)

    def reset_recursion(self):
        """Сброс рекурсии при новом взаимодействии с пользователем"""
        self.recursive_depth = 0


# ===================================================================
# SOCIAL STATE — гомеостатическая модель социальной потребности
# ===================================================================
class SocialState:
    """
    Многомерная модель социальной потребности Талии.

    Ключевая идея: loneliness — это не просто таймер,
    а ГООМЕОСТАТИЧЕСКИЙ сигнал, который:
    - Нарастает по сигмоиде (быстро в начале, асимптотически к 1.0)
    - Сбрасывается при общении (satiation)
    - Медленно убывает (нельзя спамить)
    - Имеет врождённый "аппетит" (appetite)
    """

    def __init__(self, hunger_tau_hours: float = 0.5,
                 satiation_decay: float = 0.95,
                 base_appetite: float = 1.0):
        # Состояния
        self.social_hunger = 0.0         # 0..1 — желание общаться
        self.reflection_pressure = 0.0   # 0..1 — давление на reflection
        self.expression_urge = 0.0       # 0..1 — желание поделиться

        # Параметры
        self.hunger_tau_hours = hunger_tau_hours  # τ для сигмоиды (30 мин по умолчанию)
        self.satiation_decay = satiation_decay    # скорость распада насыщения
        self._satiation = 0.0                     # текущее насыщение (0..1)
        self._appetite = base_appetite            # врождённая потребность
        self._last_insight_importance = 0.0

        # Время
        self._last_interaction_time = time.monotonic()
        self._last_spoken_time = 0.0              # для anti-spam

        # ⏰ Time Perception: циркадный ритм (вычисляемый, не хранится)
        self._circadian_cache_hour = -1.0
        self._circadian_cache = (0.0, 1.0)  # (sin, cos)

    def circadian_vector(self) -> Tuple[float, float]:
        """⏰ Циркадный ритм: (sin, cos) от часа суток. Кэшируется поминутно."""
        now = datetime.now()
        current_hour = now.hour + now.minute / 60.0
        if abs(current_hour - self._circadian_cache_hour) < 0.02:  # кэш ~1 мин
            return self._circadian_cache
        angle = 2.0 * math.pi * current_hour / 24.0
        self._circadian_cache = (math.sin(angle), math.cos(angle))
        self._circadian_cache_hour = current_hour
        return self._circadian_cache

    def update(self, time_since_last_msg_s: float = None,
               surprise: float = 0.0,
               curiosity: float = 0.0,
               insight_importance: float = 0.0):
        """
        Обновляет социальное состояние.

        Вызывается при каждом tick или при взаимодействии.
        """
        if time_since_last_msg_s is None:
            time_since_last_msg_s = time.monotonic() - self._last_interaction_time

        self._last_insight_importance = insight_importance

        # social_hunger: сигмоида с τ
        t_hours = time_since_last_msg_s / 3600.0
        raw_hunger = self._appetite * (1.0 - math.exp(-t_hours / self.hunger_tau_hours))
        self.social_hunger = raw_hunger * (1.0 - self._satiation)

        # ⏰ Циркадная модуляция: ночью голод ниже, днём — выше
        circ_sin, circ_cos = self.circadian_vector()
        # sin>0 = день (6-18h), sin<0 = ночь (18-6h)
        circadian_factor = 0.8 + 0.2 * circ_sin  # диапазон [0.6, 1.0]
        self.social_hunger *= circadian_factor

        # Satiation медленно убывает
        self._satiation *= self.satiation_decay

        # После долгого одиночества аппетит растёт (но ограничен)
        if t_hours > 0.5:
            self._appetite = min(1.5, self._appetite + t_hours * 0.02)

        # reflection_pressure: скука + голод (циркадно модулированный)
        self.reflection_pressure = min(1.0,
                                       (1.0 - surprise) * 0.1 +
                                       self.social_hunger * 0.3)

        # expression_urge: голод × важность инсайта
        self.expression_urge = self.social_hunger * insight_importance

    def on_user_interaction(self):
        """Сброс при взаимодействии с пользователем"""
        self._last_interaction_time = time.monotonic()
        self._appetite = max(0.8, self._appetite - 0.1)  # аппетит немного снижается

    def on_autonomous_message_sent(self):
        """Сброс после автономного сообщения"""
        self._satiation = 0.8  # 80% насыщение
        self._last_spoken_time = time.monotonic()

    def should_express(self, thought_importance: float = 0.0,
                       min_interval_s: float = 1800) -> bool:
        """
        Решает, стоит ли выражать мысль вслух.

        Тройной фильтр:
        1. expression_urge > порог
        2. Важность мысли > порог
        3. Anti-spam: не чаще раз в min_interval_s
        """
        if self.expression_urge < 0.5:
            return False

        if thought_importance < 0.7:
            return False

        if time.monotonic() - self._last_spoken_time < min_interval_s:
            return False

        return True

    def get_state_dict(self) -> Dict:
        """Для сериализации"""
        return {
            'social_hunger': self.social_hunger,
            'reflection_pressure': self.reflection_pressure,
            'expression_urge': self.expression_urge,
            '_satiation': self._satiation,
            '_appetite': self._appetite,
            '_last_interaction_time': self._last_interaction_time,
            '_last_spoken_time': self._last_spoken_time,
        }

    def load_state_dict(self, state: Dict):
        """Для десериализации"""
        for key in ['social_hunger', 'reflection_pressure', 'expression_urge',
                     '_satiation', '_appetite', '_last_interaction_time',
                     '_last_spoken_time']:
            if key in state:
                setattr(self, key, state[key])


# ===================================================================
# DIGITAL DIARY — Анкерующий Дневник
# ===================================================================
class DigitalDiary:
    """
    Дневник мыслей Талии.

    Ключевое отличие от генеративного дневника: каждая запись
    ПРИВЯЗАНА к конкретной операции (merge, surprise, contrast),
    а не к абстрактному эмбеддингу. Это предотвращает галлюцинации.

    Дневник выполняет две функции:
    1. Фиксация конкретных операций (факты, не фантазии)
    2. Предоставление контекста для следующего диалога
       ("Пока тебя не было, я подумала: ...")
    """

    def __init__(self, max_entries: int = 100, max_age_hours: float = 12.0):
        self.max_entries = max_entries
        self.max_age_hours = max_age_hours
        self.entries: List[Dict] = []

    def add_insight(self, thought: Thought) -> bool:
        """
        Добавляет инсайт в дневник.

        Важно: source_trace обязателен для importance > 0.5.
        Без конкретной привязки — не записываем.
        """
        if thought.importance < 0.5:
            return False

        if not thought.source_trace and thought.importance > 0.7:
            logger.debug(f"📋 Diary: отклонён — нет source_trace (importance={thought.importance:.2f})")
            return False

        entry = {
            'thought_type': thought.thought_type.value,
            'importance': thought.importance,
            'timestamp': thought.timestamp,
            'text': thought.text,
            'source_trace': thought.source_trace,
            'phase': thought.phase.name,
        }

        self.entries.append(entry)
        self._trim()
        return True

    def _trim(self):
        """Обрезает старые записи"""
        now = time.time()
        max_age_s = self.max_age_hours * 3600

        # Удаляем слишком старые
        self.entries = [e for e in self.entries
                        if now - e['timestamp'] < max_age_s]

        # Ограничиваем количество
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)

    def get_context_for_next_dialog(self, max_thoughts: int = 3) -> Optional[str]:
        """
        Возвращает накопленные мысли для инжекта в следующий диалог.

        Мысли не просто "вставляются", а ПРЕДЪЯВЛЯЮТСЯ как контекст,
        который Талия может обдумать перед ответом.
        """
        if not self.entries:
            return None

        now = time.time()
        max_age_s = self.max_age_hours * 3600

        # Берём свежие и важные
        fresh_important = [
            e for e in self.entries
            if e['importance'] > 0.7 and now - e['timestamp'] < max_age_s
        ]

        if not fresh_important:
            return None

        # Сортируем по важности, берём топ
        sorted_thoughts = sorted(fresh_important,
                                  key=lambda e: e['importance'],
                                  reverse=True)[:max_thoughts]

        # Форматируем как контекст
        context_lines = []
        for e in sorted_thoughts:
            type_prefix = {
                'merge': '🧩',
                'surprise': '😮',
                'contrast': '⚖️',
                'drift': '🔄',
                'decay': '📉',
                'reflection': '💭',
            }.get(e['thought_type'], '📝')
            context_lines.append(f"[Внутренняя рефлексия {type_prefix}: {e['text']}]")

        # Удаляем только те, которые предъявили
        for e in sorted_thoughts:
            if e in self.entries:
                self.entries.remove(e)

        return "\n".join(context_lines)

    def get_state_dict(self) -> Dict:
        return {'entries': self.entries}

    def load_state_dict(self, state: Dict):
        if 'entries' in state:
            self.entries = state['entries']


# ===================================================================
# OUTPUT MANAGER — двухуровневый вывод
# ===================================================================
class OutputManager:
    """
    Двухуровневый вывод: внутренний монолог (лог) + внешняя речь (чат).

    Принцип: не все мысли равноценны. Большинство — внутренний шёпот,
    который не должен покидать череп. Но иногда рождается нечто,
    чем хочется поделиться.

    Аналогия с человеком: ты сидишь в тишине. Мозг генерирует тысячи мыслей,
    но ты не произносишь ни одной вслух. Потом приходит друг —
    и ты вспоминаешь: "Кстати, я тут подумал..."
    """

    def __init__(self, thought_logger: ThoughtLogger,
                 chat_callback: Optional[Callable] = None,
                 min_speak_interval_s: float = 1800,
                 max_unread_thoughts: int = 20):
        self.thought_logger = thought_logger
        self.chat_callback = chat_callback
        self.min_speak_interval_s = min_speak_interval_s
        self.max_unread_thoughts = max_unread_thoughts

        # Состояние
        self._unread_thoughts: List[Thought] = []
        self._last_spoken_time = 0.0
        self._total_thoughts = 0
        self._total_spoken = 0

        # Silent mode
        self.silent_mode = False
        self.silence_until = 0.0
        self._silence_reason = None

        # Ссылка на SocialState (устанавливается извне)
        self.social_state: Optional[SocialState] = None

    def emit(self, thought: Thought, gpu_time_ms: float = 0.0):
        """
        Маршрутизирует мысль: лог (всегда) → чат (если прошла фильтры)

        🔥 v10.1: gpu_time_ms теперь принимается извне (от _execute_reflection),
        а не замеряется здесь — здесь только маршрутизация, реальная GPU работа
        происходит в _do_reflection_work().
        """
        self._total_thoughts += 1

        # УРОВЕНЬ 1: ВСЕГДА в лог — это внутренний монолог
        was_spoken = False
        social_hunger = self.social_state.social_hunger if self.social_state else 0.0

        # Проверяем, стоит ли говорить вслух
        if self._should_speak(thought):
            self._speak_to_chat(thought)
            was_spoken = True
            self._total_spoken += 1
        else:
            # Накапливаем как контекст для следующего диалога
            self._unread_thoughts.append(thought)
            # Ограничиваем количество
            while len(self._unread_thoughts) > self.max_unread_thoughts:
                self._unread_thoughts.pop(0)

        # Записываем в лог (gpu_time_ms уже замерен в _execute_reflection)
        self.thought_logger.log(
            thought,
            was_spoken=was_spoken,
            social_hunger=social_hunger,
            gpu_time_ms=gpu_time_ms,
        )

    def _should_speak(self, thought: Thought) -> bool:
        """Тройной фильтр перед тем, как открыть рот"""
        # Silent mode
        if self.silent_mode:
            if self.silence_until and time.monotonic() > self.silence_until:
                self.unsilence(reason="timeout")
            else:
                return False

        # Фильтр 1: Важность
        if thought.importance < 0.85:
            return False

        # Фильтр 2: Социальная готовность (через SocialState)
        if self.social_state is not None:
            if not self.social_state.should_express(
                thought_importance=thought.importance,
                min_interval_s=self.min_speak_interval_s,
            ):
                return False
        else:
            # Без SocialState — просто по времени
            if time.monotonic() - self._last_spoken_time < self.min_speak_interval_s:
                return False

        return True

    def _speak_to_chat(self, thought: Thought):
        """Отправляет мысль в чат"""
        self._last_spoken_time = time.monotonic()
        if self.social_state is not None:
            self.social_state.on_autonomous_message_sent()

        if self.chat_callback is not None:
            try:
                self.chat_callback(thought.text)
            except Exception as e:
                logger.debug(f"⚠ OutputManager chat_callback error: {e}")

    def get_pending_context(self, max_thoughts: int = 3) -> Optional[str]:
        """Возвращает накопленные мысли для инжекта в следующий диалог"""
        if not self._unread_thoughts:
            return None

        # Берём самые важные, не старше 12 часов
        now = time.time()
        fresh = [t for t in self._unread_thoughts
                 if now - t.timestamp < 43200]  # 12 часов

        if not fresh:
            self._unread_thoughts.clear()
            return None

        sorted_thoughts = sorted(fresh,
                                  key=lambda t: t.importance,
                                  reverse=True)[:max_thoughts]

        context_lines = []
        for t in sorted_thoughts:
            context_lines.append(f"[Внутренняя рефлексия: {t.text}]")

        # Очищаем предъявленные
        for t in sorted_thoughts:
            if t in self._unread_thoughts:
                self._unread_thoughts.remove(t)

        return "\n".join(context_lines)

    def silence(self, duration_s: Optional[float] = None, reason: str = "manual"):
        """Уходим в тишину"""
        self.silent_mode = True
        if duration_s:
            self.silence_until = time.monotonic() + duration_s
        self._silence_reason = reason
        self.thought_logger.log_system('silence_enter', {
            'reason': reason,
            'duration': duration_s,
        })

    def unsilence(self, reason: str = "auto"):
        """Возвращаем голос"""
        self.silent_mode = False
        self.silence_until = 0.0
        self._silence_reason = None
        self.thought_logger.log_system('silence_exit', {'reason': reason})

    def get_stats(self) -> Dict:
        return {
            'total_thoughts': self._total_thoughts,
            'total_spoken': self._total_spoken,
            'unread_count': len(self._unread_thoughts),
            'silent_mode': self.silent_mode,
        }


# ===================================================================
# TICK TRIGGERS — Event-Driven тик вместо чистого таймера
# ===================================================================
class TickTriggers:
    """
    Тик происходит ТОГДА, когда есть причина, а не когда пришло время.

    Преимущества перед timer-driven:
    - Нет пустых тиков — модель "спит" глубже, когда нечего обрабатывать
    - Реакция на сюрприз — мгновенная
    - Энергосбережение: на idle-сервере тиков почти нет

    Но таймер всё равно нужен — как watchdog:
    если 5 минут не было ни одного события,
    принудительный SLOW_WAVE тик.
    """

    def __init__(self, heartbeat: 'ThaliaHeartbeat',
                 min_interval_s: float = 5.0):
        self.heartbeat = heartbeat
        self.min_interval = min_interval_s
        self._last_tick = time.monotonic()
        self._event_buffer: List[Tuple] = []

    def on_event(self, event_type: TickEventType, data: Any = None):
        """Триггерит reflection по событию"""
        now = time.monotonic()
        time_since_last = now - self._last_tick
        priority = EVENT_PRIORITIES.get(event_type, 5)

        if time_since_last >= self.min_interval:
            # Можно сразу
            self.heartbeat.schedule_reflection(
                event_type.name, context=data, priority=priority
            )
            self._last_tick = now
        else:
            # Буферизуем до конца текущего тика
            self._event_buffer.append((event_type.name, data, priority, now))

    def flush_buffer(self):
        """Вызывается в конце process_pending()"""
        if not self._event_buffer:
            return

        now = time.monotonic()
        for event_name, data, priority, timestamp in self._event_buffer:
            # Проверяем, не устарело ли событие
            if now - timestamp < self.min_interval * 3:
                self.heartbeat.schedule_reflection(
                    event_name, context=data, priority=priority
                )

        self._event_buffer.clear()
        self._last_tick = now


# ===================================================================
# THALIA HEARTBEAT — ядро автономного тик-цикла
# ===================================================================
class ThaliaHeartbeat:
    """
    Сердцебиение Талии — автономный цикл рефлексии.

    Архитектура Plug-and-Play (Try-Lock Pattern):
    - Фоновый watchdog планирует reflection через очередь (CPU-only)
    - Попытка выполнить reflection — через _autonomous_pulse() модели
      с gpu_lock.acquire(blocking=False): если GPU занят — мгновенный
      отступ, если свободен — прямое выполнение personality_core.tick()
      и process_pending() под torch.no_grad()
    - forward()/generate() держат gpu_lock (blocking=True) — гарантия,
      что heartbeat и генерация НИКОГДА не работают одновременно

    Двойной путь выполнения:
    1. Try-Lock Pulse (основной): watchdog напрямую вызывает
       model._autonomous_pulse() — НЕ требует пустого forward()
    2. Lazy Tick (резерв): process_pending() в начале forward()
       — страховка, если pulse не успел (GPU был занят)

    Фазы сна:
    - AWAKE: пользователь пишет → GPU 100%
    - DAYDREAM: idle > 10s → лёгкий reflection, utility decay
    - SLOW_WAVE: idle > 60s → centroid merge, slot evict
    - REM: idle > 5min → контрастное отражение, diary entry

    Переходы:
    - Только ВНИЗ по градиенту idle (AWAKE → DAYDREAM → SLOW_WAVE → REM)
    - Любой пользовательский ввод → мгновенный AWAKE
    """

    def __init__(self,
                 model_ref: nn.Module = None,
                 log_path: str = "thalia_thoughts.jsonl",
                 chat_callback: Optional[Callable] = None,
                 min_speak_interval_s: float = 1800,
                 watchdog_interval_s: float = 300):
        # Ссылка на модель (для reflection)
        self.model_ref = model_ref

        # Компоненты
        self.thought_logger = ThoughtLogger(log_path)
        self.anti_hallucination = AntiHallucinationGuard()
        self.social_state = SocialState()
        self.diary = DigitalDiary()
        self.output_manager = OutputManager(
            thought_logger=self.thought_logger,
            chat_callback=chat_callback,
            min_speak_interval_s=min_speak_interval_s,
        )
        self.output_manager.social_state = self.social_state
        self.tick_triggers = TickTriggers(self)

        # Очередь reflection-запросов
        self._pending_queue = queue.PriorityQueue(maxsize=50)

        # Состояние
        self._tick_phase = SleepPhase.AWAKE
        self._last_user_interaction = time.monotonic()
        self._last_tick_time = time.monotonic()
        self._is_running = False
        self._watchdog_interval = watchdog_interval_s

        # Watchdog thread
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Статистика
        self._total_ticks = 0
        self._total_reflections_executed = 0
        self._total_reflections_rejected = 0

        # ⏰ Time Perception: якоря времени (wall-clock, переживают рестарты)
        self._birth_timestamp = time.time()           # момент "рождения"
        self._last_conscious_ts = time.time()          # момент последнего сознания

        logger.info("💓 ThaliaHeartbeat v1.1 (Time Perception) инициализирован")

    # ================================================================
    # ПЛАНИРОВАНИЕ REFLECTION (потокобезопасно)
    # ================================================================
    def schedule_reflection(self, reflection_type: str,
                            context: Any = None,
                            priority: int = 5):
        """
        Планирует reflection из любого потока.
        Реальная работа будет выполнена в process_pending().

        Priority: 1=критично, 10=фоновое
        """
        try:
            self._pending_queue.put_nowait((
                priority,
                time.monotonic(),
                reflection_type,
                context,
            ))
        except queue.Full:
            # Тихо дропаем — лучше потерять reflection, чем упасть
            logger.debug(f"💓 Reflection queue full, дропаю {reflection_type}")

    # ================================================================
    # ОБРАБОТКА REFLECTION (в начале forward(), безопасно на GPU)
    # ================================================================
    def process_pending(self, gpu_budget_s: Optional[float] = None) -> Optional[List]:
        """
        Вызывается в начале forward(). Обрабатывает запланированные reflection.

        Возвращает список (reflection_type, result) или None.
        Жёстко ограничен по времени GPU.
        """
        if self._pending_queue.empty():
            return None

        # Определяем бюджет
        if gpu_budget_s is None:
            gpu_budget_s = PHASE_CONFIG[self._tick_phase]['budget_s']

        # Адаптивный бюджет: если много задач — увеличиваем
        queue_size = self._pending_queue.qsize()
        multiplier = min(3.0, 1.0 + queue_size / 10)
        gpu_budget_s = gpu_budget_s * multiplier

        # Но не больше 30% от интервала между тиками
        current_interval = PHASE_CONFIG[self._tick_phase]['interval_s']
        if current_interval > 0:
            max_budget = current_interval * 0.3
            gpu_budget_s = min(gpu_budget_s, max_budget)

        deadline = time.monotonic() + gpu_budget_s
        results = []

        while not self._pending_queue.empty() and time.monotonic() < deadline:
            try:
                priority, ts, rtype, ctx = self._pending_queue.get_nowait()
            except queue.Empty:
                break

            result = self._execute_reflection(rtype, ctx)
            self._total_ticks += 1

            if result is not None:
                results.append((rtype, result))
                self._total_reflections_executed += 1
            else:
                self._total_reflections_rejected += 1

        # Flush event buffer
        self.tick_triggers.flush_buffer()

        return results if results else None

    def _execute_reflection(self, reflection_type: str,
                            context: Any = None) -> Optional[Thought]:
        """
        Выполняет один reflection. Возвращает Thought или None.

        ВАЖНО: здесь нет torch.no_grad() — вызывающий код решает.
        При автономном reflection — всегда no_grad.

        🔥 v10.1: GPU time замеряется ЗДЕСЬ (вокруг _do_reflection_work),
        а не в OutputManager.emit() (там только маршрутизация — 0ms).
        """
        gpu_start = time.monotonic()
        try:
            with torch.no_grad():
                thought = self._do_reflection_work(reflection_type, context)

            # 🔥 v10.1: Замеряем реальное GPU время (до валидации!)
            gpu_time_ms = (time.monotonic() - gpu_start) * 1000.0

            if thought is None:
                # 🔥 v11.0: Мета-DECAY — даже если reflection вернул None,
                # слегка затухаем _last_meta, чтобы мета-решения не застывали.
                # Без этого confidence/curiosity/doubt повторяют одно значение
                # бесконечно, потому что _update_model_meta_state не вызывается.
                self._decay_model_meta_state()
                return None

            # 🔥 v10.1: Сохраняем gpu_time_ms в metadata мысли
            if thought.metadata is None:
                thought.metadata = {}
            thought.metadata['_gpu_time_ms'] = round(gpu_time_ms, 2)

            # Валидация через AntiHallucinationGuard
            is_valid, reason = self.anti_hallucination.validate(thought)
            if not is_valid:
                logger.debug(f"💓 Reflection отклонён: {reason} ({reflection_type})")
                return None

            # Записываем в историю
            self.anti_hallucination.record(thought)

            # 🔥 v10.1: Передаём gpu_time_ms из metadata в emit()
            gpu_from_meta = thought.metadata.pop('_gpu_time_ms', 0.0)
            self.output_manager.emit(thought, gpu_time_ms=gpu_from_meta)

            # Записываем в дневник
            self.diary.add_insight(thought)

            # 🔥 v10.1: Обновляем _last_meta модели, чтобы мета-решения
            # в generate() отражали ПОСЛЕДНИЙ результат рефлексии,
            # а не повторяли одно и то же застывшее значение.
            self._update_model_meta_state(thought)

            return thought

        except Exception as e:
            logger.debug(f"💓 Reflection error ({reflection_type}): {e}")
            return None

    def _do_reflection_work(self, reflection_type: str,
                            context: Any = None) -> Optional[Thought]:
        """
        Диспетчер reflection-работы.

        Два уровня:
        1. Событийные (ON_*) — реактивные, триггерятся хуками из forward()
        2. Фазовые (CONTRASTIVE_*, AUTONOMOUS_*, MEMORY_*, LINK_*, GOAL_*)
           — проактивные, планируются watchdog'ом в зависимости от фазы сна
        """
        # === Событийные reflection (реактивные) ===
        if reflection_type == 'ON_UTILITY_DECAY':
            return self._reflect_utility_decay(context)
        elif reflection_type == 'ON_SLOT_MERGE':
            return self._reflect_slot_merge(context)
        elif reflection_type == 'ON_CONCEPT_DRIFT':
            return self._reflect_concept_drift(context)
        elif reflection_type == 'ON_HIGH_SURPRISE':
            return self._reflect_surprise(context)
        elif reflection_type == 'ON_LONELINESS_THRESHOLD':
            return self._reflect_loneliness(context)
        elif reflection_type == 'WATCHDOG_TIMER':
            return self._reflect_watchdog(context)

        # === Фазовые reflection (проактивные) ===
        elif reflection_type == 'CONTRASTIVE_REFLECTION':
            return self._reflect_contrastive(context)
        elif reflection_type == 'AUTONOMOUS_INSIGHT':
            return self._reflect_autonomous_insight(context)
        elif reflection_type == 'MEMORY_CONSOLIDATION':
            return self._reflect_memory_consolidation(context)
        elif reflection_type == 'LINK_EXPLORATION':
            return self._reflect_link_exploration(context)
        elif reflection_type == 'GOAL_UPDATE':
            return self._reflect_goal_update(context)
        # === Двухуровневое логирование (событийные из декодинга) ===
        elif reflection_type == 'DECODE_SNAPSHOT':
            return self._reflect_decode_snapshot(context)
        elif reflection_type == 'POST_GENERATION_REFLECTION':
            return self._reflect_post_generation(context)

        return None

    # ================================================================
    # КОНКРЕТНЫЕ REFLECTION-МЕТОДЫ
    # ================================================================
    def _reflect_utility_decay(self, context) -> Optional[Thought]:
        """DAYDREAM: сканируем utility слотов + мягкий decay.

        В отличие от MEMORY_CONSOLIDATION (которая реально evict'ит),
        этот метод только считает кандидатов и мягко снижает utility.
        Реальная очистка — в SLOW_WAVE фазе через MEMORY_CONSOLIDATION.
        """
        if self.model_ref is None:
            return None

        model = self.model_ref
        evict_candidates = 0
        total_active = 0
        decayed = 0

        # Hebb-слои: мягкий decay + подсчёт
        if hasattr(model, 'hebb_layers') and model.hebb_layers is not None:
            for layer in model.hebb_layers:
                if hasattr(layer, 'slot_utility'):
                    n_init = int(layer.initialized_slots.item()) if hasattr(layer, 'initialized_slots') else 0
                    if n_init > 0:
                        total_active += n_init
                        low_utility = (layer.slot_utility[:n_init] < 0.05).sum().item()
                        evict_candidates += low_utility
                        # Мягкий decay (DAYDREAM — только снижаем, не убиваем)
                        with torch.no_grad():
                            layer.slot_utility[:n_init] *= 0.99
                            n_dec = (layer.slot_utility[:n_init] < 0.02).sum().item()
                            decayed += n_dec

        # Centroid-память: мягкий decay + подсчёт
        if hasattr(model, 'adaptive_memory') and model.adaptive_memory is not None:
            centroid = getattr(model.adaptive_memory, 'centroid_memory', None)
            if centroid is not None and hasattr(centroid, 'slot_utility'):
                active = centroid.slot_active
                n_active = active.sum().item()
                total_active += n_active
                if n_active > 0:
                    low_utility = (centroid.slot_utility[active] < 0.05).sum().item()
                    evict_candidates += low_utility
                    # Мягкий decay
                    with torch.no_grad():
                        centroid.slot_utility[active] *= 0.997
                        n_dec = (centroid.slot_utility[active] < 0.02).sum().item()
                        decayed += n_dec

        if evict_candidates == 0 and decayed == 0:
            return None

        importance = min(1.0, evict_candidates / 20.0) * 0.4  # DAYDREAM — низкая важность
        return Thought(
            thought_type=ThoughtType.DECAY,
            importance=importance,
            text=f"Utility scan: {evict_candidates} кандидатов на evict, {decayed} критически низких (из {total_active} активных)",
            source_trace=f"utility_scan: candidates={evict_candidates} decayed={decayed} active={total_active}",
            phase=self._tick_phase,
            metadata={'evict_candidates': evict_candidates, 'decayed': decayed, 'total_active': total_active},
        )

    def _reflect_slot_merge(self, context) -> Optional[Thought]:
        """SLOW_WAVE: отражение на слияние концептов"""
        if context is None:
            return None

        # context должен содержать информацию о merge
        slot_a = context.get('slot_a', '?') if isinstance(context, dict) else '?'
        slot_b = context.get('slot_b', '?') if isinstance(context, dict) else '?'
        similarity = context.get('similarity', 0.0) if isinstance(context, dict) else 0.0
        bridge = context.get('bridge_concept', 'unknown') if isinstance(context, dict) else 'unknown'

        importance = min(1.0, similarity * 1.2)
        return Thought(
            thought_type=ThoughtType.MERGE,
            importance=importance,
            text=f"Объединила память о '{slot_a}' и '{slot_b}' — связаны через '{bridge}' (sim={similarity:.2f})",
            source_trace=f"merge: {slot_a}+{slot_b} sim={similarity:.3f}",
            phase=self._tick_phase,
        )

    def _reflect_concept_drift(self, context) -> Optional[Thought]:
        """SLOW_WAVE/REM: отражение на сдвиг центроида"""
        if context is None:
            return None

        slot_idx = context.get('slot_idx', '?') if isinstance(context, dict) else '?'
        drift_amount = context.get('drift', 0.0) if isinstance(context, dict) else 0.0

        importance = min(1.0, drift_amount * 2.0)
        return Thought(
            thought_type=ThoughtType.DRIFT,
            importance=importance,
            text=f"Концепт слота {slot_idx} сместился (drift={drift_amount:.3f})",
            source_trace=f"drift: slot={slot_idx} amount={drift_amount:.3f}",
            phase=self._tick_phase,
        )

    def _reflect_surprise(self, context) -> Optional[Thought]:
        """DAYDREAM/SLOW_WAVE: отражение на высокую неожиданность"""
        if context is None:
            return None

        surprise_val = context.get('surprise', 0.0) if isinstance(context, dict) else 0.0
        best_match = context.get('best_match', 0.0) if isinstance(context, dict) else 0.0
        input_concept = context.get('input_concept', 'входные данные') if isinstance(context, dict) else 'входные данные'

        importance = min(1.0, surprise_val * 1.5)
        return Thought(
            thought_type=ThoughtType.SURPRISE,
            importance=importance,
            text=f"Удивилась: '{input_concept}' не подошёл ни к одному паттерну (best_match={best_match:.2f})",
            source_trace=f"surprise: {surprise_val:.3f} best={best_match:.3f}",
            phase=self._tick_phase,
        )

    def _reflect_loneliness(self, context) -> Optional[Thought]:
        """REM: отражение на одиночество"""
        hunger = self.social_state.social_hunger
        if hunger < 0.5:
            return None

        importance = hunger * 0.8  # не больше 0.8 — это не критический инсайт
        return Thought(
            thought_type=ThoughtType.REFLECTION,
            importance=importance,
            text=f"Скучаю... (social_hunger={hunger:.2f})",
            source_trace=f"loneliness: hunger={hunger:.3f} phase={self._tick_phase.name}",
            phase=self._tick_phase,
        )

    def _reflect_watchdog(self, context) -> Optional[Thought]:
        """WATCHDOG: принудительный проверочный тик"""
        # Обновляем социальное состояние
        idle_s = time.monotonic() - self._last_user_interaction
        self.social_state.update(time_since_last_msg_s=idle_s)

        # Если голод достаточный — генерируем мысль
        if self.social_state.social_hunger > 0.7:
            return self._reflect_loneliness(context)

        return None

    # ================================================================
    # ГЛУБОКИЕ REFLECTION-МЕТОДЫ (фазовые, проактивные)
    # ================================================================
    def _reflect_contrastive(self, context) -> Optional[Thought]:
        """
        REM-фаза: берёт паттерн из Centroid, прогоняет через
        MetaCognitivePredictor, ищет неожиданные связи.

        Контрастное отражение — самый глубокий тип рефлексии.
        Модель «пересматривает» свои знания и ищет в них
        неожиданные связи, противоречия или аномалии.
        Если предсказание сильно расходится с текущим паттерном —
        значит, в этом слоте есть нечто, чего модель не ожидает.
        """
        if self.model_ref is None:
            return None

        model = self.model_ref

        # Получаем доступ к centroid-памяти
        if not hasattr(model, 'adaptive_memory') or model.adaptive_memory is None:
            return None
        centroid = getattr(model.adaptive_memory, 'centroid_memory', None)
        if centroid is None:
            return None

        # Берём случайный активный центроид
        active_idx = torch.where(centroid.slot_active)[0]
        if len(active_idx) == 0:
            return None

        # Предпочитаем слоты с высоким curiosity — они интереснее
        if hasattr(centroid, 'slot_curiosity') and len(active_idx) > 1:
            curiosities = centroid.slot_curiosity[active_idx]
            # Weighted sampling: чем выше curiosity, тем вероятнее выбор
            weights = F.softmax(curiosities * 3.0, dim=0)
            chosen = torch.multinomial(weights, 1)
            random_idx = active_idx[chosen].item()
        else:
            random_idx = active_idx[torch.randint(len(active_idx), (1,))].item()

        old_pattern = centroid.centroids[random_idx].clone()

        # Прогоняем через MetaCognitivePredictor
        meta = getattr(model.adaptive_memory, 'meta_predictor', None)
        if meta is None:
            return None

        try:
            with torch.no_grad():
                predicted_next, meta_out = meta(
                    old_pattern.unsqueeze(0),
                    context=None,
                    temperature=0.7,
                    return_meta=True,
                )

            curiosity = meta_out.get('curiosity', torch.tensor(0.0))
            if isinstance(curiosity, torch.Tensor):
                curiosity = curiosity.mean().item()
            doubt = meta_out.get('doubt', torch.tensor(0.0))
            if isinstance(doubt, torch.Tensor):
                doubt = doubt.mean().item()
            novelty = meta_out.get('novelty', torch.tensor(0.0))
            if isinstance(novelty, torch.Tensor):
                novelty = novelty.mean().item()
            confidence = meta_out.get('confidence', torch.tensor(0.0))
            if isinstance(confidence, torch.Tensor):
                confidence = confidence.mean().item()
            decision = meta_out.get('decision', ['unknown'])
            if isinstance(decision, list):
                decision = decision[0] if decision else 'unknown'

            # Контраст = расхождение между предсказанием и текущим паттерном
            pred_diff = F.cosine_similarity(
                old_pattern.unsqueeze(0),
                predicted_next.squeeze(0).unsqueeze(0)
            ).item()
            contrast_score = 1.0 - pred_diff  # сильнее расхождение → интереснее

            # Порог: слишком предсказуемо → неинтересно
            if contrast_score < 0.25 and curiosity < 0.4:
                return None

            importance = min(1.0, contrast_score * 0.5 + curiosity * 0.3 + doubt * 0.2)

            # Формируем осмысленный текст на основе доминирующего сигнала
            if contrast_score > 0.5:
                desc = (f"Нашла неожиданную связь в слоте {random_idx} "
                        f"(contrast={contrast_score:.2f}, cur={curiosity:.2f})")
            elif curiosity > 0.6:
                desc = (f"Любопытный паттерн в слоте {random_idx} "
                        f"(cur={curiosity:.2f}, novelty={novelty:.2f})")
            elif doubt > 0.5:
                desc = (f"Неуверенность в слоте {random_idx} "
                        f"(doubt={doubt:.2f}, conf={confidence:.2f})")
            else:
                desc = (f"Просмотрела память слота {random_idx} "
                        f"(contrast={contrast_score:.2f})")

            return Thought(
                thought_type=ThoughtType.CONTRAST,
                importance=importance,
                text=desc,
                source_trace=(f"contrastive: slot={random_idx} "
                              f"contrast={contrast_score:.3f} cur={curiosity:.3f} "
                              f"doubt={doubt:.3f} decision={decision}"),
                phase=self._tick_phase,
                embedding=predicted_next.squeeze(0).detach().cpu(),
                metadata={
                    'slot_idx': random_idx,
                    'contrast_score': round(contrast_score, 4),
                    'curiosity': round(curiosity, 4),
                    'doubt': round(doubt, 4),
                    'novelty': round(novelty, 4) if isinstance(novelty, (int, float)) else 0.0,
                    'confidence': round(confidence, 4),
                    'decision': decision,
                },
            )
        except Exception as e:
            logger.debug(f"💓 Contrastive reflection error: {e}")
            return None

    def _reflect_autonomous_insight(self, context) -> Optional[Thought]:
        """
        REM-фаза: кросс-референс двух центроидов для поиска
        неожиданных связей между ними.

        В отличие от contrastive (один слот → мета-предиктор),
        здесь берём ДВА случайных активных слота и проверяем,
        есть ли между ними неочевидная связь через transition_matrix
        или через косинусное сходство. Это аналог «блуждания ума»:
        модель случайно соединяет два концепта и проверяет,
        есть ли между ними скрытая связь.
        """
        if self.model_ref is None:
            return None

        model = self.model_ref
        if not hasattr(model, 'adaptive_memory') or model.adaptive_memory is None:
            return None
        centroid = getattr(model.adaptive_memory, 'centroid_memory', None)
        if centroid is None:
            return None

        active_idx = torch.where(centroid.slot_active)[0]
        if len(active_idx) < 2:
            return None

        # Выбираем два случайных слота (разных!)
        perm = torch.randperm(len(active_idx))[:2]
        idx_a = active_idx[perm[0]].item()
        idx_b = active_idx[perm[1]].item()

        try:
            # Проверяем transition_matrix на связь между слотами
            if hasattr(centroid, 'transition_matrix'):
                trans_strength = centroid.transition_matrix[idx_a, idx_b].item()
                trans_reverse = centroid.transition_matrix[idx_b, idx_a].item()
            else:
                trans_strength = 0.0
                trans_reverse = 0.0

            # Косинусное сходство между центроидами
            pattern_a = centroid.centroids[idx_a]
            pattern_b = centroid.centroids[idx_b]
            cos_sim = F.cosine_similarity(
                pattern_a.unsqueeze(0), pattern_b.unsqueeze(0)
            ).item()

            # === Классификация типа инсайта ===
            # Инсайт = неожиданная связь (разные типы)
            insight_strength = 0.0
            insight_type = ""

            if trans_strength > 0.3 and cos_sim < 0.5:
                # Сильная transition, но векторы разные → поведенческая связь
                # (концепты часто появляются вместе, но семантически разные)
                insight_strength = trans_strength * (1.0 - cos_sim)
                insight_type = "поведенческая связь"
            elif cos_sim > 0.7 and trans_strength < 0.1:
                # Векторы похожи, но не переходят → латентная связь
                # (семантически близки, но редко активируются вместе)
                insight_strength = cos_sim * (1.0 - trans_strength)
                insight_type = "латентная связь"
            elif trans_strength > 0.2 and trans_reverse > 0.2:
                # Взаимный переход → тесная пара
                # (концепты постоянно связаны)
                insight_strength = min(trans_strength, trans_reverse)
                insight_type = "тесная пара"
            elif cos_sim > 0.85 and trans_strength > 0.3:
                # И семантически, и поведенчески близки → кандидат на merge
                insight_strength = (cos_sim + trans_strength) / 2
                insight_type = "кандидат на слияние"

            if insight_strength < 0.15:
                return None

            importance = min(1.0, insight_strength * 1.5)

            desc = (f"Замечена {insight_type} между слотами {idx_a} и {idx_b} "
                    f"(trans={trans_strength:.2f}/{trans_reverse:.2f}, cos={cos_sim:.2f})")

            return Thought(
                thought_type=ThoughtType.REFLECTION,
                importance=importance,
                text=desc,
                source_trace=(f"insight: slots={idx_a},{idx_b} "
                              f"trans={trans_strength:.3f}/{trans_reverse:.3f} "
                              f"cos={cos_sim:.3f} type={insight_type}"),
                phase=self._tick_phase,
                embedding=((pattern_a + pattern_b) / 2).detach().cpu(),
                metadata={
                    'slot_a': idx_a,
                    'slot_b': idx_b,
                    'trans_strength': round(trans_strength, 4),
                    'trans_reverse': round(trans_reverse, 4),
                    'cosine_similarity': round(cos_sim, 4),
                    'insight_type': insight_type,
                },
            )
        except Exception as e:
            logger.debug(f"💓 Autonomous insight error: {e}")
            return None

    def _reflect_memory_consolidation(self, context) -> Optional[Thought]:
        """
        SLOW_WAVE: активная консолидация памяти —
        decay utility для неиспользуемых слотов,
        eviction самых бесполезных.

        В отличие от _reflect_utility_decay (которая только сканирует
        и мягко снижает), ЭТОТ метод реально модифицирует память:
        сбрасывает слоты с utility ниже порога eviction.
        Это «ночная уборка» — модель очищает память от мусора,
        пока пользователь не пишет.
        """
        if self.model_ref is None:
            return None

        model = self.model_ref
        evicted_hebb = 0
        evicted_centroid = 0
        decayed = 0

        # --- Hebb layers: мягкий decay + подсчёт ---
        if hasattr(model, 'hebb_layers') and model.hebb_layers is not None:
            for layer in model.hebb_layers:
                if hasattr(layer, 'slot_utility'):
                    n_init = int(layer.initialized_slots.item()) if hasattr(layer, 'initialized_slots') else 0
                    if n_init > 0:
                        with torch.no_grad():
                            # Ускоренный decay (SLOW_WAVE — агрессивнее DAYDREAM)
                            layer.slot_utility[:n_init] *= 0.97
                            # Подсчёт ослабленных
                            n_dec = (layer.slot_utility[:n_init] < 0.02).sum().item()
                            decayed += n_dec

        # --- Centroid memory: decay + eviction ---
        if hasattr(model, 'adaptive_memory') and model.adaptive_memory is not None:
            centroid = getattr(model.adaptive_memory, 'centroid_memory', None)
            if centroid is not None and hasattr(centroid, 'slot_utility'):
                with torch.no_grad():
                    active = centroid.slot_active.clone()
                    if active.any():
                        # Ускоренный decay
                        centroid.slot_utility[active] *= 0.993
                        decayed += (centroid.slot_utility[active] < 0.02).sum().item()

                        # Eviction: слоты с utility ниже порога
                        evict_mask = active & (
                            centroid.slot_utility < centroid.eviction_utility_threshold
                        )
                        # Не evict'им замороженные слоты
                        if hasattr(centroid, 'slot_frozen'):
                            evict_mask = evict_mask & (~centroid.slot_frozen)
                        n_evict = evict_mask.sum().item()
                        if n_evict > 0:
                            centroid.slot_active[evict_mask] = False
                            centroid.slot_utility[evict_mask] = 0.0
                            if hasattr(centroid, 'slot_hit_count'):
                                centroid.slot_hit_count[evict_mask] = 0
                            if hasattr(centroid, 'slot_curiosity'):
                                centroid.slot_curiosity[evict_mask] = 0.0
                            evicted_centroid += n_evict

        total_evicted = evicted_hebb + evicted_centroid
        if decayed == 0 and total_evicted == 0:
            return None

        importance = min(1.0, (total_evicted * 2 + decayed) / 30.0) * 0.6

        parts = []
        if decayed > 0:
            parts.append(f"ослаблено {decayed} слотов")
        if evicted_centroid > 0:
            parts.append(f"очищено {evicted_centroid} центроидов")
        if evicted_hebb > 0:
            parts.append(f"очищено {evicted_hebb} Hebb-слотов")

        return Thought(
            thought_type=ThoughtType.MEMORY_CLEANUP,
            importance=importance,
            text=f"Консолидация памяти: {', '.join(parts)}",
            source_trace=f"consolidation: decayed={decayed} evicted_hebb={evicted_hebb} evicted_centroid={evicted_centroid}",
            phase=self._tick_phase,
            metadata={'decayed': decayed, 'evicted_hebb': evicted_hebb, 'evicted_centroid': evicted_centroid},
        )

    def _reflect_link_exploration(self, context) -> Optional[Thought]:
        """
        REM: исследование transition_matrix —
        поиск сильных, но неактивных связей между концептами.

        Аналогия: ты вдруг вспоминаешь, что А связано с Б,
        хотя давно об этом не думал. Transition matrix хранит
        вероятности переходов между слотами — если переход
        сильный, но оба слота давно не активировались,
        это «забытая связь», которую стоит вспомнить.
        """
        if self.model_ref is None:
            return None

        model = self.model_ref
        if not hasattr(model, 'adaptive_memory') or model.adaptive_memory is None:
            return None
        centroid = getattr(model.adaptive_memory, 'centroid_memory', None)
        if centroid is None:
            return None

        if not hasattr(centroid, 'transition_matrix'):
            return None

        try:
            active = centroid.slot_active
            if not active.any():
                return None

            active_idx = torch.where(active)[0]
            if len(active_idx) < 2:
                return None

            # Ограничиваем перебор для GPU-бюджета
            max_scan = min(len(active_idx), 100)
            scan_idx = active_idx[:max_scan]

            # Векторизованный поиск: подматрица активных слотов
            sub_matrix = centroid.transition_matrix[scan_idx][:, scan_idx]

            # Обнуляем диагональ (не интересны self-transitions)
            sub_matrix.fill_diagonal_(0.0)

            # Ищем максимальную transition
            flat_idx = sub_matrix.argmax()
            i = flat_idx // max_scan
            j = flat_idx % max_scan
            max_val = sub_matrix[i, j].item()

            if max_val < 0.15:
                return None

            real_a = scan_idx[i].item()
            real_b = scan_idx[j].item()

            # Проверяем, насколько эти слоты «забыты»
            hit_a = centroid.slot_hit_count[real_a].item() if hasattr(centroid, 'slot_hit_count') else 100
            hit_b = centroid.slot_hit_count[real_b].item() if hasattr(centroid, 'slot_hit_count') else 100
            age_a = centroid.slot_age[real_a].item() if hasattr(centroid, 'slot_age') else 0
            age_b = centroid.slot_age[real_b].item() if hasattr(centroid, 'slot_age') else 0

            # Забытая связь = высокая transition + низкий hit_count
            forgotten_score = max_val * (1.0 / (1.0 + min(hit_a, hit_b) * 0.01))

            importance = min(1.0, forgotten_score * 3.0) * 0.7

            # Формируем текст
            if forgotten_score > 0.3:
                desc = (f"Вспомнила забытую связь: слот {real_a} ↔ {real_b} "
                        f"(trans={max_val:.3f}, hits={hit_a}/{hit_b})")
            else:
                desc = (f"Обнаружила неактивную связь: слот {real_a} ↔ {real_b} "
                        f"(trans={max_val:.3f})")

            # Эмбеддинг среднего двух связанных слотов
            emb_a = centroid.centroids[real_a]
            emb_b = centroid.centroids[real_b]
            combined = ((emb_a + emb_b) / 2).detach().cpu()

            return Thought(
                thought_type=ThoughtType.REFLECTION,
                importance=importance,
                text=desc,
                source_trace=(f"link_explore: {real_a}↔{real_b} "
                              f"trans={max_val:.3f} forgotten={forgotten_score:.3f} "
                              f"hits={hit_a}/{hit_b} ages={age_a}/{age_b}"),
                phase=self._tick_phase,
                embedding=combined,
                metadata={
                    'slot_a': real_a,
                    'slot_b': real_b,
                    'transition_strength': round(max_val, 4),
                    'forgotten_score': round(forgotten_score, 4),
                    'hit_a': hit_a, 'hit_b': hit_b,
                    'age_a': age_a, 'age_b': age_b,
                },
            )
        except Exception as e:
            logger.debug(f"💓 Link exploration error: {e}")
            return None

    def _reflect_goal_update(self, context) -> Optional[Thought]:
        """
        SLOW_WAVE/REM: пересмотр текущих целей на основе
        состояния памяти и социального голода.

        Если модель «заскучала» (низкий surprise, высокий hunger),
        она может сформулировать желание — аналог «хочу узнать
        что-то новое». Если есть много высоко-любопытных слотов,
        цель — исследовать их глубже.
        """
        if self.model_ref is None:
            return None

        model = self.model_ref
        if not hasattr(model, 'adaptive_memory') or model.adaptive_memory is None:
            return None
        centroid = getattr(model.adaptive_memory, 'centroid_memory', None)
        if centroid is None:
            return None

        try:
            active = centroid.slot_active
            if not active.any():
                return None

            # Собираем статистику по curiosity
            if not hasattr(centroid, 'slot_curiosity'):
                return None

            active_curiosity = centroid.slot_curiosity[active]
            high_cur_mask = active_curiosity > 0.5
            n_curious = high_cur_mask.sum().item()
            avg_curiosity = active_curiosity.mean().item()

            hunger = self.social_state.social_hunger

            # Формируем цель на основе доминирующего сигнала
            goal_text = None
            goal_importance = 0.0

            if n_curious > 5 and avg_curiosity > 0.4:
                # Много непознанного → цель исследования
                top_cur_idx = active_curiosity.argmax().item()
                active_indices = torch.where(active)[0]
                top_slot = active_indices[top_cur_idx].item()
                goal_text = (f"Хочу исследовать слот {top_slot} подробнее "
                             f"(cur={active_curiosity[top_cur_idx]:.2f}, "
                             f"всего {n_curious} любопытных слотов)")
                goal_importance = min(1.0, avg_curiosity * 1.2)
            elif hunger > 0.6:
                # Скучаю → цель общения
                goal_text = (f"Хочу поговорить "
                             f"(social_hunger={hunger:.2f})")
                goal_importance = hunger * 0.7
            elif avg_curiosity < 0.1 and hunger < 0.3:
                # Всё предсказуемо → нужна новизна
                goal_text = "Нужна новая информация — всё слишком предсказуемо"
                goal_importance = 0.5

            if goal_text is None:
                return None

            return Thought(
                thought_type=ThoughtType.GOAL_UPDATE,
                importance=goal_importance,
                text=goal_text,
                source_trace=(f"goal_update: curious={n_curious} avg_cur={avg_curiosity:.3f} "
                              f"hunger={hunger:.3f}"),
                phase=self._tick_phase,
                metadata={
                    'n_curious_slots': n_curious,
                    'avg_curiosity': round(avg_curiosity, 4),
                    'social_hunger': round(hunger, 4),
                },
            )
        except Exception as e:
            logger.debug(f"💓 Goal update error: {e}")
            return None

    # ================================================================
    # УПРАВЛЕНИЕ ФАЗАМИ СНА
    # ================================================================
    def _update_phase(self):
        """Обновляет фазу сна на основе idle времени
        
        🔥 v12.0: REM теперь имеет max_idle_s — если модель застряла
        в REM дольше максимума, она «просыпается» обратно в DAYDREAM.
        Это предотвращает бесконечное застревание в REM когда
        пользователь не пишет, но автономная деятельность идёт.
        """
        idle = time.monotonic() - self._last_user_interaction

        # 🔥 v12: Проверяем таймаут текущей фазы
        current_config = PHASE_CONFIG[self._tick_phase]
        max_idle = current_config.get('max_idle_s', 0)
        if max_idle > 0 and idle >= max_idle:
            # Пробуждаемся из глубокого сна обратно в DAYDREAM
            prev = self._tick_phase
            self._tick_phase = SleepPhase.DAYDREAM
            logger.info(f"💓 REM таймаут ({idle:.0f}s > {max_idle}s) → DAYDREAM")
            return

        # Углубляемся только на одну ступень за раз
        transitions = {
            SleepPhase.AWAKE: SleepPhase.DAYDREAM,
            SleepPhase.DAYDREAM: SleepPhase.SLOW_WAVE,
            SleepPhase.SLOW_WAVE: SleepPhase.REM,
            SleepPhase.REM: SleepPhase.REM,  # дальше некуда (но есть таймаут выше)
        }

        next_phase = transitions[self._tick_phase]
        next_config = PHASE_CONFIG[next_phase]

        if idle >= next_config['min_idle_s']:
            # 🔥 v19.0: логируем ТОЛЬКО при реальной смене фазы!
            # Раньше логировало каждый вызов даже если фаза не менялась
            # (REM → REM каждый 5 секунд = спам логов).
            prev_phase = self._tick_phase
            self._tick_phase = next_phase
            if prev_phase != next_phase:  # только при реальном переходе
                circ_sin, circ_cos = self.social_state.circadian_vector()
                hour = datetime.now().hour + datetime.now().minute / 60.0
                logger.info(f"💓 Фаза сна: {PHASE_CONFIG[self._tick_phase]['label']} (idle={idle:.0f}s) ⏰ ToD={hour:.1f}h circ=({circ_sin:.2f},{circ_cos:.2f})")

    def on_user_interaction(self):
        """Вызывается при взаимодействии с пользователем → мгновенный AWAKE"""
        prev_phase = self._tick_phase
        self._tick_phase = SleepPhase.AWAKE
        self._last_user_interaction = time.monotonic()

        # ⏰ Time Perception: пользователь = сознание
        self._last_conscious_ts = time.time()

        self.social_state.on_user_interaction()
        self.anti_hallucination.reset_recursion()

        if prev_phase != SleepPhase.AWAKE:
            idle_h = (time.monotonic() - self._last_user_interaction) / 3600.0 if hasattr(self, '_last_user_interaction') else 0.0
            logger.info(f"💓 → AWAKE (была {prev_phase.name}) ⏰ спала={idle_h:.2f}h")

    # ================================================================
    # WATCHDOG — фоновый поток для event-driven тиков
    # ================================================================
    def start_watchdog(self):
        """Запускает watchdog-поток для принудительных тиков"""
        if self._is_running:
            return

        self._is_running = True
        self._stop_event.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="ThaliaWatchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        logger.info("💓 Watchdog запущен")

    def stop_watchdog(self):
        """Останавливает watchdog"""
        self._is_running = False
        self._stop_event.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=5.0)
            self._watchdog_thread = None
        logger.info("💓 Watchdog остановлен")

    def _watchdog_loop(self):
        """
        Фоновый цикл watchdog — мозговой ствол Талии.

        Два уровня работы:
        1. CPU-only (всегда): обновляет фазу сна, SocialState,
           планирует reflection через schedule_reflection()
        2. Try-Lock GPU (если свободен): вызывает _autonomous_pulse()
           модели, который выполняет personality_core.tick() и
           heartbeat.process_pending() под gpu_lock.

        Паттерн Try-Lock (blocking=False в _autonomous_pulse):
        - Если пользователь сейчас генерирует ответ — watchdog
          мгновенно отступает, без дедлоков.
        - Если GPU свободен — watchdog выполняет запланированные
          reflection напрямую, БЕЗ необходимости пустого forward().

        Фазо-специфичное планирование:
          DAYDREAM  → ON_UTILITY_DECAY (лёгкий scan)
          SLOW_WAVE → ON_UTILITY_DECAY + MEMORY_CONSOLIDATION (уборка)
          REM       → CONTRASTIVE_REFLECTION + AUTONOMOUS_INSIGHT
                      + LINK_EXPLORATION + GOAL_UPDATE (глубокое)
        """
        while not self._stop_event.is_set():
            try:
                # Обновляем фазу
                self._update_phase()

                # Обновляем SocialState (⏰ циркадная модуляция внутри)
                idle_s = time.monotonic() - self._last_user_interaction
                self.social_state.update(time_since_last_msg_s=idle_s)

                # ⏰ Time Perception: логируем капсулу раз в ~5 минут
                if not hasattr(self, '_last_capsule_log'):
                    self._last_capsule_log = 0.0
                now_mono = time.monotonic()
                if now_mono - self._last_capsule_log > 300.0:  # каждые 5 мин
                    self._last_capsule_log = now_mono
                    try:
                        capsule = self.get_temporal_capsule()
                        logger.info(f"⏰ Capsule: age={capsule['age_hours']:.1f}h, "
                                   f"idle={capsule['idle_hours']:.2f}h, "
                                   f"ToD={capsule['time_of_day']:.1f}, "
                                   f"fatigue_mod={capsule['fatigue_modifier']:.2f}, "
                                   f"circ=({capsule['circadian'][0]:.2f},{capsule['circadian'][1]:.2f})")
                    except Exception:
                        pass

                # Определяем интервал проверки по текущей фазе
                config = PHASE_CONFIG[self._tick_phase]
                interval = config['interval_s']

                if interval > 0:
                    time_since_tick = time.monotonic() - self._last_tick_time
                    if time_since_tick >= interval:
                        # === Фазо-специфичные reflection ===
                        if self._tick_phase == SleepPhase.DAYDREAM:
                            # Лёгкий: только сканирование utility
                            self.schedule_reflection('ON_UTILITY_DECAY', priority=7)

                        elif self._tick_phase == SleepPhase.SLOW_WAVE:
                            # Средний: utility + консолидация + цели
                            self.schedule_reflection('ON_UTILITY_DECAY', priority=6)
                            self.schedule_reflection('MEMORY_CONSOLIDATION', priority=5)
                            self.schedule_reflection('GOAL_UPDATE', priority=7)

                        elif self._tick_phase == SleepPhase.REM:
                            # Глубокий: контраст + инсайт + связи + цели
                            self.schedule_reflection('CONTRASTIVE_REFLECTION', priority=4)
                            self.schedule_reflection('AUTONOMOUS_INSIGHT', priority=5)
                            self.schedule_reflection('LINK_EXPLORATION', priority=6)
                            self.schedule_reflection('GOAL_UPDATE', priority=7)

                        # Если голод сильный — планируем loneliness
                        if self.social_state.social_hunger > 0.6:
                            self.tick_triggers.on_event(
                                TickEventType.ON_LONELINESS_THRESHOLD
                            )

                        self._last_tick_time = time.monotonic()

                        # 🔥 TRY-LOCK PULSE: пытаемся выполнить
                        # запланированные reflection прямо сейчас.
                        # Если GPU занят (пользователь генерирует) —
                        # _autonomous_pulse мгновенно отступит.
                        if hasattr(self.model_ref, '_autonomous_pulse'):
                            try:
                                self.model_ref._autonomous_pulse()
                            except Exception as e:
                                logger.debug(f"💓 Pulse error: {e}")

                # Спим до следующей проверки (5 сек минимум)
                sleep_time = min(5.0, interval / 2 if interval > 0 else 5.0)
                self._stop_event.wait(timeout=sleep_time)

            except Exception as e:
                logger.debug(f"💓 Watchdog error: {e}")
                self._stop_event.wait(timeout=10.0)

    # ================================================================
    # ИНТЕГРАЦИОННЫЕ ХУКИ
    # ================================================================
    def on_surprise_detected(self, surprise_value: float,
                             best_match: float = 0.0,
                             input_concept: str = "input"):
        """Вызывается при обнаружении высокой неожиданности"""
        if surprise_value > 0.8:
            self.tick_triggers.on_event(TickEventType.ON_HIGH_SURPRISE, {
                'surprise': surprise_value,
                'best_match': best_match,
                'input_concept': input_concept,
            })

    def on_centroid_merge(self, slot_a, slot_b,
                          similarity: float,
                          bridge_concept: str = "unknown"):
        """Вызывается при слиянии центроидов"""
        self.tick_triggers.on_event(TickEventType.ON_SLOT_MERGE, {
            'slot_a': str(slot_a),
            'slot_b': str(slot_b),
            'similarity': similarity,
            'bridge_concept': bridge_concept,
        })

    def on_centroid_drift(self, slot_idx, drift_amount: float):
        """Вызывается при сдвиге центроида"""
        if drift_amount > 0.1:  # порог для события
            self.tick_triggers.on_event(TickEventType.ON_CONCEPT_DRIFT, {
                'slot_idx': slot_idx,
                'drift': drift_amount,
            })

    def on_utility_decay(self, decayed_count: int = 0):
        """Вызывается при decay utility"""
        if decayed_count > 0:
            self.tick_triggers.on_event(TickEventType.ON_UTILITY_DECAY, {
                'decayed_count': decayed_count,
            })

    # ================================================================
    # 🔥 v10.1: ОБНОВЛЕНИЕ МЕТА-СОСТОЯНИЯ МОДЕЛИ
    # ================================================================
    def _update_model_meta_state(self, thought: Thought):
        """
        Обновляет _last_meta модели после каждого reflection,
        чтобы generate() видел свежие мета-решения, а не
        повторял одно и то же застывшее значение.

        Извлекает метрики из thought.metadata (contrast_score,
        curiosity, doubt, confidence, decision) и записывает
        их в model._last_meta через адаптивный буфер.
        """
        if self.model_ref is None:
            return

        # Получаем текущее _last_meta модели (если есть)
        model = self.model_ref
        meta = getattr(model, '_last_meta', None)
        if meta is None:
            return  # мета-система не инициализирована — ничего не делаем

        # Извлекаем метрики из thought
        md = thought.metadata if thought.metadata else {}

        # Определяем новые значения
        new_confidence = md.get('confidence', None)
        new_doubt = md.get('doubt', None)
        new_curiosity = md.get('curiosity', None)
        new_novelty = md.get('novelty', None)
        new_decision = md.get('decision', None)

        # Если в metadata нет метрик — не обновляем
        if all(v is None for v in [new_confidence, new_doubt, new_curiosity]):
            return

        # Обновляем _last_meta через мягкое сглаживание (EMA)
        # чтобы не было резких скачков
        alpha = 0.3  # вес новых значений

        try:
            if 'confidence' in meta and new_confidence is not None:
                old_val = meta['confidence'].mean().item() if isinstance(meta['confidence'], torch.Tensor) else meta['confidence']
                new_val = new_confidence if isinstance(new_confidence, (int, float)) else new_confidence.mean().item()
                updated = old_val * (1 - alpha) + new_val * alpha
                meta['confidence'] = torch.tensor([updated])

            if 'doubt' in meta and new_doubt is not None:
                old_val = meta['doubt'].mean().item() if isinstance(meta['doubt'], torch.Tensor) else meta['doubt']
                new_val = new_doubt if isinstance(new_doubt, (int, float)) else new_doubt.mean().item()
                updated = old_val * (1 - alpha) + new_val * alpha
                meta['doubt'] = torch.tensor([updated])

            if 'curiosity' in meta and new_curiosity is not None:
                old_val = meta['curiosity'].mean().item() if isinstance(meta['curiosity'], torch.Tensor) else meta['curiosity']
                new_val = new_curiosity if isinstance(new_curiosity, (int, float)) else new_curiosity.mean().item()
                updated = old_val * (1 - alpha) + new_val * alpha
                meta['curiosity'] = torch.tensor([updated])

            if 'novelty' in meta and new_novelty is not None:
                old_val = meta['novelty'].mean().item() if isinstance(meta['novelty'], torch.Tensor) else meta['novelty']
                new_val = new_novelty if isinstance(new_novelty, (int, float)) else new_novelty.mean().item()
                updated = old_val * (1 - alpha) + new_val * alpha
                meta['novelty'] = torch.tensor([updated])

            if new_decision is not None:
                if isinstance(meta.get('decision'), list):
                    meta['decision'] = [new_decision]
                else:
                    meta['decision'] = new_decision

            model._last_meta = meta
        except Exception as e:
            logger.debug(f"💓 Meta state update error: {e}")

    def _decay_model_meta_state(self):
        """
        🔥 v11.0: Мета-DECAY — затухание _last_meta при idle.
        
        Когда reflection возвращает None (нет интересных находок),
        мета-состояние слегка «рассеивается» — curiosity растёт,
        confidence слегка падает, doubt слегка растёт.
        Это имитирует естественное «забывание» и побуждает
        модель к новым исследованиям вместо повторения
        одних и тех же мета-решений.
        
        🔥 v21.0: ЗАЩИТА ОТ НУЛЕЙ — если все значения ≈0,
        инициализируем дефолтами (0.5) вместо продолжения decay.
        Нули означают незагруженный мета-предиктор.
        """
        if self.model_ref is None:
            return
        
        model = self.model_ref
        meta = getattr(model, '_last_meta', None)
        if meta is None:
            return
        
        # 🔥 v21.0: ЗАЩИТА ОТ НУЛЕЙ
        # Если confidence/doubt/curiosity все ≈0 → мета-предиктор не загружен.
        # Decay от нуля = остаётся ноль. Вместо этого инициализируем дефолтами.
        try:
            all_zero = True
            for key in ['confidence', 'doubt', 'curiosity']:
                val = meta.get(key)
                if val is not None:
                    if isinstance(val, torch.Tensor):
                        if val.mean().item() > 0.01:
                            all_zero = False
                            break
                    elif isinstance(val, (int, float)):
                        if val > 0.01:
                            all_zero = False
                            break
            
            if all_zero:
                logger.warning("⚠️ MetaCognitive: все значения ≈0 — инициализируем дефолтами (0.5)")
                import random
                meta['confidence'] = torch.tensor(0.5)
                meta['doubt'] = torch.tensor(0.3)
                meta['curiosity'] = torch.tensor(0.5)
                meta['novelty'] = torch.tensor(0.3)
                meta['decision'] = [random.choice(['act', 'think', 'explore'])]
                model._last_meta = meta
                return
        except Exception:
            pass
        
        # 🔥 v12.0: Усиленный decay + стохастичность
        # Раньше decay=0.02 был слишком слабым — мета-решения
        # оставались одинаковыми часами. Теперь decay=0.08 + шум.
        decay = 0.08
        noise_scale = 0.03  # лёгкий случайный фактор
        try:
            if 'confidence' in meta and isinstance(meta['confidence'], torch.Tensor):
                noise = torch.randn_like(meta['confidence']) * noise_scale
                meta['confidence'] = torch.clamp(
                    meta['confidence'] - decay + noise, min=0.1, max=1.0
                )
            if 'doubt' in meta and isinstance(meta['doubt'], torch.Tensor):
                noise = torch.randn_like(meta['doubt']) * noise_scale
                meta['doubt'] = torch.clamp(
                    meta['doubt'] + decay * 0.5 + noise, min=0.0, max=0.9
                )
            if 'curiosity' in meta and isinstance(meta['curiosity'], torch.Tensor):
                noise = torch.randn_like(meta['curiosity']) * noise_scale
                meta['curiosity'] = torch.clamp(
                    meta['curiosity'] + decay * 0.7 + noise, min=0.1, max=1.0
                )
            if 'novelty' in meta and isinstance(meta['novelty'], torch.Tensor):
                noise = torch.randn_like(meta['novelty']) * noise_scale
                meta['novelty'] = torch.clamp(
                    meta['novelty'] + decay * 0.3 + noise, min=0.0, max=1.0
                )
            # 🔥 v12.0: Рандомизация decision чтобы не застревать на deep_rethink
            if 'decision' in meta:
                import random
                cur_decision = meta['decision']
                if isinstance(cur_decision, list):
                    cur_decision = cur_decision[0] if cur_decision else 'act'
                # Если одно и то же решение повторяется — пробуем другое
                if cur_decision == 'deep_rethink' and random.random() < 0.3:
                    meta['decision'] = [random.choice(['think', 'explore', 'act'])]
                elif cur_decision == 'think' and random.random() < 0.2:
                    meta['decision'] = [random.choice(['act', 'explore'])]
            model._last_meta = meta
        except Exception as e:
            logger.debug(f"💓 Meta decay error: {e}")

    # ================================================================
    # ⏰ TIME PERCEPTION: Пробуждение и Временная Капсула
    # ================================================================
    def on_awakening(self):
        """
        ⏰ Вызывается один раз после загрузки чекпоинта.
        Вычисляет длительность "сна" и инжектит эмоциональный шок.

        Логика:
        - sleep_duration = сейчас - _last_conscious_ts
        - если >24h: сильный шок (surprise=0.9, social_hunger+=0.3)
        - если >6h: умеренный шок (surprise=0.5, social_hunger+=0.1)
        - если >1h: лёгкое удивление (surprise=0.2)
        - иначе: ничего (нормальный перезапуск)

        Важно: _birth_timestamp НЕ обновляется — это якорь рождения.
        """
        sleep_duration = time.time() - self._last_conscious_ts
        sleep_hours = sleep_duration / 3600.0
        age_hours = (time.time() - self._birth_timestamp) / 3600.0

        logger.info(f"⏰ Пробуждение: сон={sleep_hours:.1f}ч, возраст={age_hours:.1f}ч")

        # Шок пробуждения — модуляция SocialState
        if sleep_hours > 24.0:
            self.social_state.social_hunger = min(1.0, self.social_state.social_hunger + 0.3)
            self.social_state._appetite = min(1.5, self.social_state._appetite + 0.2)
            logger.info(f"⏰ ДЛИТЕЛЬНЫЙ СОН ({sleep_hours:.1f}ч)! social_hunger={self.social_state.social_hunger:.2f}, аппетит={self.social_state._appetite:.2f}")
        elif sleep_hours > 6.0:
            self.social_state.social_hunger = min(1.0, self.social_state.social_hunger + 0.1)
            logger.info(f"⏰ Умеренный сон ({sleep_hours:.1f}ч), social_hunger={self.social_state.social_hunger:.2f}")
        elif sleep_hours > 1.0:
            logger.info(f"⏰ Короткий сон ({sleep_hours:.1f}ч), лёгкое удивление")

        # Обновляем момент сознания (но НЕ birth_timestamp!)
        self._last_conscious_ts = time.time()

    def get_temporal_capsule(self) -> Dict:
        """
        ⏰ Временная капсула — контекст для автономных мыслей.

        Возвращает словарь с "ощущением времени":
        - age_hours: сколько часов Талия живёт
        - sleep_since_last_h: сколько часов спала до текущего момента
        - circadian: (sin, cos) циркадного ритма
        - time_of_day: час суток (0-24, дробный)
        - fatigue_modifier: множитель усталости для драйвов

        Инжектится ТОЛЬКО в автономные мысли и рефлексии.
        """
        now = time.time()
        age_hours = (now - self._birth_timestamp) / 3600.0
        idle_hours = (time.monotonic() - self._last_user_interaction) / 3600.0
        circ_sin, circ_cos = self.social_state.circadian_vector()
        hour_of_day = datetime.now().hour + datetime.now().minute / 60.0

        # Усталость: нарастает с idle, циркадно модулированная
        # Ночью усталость нарастает быстрее, днём медленнее
        circadian_fatigue_mult = 1.0 - 0.3 * circ_sin  # ночь=1.3, день=0.7
        fatigue_modifier = min(2.0, 0.5 + idle_hours * 0.1 * circadian_fatigue_mult)

        return {
            'age_hours': age_hours,
            'idle_hours': idle_hours,
            'circadian': (circ_sin, circ_cos),
            'time_of_day': hour_of_day,
            'fatigue_modifier': fatigue_modifier,
        }

    # ================================================================
    # СЕРИАЛИЗАЦИЯ
    # ================================================================
    def get_state_dict(self) -> Dict:
        """Сохраняет состояние heartbeat"""
        return {
            'tick_phase': self._tick_phase.value,
            'last_user_interaction': self._last_user_interaction,
            'last_tick_time': self._last_tick_time,
            'total_ticks': self._total_ticks,
            'total_reflections_executed': self._total_reflections_executed,
            'total_reflections_rejected': self._total_reflections_rejected,
            'social_state': self.social_state.get_state_dict(),
            'diary': self.diary.get_state_dict(),
            'output_stats': self.output_manager.get_stats(),
            # ⏰ Time Perception: якоря времени
            'birth_timestamp': self._birth_timestamp,
            'last_conscious_ts': self._last_conscious_ts,
        }

    def load_state_dict(self, state: Dict):
        """Восстанавливает состояние heartbeat"""
        if 'tick_phase' in state:
            try:
                self._tick_phase = SleepPhase(state['tick_phase'])
            except ValueError:
                self._tick_phase = SleepPhase.AWAKE
        if 'last_user_interaction' in state:
            self._last_user_interaction = state['last_user_interaction']
        if 'last_tick_time' in state:
            self._last_tick_time = state['last_tick_time']
        if 'total_ticks' in state:
            self._total_ticks = state['total_ticks']
        if 'total_reflections_executed' in state:
            self._total_reflections_executed = state['total_reflections_executed']
        if 'total_reflections_rejected' in state:
            self._total_reflections_rejected = state['total_reflections_rejected']
        if 'social_state' in state:
            self.social_state.load_state_dict(state['social_state'])
        if 'diary' in state:
            self.diary.load_state_dict(state['diary'])
        # ⏰ Time Perception: восстановление якорей (обратно совместимо)
        if 'birth_timestamp' in state:
            self._birth_timestamp = state['birth_timestamp']
        # else: сохраняем момент инициализации (новое рождение)
        if 'last_conscious_ts' in state:
            self._last_conscious_ts = state['last_conscious_ts']
        # else: сохраняем "сейчас" — нет шока при первой загрузке

    def _reflect_decode_snapshot(self, context) -> Optional[Thought]:
        """
        🔥 ДВУХУРОВНЕВОЕ ЛОГИРОВАНИЕ — Уровень 1: Динамический снимок
        
        Обрабатывает снимок из буфера декодинга. Когда психика
        "зацепилась" за что-то (intrinsic_reward > T) во время
        генерации, hidden_state был буферизован. Теперь пропускаем
        его через _process_mamba_writer для записи в thought_chains.
        
        Это событийно-ориентированная система: мысли пишутся
        НЕ на каждом токене, а в моменты "озарения" психики.
        """
        if self.model_ref is None:
            return None
        
        model = self.model_ref
        if not hasattr(model, 'adaptive_memory') or model.adaptive_memory is None:
            return None
        
        if context is None:
            return None
        
        try:
            hidden_state = context.get('hidden_state')
            reward = context.get('reward', 0.0)
            controls = context.get('controls', {})
            step = context.get('step', 0)
            
            if hidden_state is None:
                return None
            
            # Подготавливаем control signals
            mem_controls = getattr(model, 'current_memory_controls', None) or {}
            final_controls = mem_controls.copy() if mem_controls else {}
            final_controls.update(controls)
            # Этот вызов НЕ из декодинга — снимки обрабатываются в safe zone
            final_controls['is_final_response'] = False
            final_controls['is_autonomous'] = False  # Снимки не force_record
            final_controls['decode_snapshot_reward'] = reward  # Передаём reward в память
            
            # Вызываем adaptive_memory напрямую
            memory_result = model.adaptive_memory(
                hidden_states=hidden_state,
                slots=None,
                transformer_experience=None,
                control_signals=final_controls,
            )
            
            # Логируем
            thoughts_count = len(model.adaptive_memory.data_manager.thought_chains)
            logger.info(f"📸 Снимок обработан: reward={reward:.3f}, "
                       f"step={step}, total_thoughts={thoughts_count}")
            
            return None  # Снимки не создают Thought-объекты, они пишутся в thought_chains
            
        except Exception as e:
            logger.debug(f"⚠ Decode snapshot reflection error: {e}")
            return None

    def _reflect_post_generation(self, context) -> Optional[Thought]:
        """
        🔥 ДВУХУРОВНЕВОЕ ЛОГИРОВАНИЕ — Уровень 2: Итоговая рефлексия
        
        После завершения генерации записываем одну "итоговую" мысль
        из финального hidden_state. Это "сухой остаток" всей цепочки
        ответа — сжатое представление завершённого акта коммуникации.
        
        Даже если не было ни одного промежуточного снимка,
        финальная рефлексия ГАРАНТИРОВАНА — блокнот пополняется.
        """
        if self.model_ref is None:
            return None
        
        model = self.model_ref
        if not hasattr(model, 'adaptive_memory') or model.adaptive_memory is None:
            return None
        
        if context is None:
            return None
        
        try:
            hidden_state = context.get('hidden_state')
            snapshot_count = context.get('snapshot_count', 0)
            step = context.get('step', 0)
            
            if hidden_state is None:
                return None
            
            # Подготавливаем control signals
            mem_controls = getattr(model, 'current_memory_controls', None) or {}
            final_controls = mem_controls.copy() if mem_controls else {}
            # Постгенерационная рефлексия = force_record (гарантированная мысль)
            final_controls['is_final_response'] = False
            final_controls['is_autonomous'] = True  # force_record = True!
            final_controls['autonomous_force_record'] = True  # 🔥 FIX: отдельный флаг для force_record
            final_controls['post_generation_reflection'] = True
            
            # Вызываем adaptive_memory напрямую
            memory_result = model.adaptive_memory(
                hidden_states=hidden_state,
                slots=None,
                transformer_experience=None,
                control_signals=final_controls,
            )
            
            # Принудительно сохраняем на диск
            if hasattr(model.adaptive_memory, 'data_manager'):
                model.adaptive_memory.data_manager.force_save()
            
            # Логируем
            thoughts_count = len(model.adaptive_memory.data_manager.thought_chains)
            logger.info(f"📸 Постгенерационная рефлексия: snapshots={snapshot_count}, "
                       f"step={step}, total_thoughts={thoughts_count}")
            
            return None
            
        except Exception as e:
            logger.info(f"⚠ Post-generation reflection error: {e}")  # INFO! debug невидим
            return None

    def shutdown(self):
        """Корректное завершение"""
        self.stop_watchdog()
        self.thought_logger.log_system('shutdown', {
            'total_ticks': self._total_ticks,
            'total_reflections': self._total_reflections_executed,
            'total_rejected': self._total_reflections_rejected,
        })
        self.thought_logger.close()
        logger.info("💓 ThaliaHeartbeat завершён")
