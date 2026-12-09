"""Общие синглтоны, к которым роуты обращаются через этот модуль.

Роутеры зовут `deps.get_queue()`, а не импортируют функцию к себе: так тест
подменяет очередь, хранилище голосов, парсер диалога или реестр движков в одном
месте, и подмена видна всем роутерам сразу.
"""

from ..dialogue_parser import parse_dialogue
from ..engines.registry import created_engines
from ..job_queue import get_queue
from ..voices_store import get_store

__all__ = ["created_engines", "get_queue", "get_store", "parse_dialogue"]
