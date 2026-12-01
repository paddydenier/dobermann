from abc import ABC, abstractmethod
from typing import Generic, TypeVar

T = TypeVar("T")


class Preprocessor(ABC, Generic[T]):
    @abstractmethod
    def process(self, input: T) -> list[str]: ...
