
from abc import ABC, abstractmethod
from pathlib import Path

from researchpilot.models import Document


class DocumentParser(ABC):

    @abstractmethod
    def parse(self, file_path: Path) -> Document:
        pass
