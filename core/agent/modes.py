"""Agent reasoning modes."""
from enum import Enum


class Mode(str, Enum):
    INTUITIVE = "intuitive"
    FORMAL = "formal"
    RESEARCH = "research"
    PROBLEM = "problem"

    @classmethod
    def from_str(cls, s: str) -> "Mode":
        try:
            return cls(s.lower())
        except ValueError:
            return cls.INTUITIVE
