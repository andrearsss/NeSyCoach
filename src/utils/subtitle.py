from dataclasses import dataclass

# Default matching window (seconds); 3, 6 and 9 s are all evaluated in the sensitivity analysis
DEFAULT_WINDOW = 6.0

@dataclass
class Subtitle:
    index: int
    start_time: float  # seconds
    end_time: float    # seconds
    text: str
    
    def start_offset(self, other: 'Subtitle') -> float:
        """
        Absolute difference between the start times of this subtitle and `other`.
        """
        return abs(other.start_time - self.start_time)

    def starts_within(self, other: 'Subtitle', window: float = DEFAULT_WINDOW) -> bool:
        """
        Check whether `other` starts strictly within window/2 seconds of this subtitle's start:
            |other.start_time - self.start_time| < window/2
        """
        return self.start_offset(other) < window / 2.0