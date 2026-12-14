import numpy as np

class OneEuroFilter:
    """
        - min_cutoff: Minimum cutoff frequency (lower = more smoothing)
        - beta: Speed coefficient (higher = more responsive to speed changes)
        - d_cutoff: Cutoff frequency for derivative
    """
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None
    
    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            self.t_prev = t
            return x
        
        dt = t - self.t_prev
        if dt <= 0:
            dt = 0.001  # division by zero
        
        dx = (x - self.x_prev) / dt
        
        # smooth the derivative
        alpha_d = self._smoothing_factor(dt, self.d_cutoff)
        dx_smooth = self._exponential_smoothing(alpha_d, dx, self.dx_prev)
        
        # calculate adaptive cutoff frequency
        cutoff = self.min_cutoff + self.beta * abs(dx_smooth)
        
        # smooth the value
        alpha = self._smoothing_factor(dt, cutoff)
        x_smooth = self._exponential_smoothing(alpha, x, self.x_prev)
        
        # update state
        self.x_prev = x_smooth
        self.dx_prev = dx_smooth
        self.t_prev = t
        
        return x_smooth
    
    @staticmethod
    def _smoothing_factor(dt, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    
    @staticmethod
    def _exponential_smoothing(alpha, x, x_prev):
        return alpha * x + (1.0 - alpha) * x_prev


class LandmarkSmoother:
    """
    Applies One Euro Filter to all pose landmarks.
    """
    def __init__(self, min_cutoff=1.0, beta=0.007):
        self.filters = {}
        self.min_cutoff = min_cutoff
        self.beta = beta
    
    def smooth_landmarks(self, landmarks, timestamp_sec):
        smoothed = []
        for i, landmark in enumerate(landmarks):
            for coord in ['x', 'y', 'z']:
                key = f"{i}_{coord}"
                if key not in self.filters:
                    self.filters[key] = OneEuroFilter(
                        min_cutoff=self.min_cutoff,
                        beta=self.beta
                    )
            x_smooth = self.filters[f"{i}_x"](landmark.x, timestamp_sec)
            y_smooth = self.filters[f"{i}_y"](landmark.y, timestamp_sec)
            z_smooth = self.filters[f"{i}_z"](landmark.z, timestamp_sec)
            smoothed_landmark = type(landmark)(
                x=x_smooth,
                y=y_smooth,
                z=z_smooth,
                visibility=landmark.visibility
            )
            smoothed.append(smoothed_landmark)
        return smoothed
    
    def reset(self):
        self.filters.clear()