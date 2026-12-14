import numpy as np
import mediapipe as mp

class GeometricAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.exercise = 'squat'
        
        self.prev_norm_joints_y = {}  # { mp_pose.PoseLandmark enum: y_position }
        self.prev_timestamp_ms = None
        
        self.ema_velocities = {}  # { joint_enum: smoothed velocity }
        self.ema_alpha = 0.3  # Smoothing factor

        # Punch detection (bsquat): rising-edge elbow extension per arm + 2s inactivity timer
        self.punch_ext_angle = 120.0   # elbow angle (deg) counted as an extended punch
        self.punch_window_ms = 2000.0  # 2s timer; timestamps already encode fps
        self.prev_elbow_angle = {}     # { 'L'/'R': previous elbow angle }
        self.last_punch_ms = None      # time of last detected punch (or window start)

    def reset(self):
        self.prev_norm_joints_y.clear()
        self.prev_timestamp_ms = None
        self.ema_velocities.clear()
        self.prev_elbow_angle.clear()
        self.last_punch_ms = None

    def analyze(self, landmarks_result, timestamp_ms):
        """
        Args:
            landmarks_result: MediaPipe pose results object.
            timestamp_ms: Current frame timestamp.
        """

        features = {
            'knee_angle': None,         # Left knee flexion angle (degrees)
            'hip_angle': None,          # Left hip flexion angle (degrees)
            'trunk_f_lean': None,       # Trunk forward lean angle from vertical (degrees)
            'knee_velocity': 0.0,       # Vertical knee velocity (m/s, EMA-smoothed)
            'hip_velocity': 0.0,        # Vertical hip velocity (m/s, EMA-smoothed)
            'knee_distance': None,       # 3D Distance between knees (meters)
            'ankle_distance': None,       # 3D Distance between ankles (meters)
            'wrist_feet_distance': None,       # Verticald istance from left wrist to left foot index (meters)
            'elbow_head_offset': None,       # Z-axis depth offset between left elbow and head (meters)
            'wrist_body_distance': None,     # Horizontal (x-z) distance of left wrist from torso center (meters) - ajrope
            'hip_knee_vertical': None,       # Vertical separation between left hip and left knee (meters) - hknees
            'wrist_hip_vertical': None,      # Vertical separation between left wrist and left hip (meters) - hknees hands
            'elbow_angle': None,             # Left shoulder-elbow-wrist angle (degrees), ~180 when arm extended - bsquat
            'wrist_head_distance': None,     # 3D distance from left wrist to nose (meters), small when hands behind head - sgators
            'punch_timeout': None,           # bsquat: True when no punch (either arm) detected within the 2s window
            'punch_ext_angle': f"-- / {self.punch_ext_angle:.0f}"  # bsquat: on-screen "elbow angle / punch threshold" (deg)
        }

        if not landmarks_result or not landmarks_result.pose_world_landmarks or not landmarks_result.pose_landmarks:
            return features

        # World landmarks (meters)
        world_lm = landmarks_result.pose_world_landmarks[0]
        # Normalized landmarks (screen 0.0-1.0)
        norm_lm  = landmarks_result.pose_landmarks[0]

        PL = self.mp_pose.PoseLandmark

        # Extract world vectors as np arrays
        l_shoulder_w = self._get_vec(world_lm, PL.LEFT_SHOULDER)
        l_hip_w      = self._get_vec(world_lm, PL.LEFT_HIP)
        l_knee_w     = self._get_vec(world_lm, PL.LEFT_KNEE)
        l_ankle_w    = self._get_vec(world_lm, PL.LEFT_ANKLE)
        l_wrist_w    = self._get_vec(world_lm, PL.LEFT_WRIST)
        l_foot_w     = self._get_vec(world_lm, PL.LEFT_FOOT_INDEX)
        l_elbow_w    = self._get_vec(world_lm, PL.LEFT_ELBOW)
        
        nose_w       = self._get_vec(world_lm, PL.NOSE)
        
        r_shoulder_w = self._get_vec(world_lm, PL.RIGHT_SHOULDER)
        r_hip_w      = self._get_vec(world_lm, PL.RIGHT_HIP)
        r_knee_w     = self._get_vec(world_lm, PL.RIGHT_KNEE)
        r_ankle_w    = self._get_vec(world_lm, PL.RIGHT_ANKLE)
        r_elbow_w    = self._get_vec(world_lm, PL.RIGHT_ELBOW)
        r_wrist_w    = self._get_vec(world_lm, PL.RIGHT_WRIST)
        
        mid_shoulder_w = (l_shoulder_w + r_shoulder_w) / 2.0
        mid_hip_w      = (l_hip_w + r_hip_w) / 2.0

        # Calculate angles
        features['knee_angle'] = self._calculate_angle_3d(l_hip_w, l_knee_w, l_ankle_w)
        features['hip_angle'] = self._calculate_angle_3d(l_knee_w, l_hip_w, l_shoulder_w)
        features['trunk_f_lean'] = self._calculate_trunk_f_lean(mid_hip_w, mid_shoulder_w)

        # Calculate knee distance (3D Euclidean distance in meters)
        features['knee_distance'] = round(np.linalg.norm(l_knee_w - r_knee_w), 4)

        # Calculate ankle distance 
        features['ankle_distance'] = round(np.linalg.norm(l_ankle_w - r_ankle_w), 4)

        # Calculate toe feet vertical distance
        features['wrist_feet_distance'] = round(abs(float(l_wrist_w[1] - l_foot_w[1])), 4)

        # Calculate elbow head distance along Z-axis
        features['elbow_head_offset'] = round(float(l_elbow_w[2] - nose_w[2]), 4)

        # Horizontal (x-z plane) distance of left wrist from torso center - arms away from body (ajrope)
        wrist_offset_xz = np.array([l_wrist_w[0] - mid_shoulder_w[0], l_wrist_w[2] - mid_shoulder_w[2]])
        features['wrist_body_distance'] = round(float(np.linalg.norm(wrist_offset_xz)), 4)

        # Vertical separation between left hip and left knee - knee raise height (hknees)
        features['hip_knee_vertical'] = round(abs(float(l_hip_w[1] - l_knee_w[1])), 4)

        # Vertical separation between left wrist and left hip - hands height (hknees)
        features['wrist_hip_vertical'] = round(abs(float(l_wrist_w[1] - l_hip_w[1])), 4)

        # Left shoulder-elbow-wrist angle - arm extension / punch (bsquat)
        features['elbow_angle'] = self._calculate_angle_3d(l_shoulder_w, l_elbow_w, l_wrist_w)

        # 3D distance from left wrist to nose - hands behind head (sgators)
        features['wrist_head_distance'] = round(float(np.linalg.norm(l_wrist_w - nose_w)), 4)

        # Punch detection (bsquat): rising edge into extension on either arm resets a 2s timer
        r_elbow_angle = self._calculate_angle_3d(r_shoulder_w, r_elbow_w, r_wrist_w)
        punched = False
        for side, ang in (('L', features['elbow_angle']), ('R', r_elbow_angle)):
            prev = self.prev_elbow_angle.get(side)
            if prev is not None and prev < self.punch_ext_angle <= ang:
                punched = True
            self.prev_elbow_angle[side] = ang
        if self.last_punch_ms is None or punched:
            self.last_punch_ms = timestamp_ms
        features['punch_timeout'] = (timestamp_ms - self.last_punch_ms) >= self.punch_window_ms
        features['punch_ext_angle'] = f"{features['elbow_angle']:.0f} / {self.punch_ext_angle:.0f}"

        # Calculate velocities using normalized coords
        # Calculate scale factor (meters per normalized unit) using shoulders-to-hips (torso)
        torso_height_world = np.linalg.norm(mid_shoulder_w - mid_hip_w)
    
        l_sh_n = self._get_vec(norm_lm, PL.LEFT_SHOULDER)
        r_sh_n = self._get_vec(norm_lm, PL.RIGHT_SHOULDER)
        l_hip_n = self._get_vec(norm_lm, PL.LEFT_HIP)
        r_hip_n = self._get_vec(norm_lm, PL.RIGHT_HIP)
        
        mid_sh_n = (l_sh_n + r_sh_n) / 2.0
        mid_hip_n = (l_hip_n + r_hip_n) / 2.0
        
        torso_height_norm = np.linalg.norm(mid_sh_n - mid_hip_n)

        scale_factor = 0.0
        if torso_height_norm > 0:
            scale_factor = torso_height_world / torso_height_norm

        # Calculate velocities 
        current_norm_joints_y = {
            PL.LEFT_KNEE: norm_lm[PL.LEFT_KNEE].y,
            PL.LEFT_HIP:  norm_lm[PL.LEFT_HIP].y
        }

        # current_world_joints_y = {
        #     PL.LEFT_KNEE: world_lm[PL.LEFT_KNEE].y,
        #     PL.LEFT_HIP:  world_lm[PL.LEFT_HIP].y
        # }

        features['knee_velocity'] = self._calculate_scaled_velocity(
            current_norm_joints_y[PL.LEFT_KNEE], 
            PL.LEFT_KNEE, 
            timestamp_ms,
            scale_factor
        )
        
        features['hip_velocity'] = self._calculate_scaled_velocity(
            current_norm_joints_y[PL.LEFT_HIP], 
            PL.LEFT_HIP, 
            timestamp_ms,
            scale_factor
        )

        # Update state
        self.prev_norm_joints_y = current_norm_joints_y
        self.prev_timestamp_ms = timestamp_ms
        
        return features

    # ---------------------------------------------------------
    # Helper functions
    # ---------------------------------------------------------

    def _get_vec(self, landmarks, index):
        lm = landmarks[index]
        return np.array([lm.x, lm.y, lm.z])

    def _calculate_angle_3d(self, a, b, c):
        ba = a - b
        bc = c - b
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)

        if norm_ba == 0 or norm_bc == 0:
            return 0.0
        
        dot = np.dot(ba, bc)
        rad = np.arccos(np.clip(dot / (norm_ba * norm_bc), -1.0, 1.0))
        return round(np.degrees(rad), 2)

    def _calculate_trunk_f_lean(self, hip_center, shoulder_center):
        spine_vec = shoulder_center - hip_center
        vertical_vec = np.array([0.0, -1.0, 0.0]) # Up

        norm_spine = np.linalg.norm(spine_vec)
        if norm_spine == 0:
            return 0.0

        dot = np.dot(spine_vec, vertical_vec)
        rad = np.arccos(np.clip(dot / norm_spine, -1.0, 1.0))

        return round(np.degrees(rad), 2)

    def _calculate_scaled_velocity(self, current_y_norm, joint_enum, current_time_ms, scale_factor):
        """
        Calculates velocity converting normalized screen coordinates to real-world meters
        Applies exponential moving average for smoothing
        """
        if self.prev_timestamp_ms is None or joint_enum not in self.prev_norm_joints_y:
            return 0.0

        # dy in normalized units (positive = down, negative = up)
        prev_y_norm = self.prev_norm_joints_y[joint_enum]
        dt = (current_time_ms - self.prev_timestamp_ms) / 1000.0
        if dt <= 0:
            return self.ema_velocities.get(joint_enum, 0.0) # return previous value if available

        
        dy_norm = current_y_norm - prev_y_norm
        
        # Convert to meters
        dy_meters = dy_norm * scale_factor
        
        # Invert the sign to have velocity relative to up
        raw_velocity = -dy_meters / dt
        
        # Apply EMA smoothing
        if joint_enum in self.ema_velocities:
            smoothed_velocity = (self.ema_alpha * raw_velocity + 
                            (1 - self.ema_alpha) * self.ema_velocities[joint_enum])
        else:
            smoothed_velocity = raw_velocity
        
        # Update EMA state
        self.ema_velocities[joint_enum] = smoothed_velocity
        
        return round(smoothed_velocity, 5)