import cv2
import numpy as np
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

# Helper for the UI
def draw_stats_overlay(image, features):
    """Draws a semi-transparent box with feature stats"""
    if not features:
        return image
    
    # UI Config
    start_x, start_y = 10, 60
    line_height = 25
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_color = (255, 255, 255)
    bg_color = (0, 0, 0)
    padding = 10
    
    # Calculate box size
    num_items = len(features)
    box_width = 220
    box_height = (num_items * line_height) + padding

    # Draw semi-transparent background
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (start_x, start_y),
        (start_x + box_width, start_y + box_height),
        bg_color,
        -1
    )
    alpha = 0.6
    image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    for i, (key, val) in enumerate(features.items()):
        # formatting: "knee_angle_r" → "Knee Angle R"
        desc = key.replace("_", " ").title()

        y_pos = start_y + padding + (i * line_height) + 10

        if isinstance(val, (int, float)):
            formatted_val = f"{val:.4f}"
        else:
            formatted_val = str(val)

        text = f"{desc}: {formatted_val}"
        cv2.putText(
            image,
            text,
            (start_x + 10, y_pos),
            font,
            font_scale,
            font_color,
            1,
            cv2.LINE_AA
        )
    
    return image

def wrap_text_cv2(text, font, font_scale, thickness, max_width):
    words = text.split(' ')
    lines = []
    current_line = ""

    for word in words:
        test_line = current_line + (" " if current_line else "") + word
        (w, _), _ = cv2.getTextSize(test_line, font, font_scale, thickness)

        if w <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word

    if current_line:
        lines.append(current_line)

    return lines


def draw_correction_overlay(image, text):
    """Create correction text box"""
    if not text:
        return image

    h, w, _ = image.shape

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    text_color = (255, 255, 255)
    bg_color = (0, 0, 255)
    alpha = 0.7

    box_padding_x = 20
    box_padding_y = 15
    line_spacing = 8
    side_margin = 30

    max_text_width = w - (side_margin * 2) - (box_padding_x * 2)

    lines = wrap_text_cv2(text, font, font_scale, thickness, max_text_width)

    # Measure line height
    (_, text_h), _ = cv2.getTextSize("Ag", font, font_scale, thickness)
    line_h = text_h + line_spacing

    box_w = min(
        max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
        + box_padding_x * 2,
        w - side_margin * 2
    )

    box_h = (line_h * len(lines)) + box_padding_y * 2 - line_spacing

    x_start = (w - box_w) // 2
    y_start = h - box_h - 30

    # Create overlay
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (x_start, y_start),
        (x_start + box_w, y_start + box_h),
        bg_color,
        -1
    )

    image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    y_text = y_start + box_padding_y + text_h

    for line in lines:
        (line_w, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        x_text = x_start + (box_w - line_w) // 2
        cv2.putText(image, line, (x_text, y_text),
                    font, font_scale, text_color, thickness, cv2.LINE_AA)
        y_text += line_h

    return image


def draw_landmarks_on_image(rgb_image, pose_landmarks):
    """Draws the pose landmarks on the image as a skeleton"""
    annotated_image = np.copy(rgb_image)
    pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    pose_landmarks_proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z)
        for landmark in pose_landmarks
    ])
    solutions.drawing_utils.draw_landmarks(
        annotated_image,
        pose_landmarks_proto,
        solutions.pose.POSE_CONNECTIONS,
        solutions.drawing_styles.get_default_pose_landmarks_style()
    )
    return annotated_image