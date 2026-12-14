import cv2
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import multiprocessing as mp_proc

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

from utils.draw_utils import *
from core.analyzer import GeometricAnalyzer
from core.preprocessing import LandmarkSmoother
from core.graph import Neo4jCoach
from core.reasoner import CorrectionSystem

# Config
MODEL_NAME = 'pose_landmarker_heavy.task' 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', MODEL_NAME)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
EXERCISE = 'squat'

N4J_URI = 'bolt://localhost:7687'
N4J_USER = 'neo4j'
N4J_PWD = '12345678'
N4J_DB = 'test'

# Global vars
latest_result = None
is_processing = False

world_smoother = LandmarkSmoother(
    min_cutoff=0.1,  # lower = more smoothing
    beta=20         # responsiveness to speed
)
image_smoother = LandmarkSmoother(
    min_cutoff=0.1,
    beta=20
)

# 3D plotting worker
def plot_worker(queue: mp_proc.Queue):
    connections = solutions.pose.POSE_CONNECTIONS
    
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=-50, azim=164, roll=-78)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1]); ax.set_zlim([-1, 1])
    ax.invert_yaxis()
    
    lines = [ax.plot([], [], [], 'b-', linewidth=2)[0] for _ in connections]
    
    plt.ion()
    plt.show(block=False)

    while True:
        try:
            # Flush queue
            data = queue.get(timeout=0.1)
            while not queue.empty():
                try:
                    data = queue.get_nowait()
                except:
                    pass
            
            if data is None:
                break

            # Update lines
            points = np.array([[lm.x, lm.y, lm.z] for lm in data])
            for i, (start, end) in enumerate(connections):
                lines[i].set_data([points[start,0], points[end,0]], [points[start,1], points[end,1]])
                lines[i].set_3d_properties([points[start,2], points[end,2]])
            
            fig.canvas.flush_events()

        except mp_proc.queues.Empty:
            fig.canvas.flush_events()
            continue
        except Exception:
            break
    plt.close(fig)

def result_callback(result, output_image, timestamp_ms):
    global latest_result, is_processing
    latest_result = result
    is_processing = False # unlock the processing flag so the main loop can send the next frame

# Main loop
def run_webcam_inference():
    global is_processing
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    # Start plotter
    plot_queue = mp_proc.Queue()
    plot_p = mp_proc.Process(target=plot_worker, args=(plot_queue,), daemon=True)
    plot_p.start()

    # Configure MediaPipe
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        result_callback=result_callback,
        num_poses=1
    )

    # Init feedback system
    analyzer = GeometricAnalyzer()
    coach = Neo4jCoach(N4J_URI, N4J_USER, N4J_PWD, N4J_DB)
    correction_sys = CorrectionSystem(display_duration=5.0)

    # Start capture
    cap = cv2.VideoCapture(0)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    fps = 0
    prev_inference_time = time.time()

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        print("Running. Press 'q' to exit.")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # Only send to MediaPipe if the previous frame is finished
            if not is_processing:
                is_processing = True

                # Calculate inference FPS
                curr_time = time.time()
                timestamp_ms = int(curr_time * 1000)

                delta = curr_time - prev_inference_time
                if delta > 0:
                    fps = (0.9 * fps) + (0.1 * (1 / delta)) # moving average
                    
                prev_inference_time = curr_time

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                landmarker.detect_async(mp_image, timestamp_ms)

            # Copy to prevent race conditions
            curr_result = latest_result

            if not curr_result:
                continue

            world_poses = curr_result.pose_world_landmarks
            image_poses = curr_result.pose_landmarks

            if not world_poses or not image_poses:
                continue

            world_landmarks = world_poses[0]
            image_landmarks = image_poses[0]

            # Apply smoothing
            world_landmarks =  world_smoother.smooth_landmarks(world_landmarks, timestamp_ms / 1000.0)
            image_landmarks =  image_smoother.smooth_landmarks(image_landmarks, timestamp_ms / 1000.0)

            # Draw landmarks
            frame = draw_landmarks_on_image(frame, image_landmarks)

            # Analyze geometry
            curr_result.pose_world_landmarks = [world_landmarks]
            curr_result.pose_landmarks = [image_landmarks]
            features = analyzer.analyze(curr_result, timestamp_ms)
            features['exercise'] = EXERCISE
            #print(features)

            # Draw stats box
            frame = draw_stats_overlay(frame, features)

            # KG inference
            correction_text = ""
            try:
                graph_result = coach.evaluate_pose(features)

                correction_text = correction_sys.update(graph_result, timestamp_ms)
                
                if graph_result:
                    status = graph_result.get('current_status', 'Unknown')
                    #print(graph_result)
                    
            except Exception as e:
                print(f"Graph Error: {e}")
            
            frame = draw_correction_overlay(frame, correction_text)
            
            # Send to plotter
            if plot_queue.empty():
                if not curr_result.pose_landmarks or len(curr_result.pose_landmarks) == 0:
                    continue
                plot_queue.put(curr_result.pose_landmarks[0])

            # Draw FPS
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

            # Show frame
            cv2.imshow('Live Pose', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    plot_queue.put(None)
    plot_p.join()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    mp_proc.freeze_support()
    run_webcam_inference()