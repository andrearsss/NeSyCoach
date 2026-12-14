import json
import os

def format_timestamp(seconds):
    """Converts seconds into SRT timestamp format: HH:MM:SS,mmm"""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    msecs = int((seconds % 1) * 1000)
    return f"{hrs:02}:{mins:02}:{secs:02},{msecs:03}"

def json_to_srt(json_data, output_folder="subtitles", fps=30):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created directory: {output_folder}")

    for entry in json_data:
        video_path = entry.get("long_range_video_file", "output.mp4")
        base_name = os.path.basename(video_path).replace(".mp4", ".srt")
        srt_filepath = os.path.join(output_folder, base_name)
        
        feedbacks = entry.get("feedbacks", [])
        if not feedbacks:
            continue

        srt_content = []
        subtitle_index = 1
        i = 0
        total_frames = len(feedbacks)
        
        while i < total_frames:
            text = feedbacks[i].strip()
            start_frame = i
            
            while i < total_frames and feedbacks[i].strip() == text:
                i += 1
            end_frame = i
            
            if text:
                start_time = start_frame / fps
                end_time = end_frame / fps
                
                srt_content.append(f"{subtitle_index}")
                srt_content.append(f"{format_timestamp(start_time)} --> {format_timestamp(end_time)}")
                srt_content.append(f"{text}\n")
                subtitle_index += 1

        with open(srt_filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_content))
        
        print(f"Saved: {srt_filepath}")

if __name__ == "__main__":
    input_filename = 'feedbacks_long_range.json' 
    
    if os.path.exists(input_filename):
        with open(input_filename, 'r') as f:
            data = json.load(f)
            json_to_srt(data, output_folder="video_subtitles")
    else:
        print(f"Error: {input_filename} not found.")