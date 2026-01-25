import cv2
import os

def extract_frames(video_path, output_dir, frame_rate=15, max_frames=None, resize=(128, 128), start_index=0, crop=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return start_index

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Option to crop (default = False)
    if crop:
        start_frame = int(total_frames * 0.25)
        end_frame = int(total_frames * 0.84)
    else:
        start_frame = 0
        end_frame = total_frames

    os.makedirs(output_dir, exist_ok=True)

    frame_count, saved_count = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret or frame_count > end_frame:
            break

        if frame_count >= start_frame:
            if frame_count % frame_rate == 0:
                frame_filename = os.path.join(output_dir, f"frame_{start_index:04d}.jpg")
                resized_frame = cv2.resize(frame, resize)
                cv2.imwrite(frame_filename, resized_frame)
                start_index += 1
                saved_count += 1

                if max_frames and saved_count >= max_frames:
                    break

        frame_count += 1

    cap.release()
    print(f"Saved {saved_count} frames from {video_path} to {output_dir}")
    return start_index


def process_videos(root_input="videos", root_output="frames", frame_rate=5, max_frames=None, crop=False):
    for subdir, _, files in os.walk(root_input):
        video_files = [f for f in files if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))]
        if not video_files:
            continue

        relative_path = os.path.relpath(subdir, root_input)
        output_dir = os.path.join(root_output, relative_path)

        frame_index = 0
        for file in video_files:
            video_path = os.path.join(subdir, file)
            frame_index = extract_frames(video_path, output_dir, frame_rate, max_frames, start_index=frame_index, crop=crop)


if __name__ == "__main__":
    input_videos = "video_data"  
    output_frames = "frames"      

    # set crop=True if you want to keep the 25%–84% cut
    process_videos(input_videos, output_frames, frame_rate=5, max_frames=None, crop=True)
