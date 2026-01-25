import cv2
import numpy as np
import random
import os

def preprocess_image(img_path, augment=False, img_size=(128, 128)):
    img = cv2.imread(img_path)
    if img is None:
        return None

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    img = cv2.resize(img, img_size)

    if augment:
        # Random horizontal flip
        if random.random() > 0.5:
            img = cv2.flip(img, 1)

        # Random rotation
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((img_size[0]//2, img_size[1]//2), angle, 1)
        img = cv2.warpAffine(img, M, img_size, borderMode=cv2.BORDER_REFLECT_101)

        # Random shift
        tx, ty = random.randint(-10, 10), random.randint(-10, 10)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, M, img_size, borderMode=cv2.BORDER_REFLECT_101)

        # Random brightness/contrast
        alpha = random.uniform(0.9, 1.1)  # contrast
        beta = random.randint(-20, 20)    # brightness shift in pixel values
        img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

    return img

def preprocess_all_data(input_dir="frames", output_dir="framedata_flattened", augment=False, img_size=(128, 128)):
    processed_count, skipped_count = 0, 0
    classes_processed = set()

    for root, _, files in os.walk(input_dir):
        frames = [f for f in files if f.lower().endswith('.jpg')]

        for frame in frames:
            frame_path = os.path.join(root, frame)

            label = os.path.basename(root)
            classes_processed.add(label)

            output_folder = os.path.join(output_dir, label)
            os.makedirs(output_folder, exist_ok=True)

            processed_frame = preprocess_image(frame_path, augment=augment, img_size=img_size)
            if processed_frame is None:
                skipped_count += 1
                continue

            save_path = os.path.join(output_folder, frame)
            cv2.imwrite(save_path, processed_frame)   # ✅ save as uint8 clean image
            processed_count += 1

    print(f"Preprocessing done! Saved to: {output_dir}")
    print(f"Processed: {processed_count}, Skipped: {skipped_count}, Classes: {len(classes_processed)}")

    return {
        "processed_count": processed_count,
        "skipped_count": skipped_count,
        "classes_processed": len(classes_processed),
        "output_folder": output_dir
    }

if __name__ == "__main__":
    INPUT_DIR = "frames"
    OUTPUT_DIR = "framedata_flattened"
    AUGMENT = True  # Set False if you don’t want augmentations

    preprocess_all_data(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR, augment=AUGMENT)
