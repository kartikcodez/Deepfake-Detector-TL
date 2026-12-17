
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path


def create_detector(model_path, confidence=0.5):

    base_options = python.BaseOptions(
        model_asset_path=str(model_path)
    )

    options = vision.FaceDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=confidence
    )

    return vision.FaceDetector.create_from_options(options)


def detect_faces(image, detector):

    rgb_image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = detector.detect(mp_image)

    return result.detections


def draw_detections(image, detections):

    annotated = image.copy()

    height, width = image.shape[:2]

    for detection in detections:

        bbox = detection.bounding_box

        x = bbox.origin_x
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        confidence = detection.categories[0].score

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            f"Face: {confidence:.2f}",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        for keypoint in detection.keypoints:

            kx = int(keypoint.x * width)
            ky = int(keypoint.y * height)

            cv2.circle(
                annotated,
                (kx, ky),
                4,
                (0, 0, 255),
                -1
            )

    if not detections:
        label = "No faces detected"
    else:
        label = f"Faces: {len(detections)}"

    cv2.putText(
        annotated,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return annotated


def main():

    base_dir = Path(__file__).parent

    model_path = (
        base_dir / "models" /
        "blaze_face_short_range.tflite"
    )

    input_dir = base_dir / "outputs" / "frames"

    output_dir = (
        base_dir / "outputs" / "detected_frames"
    )

    if not input_dir.is_dir():
        print("Input frames directory not found.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    supported_formats = {".jpg", ".jpeg", ".png"}

    images = sorted(
        path for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    if not images:
        print("No images found.")
        return

    processed = 0
    images_with_faces = 0
    total_faces = 0
    saved_count = 0

    with create_detector(model_path) as detector:

        for image_path in images:

            image = cv2.imread(str(image_path))

            if image is None:
                print("Skipping:", image_path.name)
                continue

            detections = detect_faces(image, detector)

            annotated = draw_detections(
                image, detections
            )

            num_faces = len(detections)

            processed += 1
            total_faces += num_faces

            if num_faces > 0:
                images_with_faces += 1

            output_path = output_dir / image_path.name

            if cv2.imwrite(str(output_path), annotated):
                saved_count += 1
            else:
                print("Failed to save:", image_path.name)

            print(
                f"{image_path.name}: "
                f"{num_faces} face(s) detected"
            )

    print("\nBatch face detection completed!")
    print("Images processed:", processed)
    print("Images with faces:", images_with_faces)
    print("Total face detections:", total_faces)
    print("Images saved:", saved_count)

    if processed > 0:
        coverage = images_with_faces / processed * 100
        print(f"Detection coverage: {coverage:.2f}%")


if __name__ == "__main__":
    main()
