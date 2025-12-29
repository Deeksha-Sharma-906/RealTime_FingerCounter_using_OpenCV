import cv2
import numpy as np
from sklearn.metrics import pairwise

# Global variables
background = None
accumulated_weight = 0.5

# Region Of Interest (adjust if needed)
roi_top = 20
roi_bottom = 300
roi_right = 300
roi_left = 600


# Calculate accumulated weight average (background)
def calc_accum_avg(frame, accumulated_weight):
    global background

    if background is None:
        background = frame.copy().astype("float")
        return

    cv2.accumulateWeighted(frame, background, accumulated_weight)


# Segment the hand from background
def segment(frame, threshold_min=25):
    diff = cv2.absdiff(background.astype("uint8"), frame)

    _, thresholded = cv2.threshold(diff, threshold_min, 255, cv2.THRESH_BINARY)

    # OpenCV4 returns 2 values
    contours, _ = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None
    else:
        hand_segment = max(contours, key=cv2.contourArea)
        return thresholded, hand_segment


# Count Fingers
def count_fingers(thresholded, hand_segment):
    # Convex hull of the segmented hand
    conv_hull = cv2.convexHull(hand_segment)

    # Extreme points
    top = tuple(conv_hull[conv_hull[:, :, 1].argmin()][0])
    bottom = tuple(conv_hull[conv_hull[:, :, 1].argmax()][0])
    left = tuple(conv_hull[conv_hull[:, :, 0].argmin()][0])
    right = tuple(conv_hull[conv_hull[:, :, 0].argmax()][0])

    # Centroid
    cX = (left[0] + right[0]) // 2
    cY = (top[1] + bottom[1]) // 2

    # Distances from center (to extreme points)
    distances = pairwise.euclidean_distances([[cX, cY]],
                                             Y=[left, right, top, bottom])[0]

    max_distance = distances.max()
    radius = int(0.9 * max_distance)
    circumference = (2 * np.pi * radius)

    # Circular ROI
    circular_roi = np.zeros(thresholded.shape, dtype="uint8")
    cv2.circle(circular_roi, (cX, cY), radius, 255, 10)

    circular_roi = cv2.bitwise_and(thresholded, thresholded, mask=circular_roi)

    contours, _ = cv2.findContours(circular_roi.copy(),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)

    count = 0

    for cnt in contours:
        (x, y, w, h) = cv2.boundingRect(cnt)

        out_of_wrist = (cY + (cY * 0.25)) > (y + h)
        limit_points = ((circumference * 0.25) > cnt.shape[0])

        if out_of_wrist and limit_points:
            count += 1

    return count


# Start Video Capture
cam = cv2.VideoCapture(0)
num_frames = 0

while True:
    ret, frame = cam.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()

    # ROI for hand
    roi = frame[roi_top:roi_bottom, roi_right:roi_left]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    if num_frames < 60:
        calc_accum_avg(gray, accumulated_weight)
        cv2.putText(frame_copy, "WAIT...CAPTURING BACKGROUND",
                    (180, 400), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
    else:
        hand = segment(gray)
        if hand is not None:
            thresholded, hand_segment = hand

            # Offset contour to live frame coordinates
            hand_segment_pts = hand_segment + (roi_right, roi_top)

            cv2.drawContours(frame_copy, [hand_segment_pts], -1, (255, 0, 0), 2)

            fingers = count_fingers(thresholded, hand_segment)

            cv2.putText(frame_copy, str(fingers), (70, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (0, 255, 0), 3)

            cv2.imshow("Thresholded", thresholded)

    # Draw ROI Box
    cv2.rectangle(frame_copy, (roi_left, roi_top),
                  (roi_right, roi_bottom), (0, 255, 0), 2)

    num_frames += 1
    cv2.imshow("Finger Count", frame_copy)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cam.release()
cv2.destroyAllWindows()