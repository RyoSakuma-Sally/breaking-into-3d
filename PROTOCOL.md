# Capture and calibration protocol

How the released data were recorded and processed. Values are those of our capture; they are not requirements.

## Setup

- Three smartphones: iPhone 12 mini, iPhone 15 and iPhone 16, recording 4K video.
- Placement: rear-left, rear-right and front of the performance area, each about 4 m from its centre. Lens heights above the floor were measured with a tape: 1.0, 1.5 and 1.0 m.
- Camera settings: 60 fps selected on all phones, 1/500 s shutter, fixed white balance. The stored videos nevertheless ran at 30-60 fps, so every later step uses each frame's own timestamp.
- Three cameras are the minimum that lets each camera serve as the monocular input while the other two still give a reference that does not use it (GT-2).

## Recording

- Two dancers, 40 takes: toprock, drops, footwork, power moves and freezes (see `moves.csv` in the data).
- Each recording starts with a hand clap that all three phones hear.
- The phones were moved a few times during the session; the takes are therefore grouped into six segments with fixed cameras, and each segment is calibrated separately.

## Synchronization

- For every take, the audio envelope of cameras 2 and 3 is cross-correlated with that of camera 1 (5 ms resolution) to find the time offset.
- Camera 1's frame timestamps are the time base. Drift within a take is not modelled.

## Intrinsics

- Pinhole model: principal point at the image centre, equal focal lengths in x and y, no lens distortion.
- Initial focal lengths came from recordings of a ChArUco board. Models with radial distortion fitted the board equally well, so distortion could not be determined from our data and is not used.

## Extrinsics (per segment)

- Self-calibration from the dancer: wrists and ankles detected in all three cameras within the segment (points near the image border are not used).
- Constraints: the measured camera heights (within 1 cm) and floor contact (the lowest 5% of wrist and ankle points lie 0.05 +/- 0.03 m above the floor).
- Focal lengths are estimated together with the extrinsics and shared across all six segments.
- Metric scale comes from the measured camera heights. As an independent check, a 1 m tape that was not used for calibration measured 1.036 m.
- Result: `cameras.json` (rotation as a Rodrigues vector, translation, focal length, principal point, scale to metres; reprojection error of the joints per camera).

## Detected 2D

- rtmlib Body in performance mode: YOLOX-x person detection (trained on Human-Art) and RTMPose-x at 384x288, COCO-17 keypoints.
- Each frame is also processed rotated by 180 degrees; for each joint the more confident of the two results is kept.
- The dancer is selected in every camera (people in the background are discarded; identity was corrected by hand where tracking failed). Per-joint outliers are not removed from the input.

## Reference 3D

- Camera 2 and 3 detections are interpolated to camera 1's timestamps.
- Only frames in which the dancer is seen by at least two cameras are used; sequences are split at gaps longer than 0.3 s, and nothing is interpolated across a gap.
- Each joint is triangulated from the cameras where its confidence exceeds 0.3, then refined in 120-frame chunks overlapping by 20 frames by minimizing a confidence-weighted robust reprojection error, deviation of bone lengths from the take median, and joint acceleration. The head is kept rigid.
- GT-3 uses all three cameras; GT-2 uses only the two cameras other than the input camera, so it exists only where both see the dancer.
- The result is resampled to a 25 fps grid and expressed in each camera's frame in metres.

## Scored frames

A frame is scored when the reference has at least 15 directly triangulated joints and the input camera's 2D has at least 12 joints with confidence above 0.3. These rules are the same for every method evaluated.

## Recommendations if you record similar data

- Fix the phones so that they cannot move during the session; otherwise you need a separate calibration per segment.
- Start every recording with a clap visible and audible to all cameras.
- Measure the lens heights and the distances between phones with a tape; they constrain the calibration and give the metric scale.
- Make sure the whole body stays in view of every camera during inversions, when the legs are fully extended.
