# Face Blur

Blur every face in a video, except the people you choose. Everything runs on your own computer, and your video is never uploaded.

| Before | After |
| --- | --- |
| ![Six astronauts standing side by side](images/before.jpg) | ![The same picture with five of the six faces blurred](images/after.jpg) |

![The app, with the video on the left and a card for each person on the right](images/app.jpg)

## Get started

You need [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org). On a Mac with [Homebrew](https://brew.sh):

```bash
brew install uv ffmpeg
```

Then:

```bash
git clone https://github.com/MJAsrar/face-blur.git
cd face-blur
uv run app.py
```

A page opens in your browser.

1. Choose a video. Everyone in it starts out blurred.
2. Click the people who should stay visible.
3. Fix any mistakes. Click a wrong blur in the video to remove it, or draw a blur over someone it missed.
4. Save. The new video goes next to the original, which is never changed.

To blur everyone without opening the page:

```bash
uv run blur_faces.py holiday.mov
```

It has only been tested on a Mac. The file picker needs one, so anywhere else, start with the video: `uv run app.py holiday.mov`.

## How it works

1. **Find.** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) looks for faces in every frame, at several sizes, then checks each one again close up.
2. **Follow.** Faces are joined up from frame to frame, allowing for the camera moving. This fills short gaps where a face was missed.
3. **Tell apart.** [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) compares faces, so one click usually covers a person's whole time on screen. If it isn't sure who someone is, they stay blurred.
4. **Blur.** Each face is shrunk to a few blocks of colour and stretched back, so the detail is gone from the saved video.

## Watch the result before you share it

It isn't perfect.

- Faces that are turned away, partly hidden or very small can be missed.
- The same person can show up on more than one card.
- A blur you draw follows the camera, not the person. If they walk, move it at a few points along the way.
- Only faces are blurred. Voices, clothes, name tags and places can still give someone away.

## Tests

```bash
uv run python -m unittest
```

## Credits

- Face models from [OpenCV Zoo](https://github.com/opencv/opencv_zoo): YuNet ([MIT](models/LICENSE-yunet.txt)) and SFace ([Apache 2.0](models/LICENSE-sface.txt)).
- [Expedition 59 crew photo](https://images.nasa.gov/details/iss059-s-002) by NASA/Robert Markowitz. NASA has no connection to this project.
