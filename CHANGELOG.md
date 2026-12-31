# Changes

## Added

- Tracking is now used: the object you pick is followed by its ByteTrack ID, outlined in green, and "Explain again" takes a fresh crop of it.
- A lesson starts as soon as you pick an object, and new answers are read aloud. Both can be switched off.
- Docker image and compose file.
- `scripts/benchmark.py` for frame latency, FPS and selection-to-lesson time.
- Detector time per frame and lesson timings shown in the app.
- 19 more tests (37 in total).

## Fixed

1. Object buttons ignored about 4 clicks in 10. Each button's key included its position, which changed when YOLO reordered detections between refreshes. Buttons are now keyed by track ID and handled in a callback. Measured in a browser: 6 of 10 before, 10 of 10 after.
2. The clickable preview had red and blue swapped, because an OpenCV BGR frame was shown as RGB.
3. The live video drew boxes in red instead of purple: an RGB colour was used as BGR.
4. Answers spilled out of their cards, and HTML typed into a question was rendered as HTML. Model and user text is no longer placed inside raw HTML.
5. Empty white boxes appeared on the page. A `<div>` opened in one `st.markdown` call cannot be closed in another.
6. Follow-up questions did not include the lesson, so "explain the second point" had nothing to refer to.
7. Asking the same follow-up twice did nothing the second time.
8. A typed question was sent as soon as the box lost focus.
9. Speaking a question reran the whole app on every interim update, although Python never read it.
10. The preview sent an uncompressed PNG (about 2 MB) every 0.8 s. It now sends a JPEG about a tenth of that size.
11. The settings in `env.example` were never read.
12. `lap`, which ByteTrack needs, was missing from `requirements.txt`.
13. A click on a moving object was checked against a newer frame than the one you clicked.

## Other

- Light theme pinned, so dark-mode systems do not mix dark controls into the light page.
- Read-aloud no longer uses the deprecated `components.html`, drops Markdown symbols and speaks sentence by sentence.
- One name, VizoLearn, everywhere.
