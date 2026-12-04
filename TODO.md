# TODO

## Camera scale check (optical flow, out of scope for 2.0.0)

A trial in December 2026 tracked sea-surface features between video frames, projected them to the ground with the 2.0.0 camera model and measured how far they appear to move (they should stay still). Flights BB58_mob_m1, BB64_mob_m1, BB65_mob_m2, BB69_stat_s1; frame gap 3, up to 200 pairs per flight.

- The camera rotation convention beat a flipped yaw, an image rotated 180 degrees and a mirrored image on every moving flight. The ranking was not stable with a 12-frame gap.
- The sea did not come out still: its apparent ground motion was 45-87% of the drone speed, and the motion implied by the sea texture was 0.55-1.09 times the drone's logged motion, different per flight.
- Open question: does the sea texture travel (wind ripples, waves), or is the pixel-to-metre scale off (for example a sensor crop in 4K video modes, which `FOCAL_LENGTH * width / SENSOR_WIDTH` assumes away, or the altitude above the sea)? A scale error would scale every target's distance from the point below the drone.
- Field evidence (December 2026): a scientist's real-world calibration found speeds about 10% too high; 2.0.0 changed the mean speed by only +0.4%, so a scale error is the leading suspect. The calibration clip, its log, drone model and video mode would settle it.
- Suggested test: per frame pair, regress the sea's apparent ground velocity on the drone velocity. A constant offset means travelling texture; a slope means a scale error. Also check which sensor area DJI uses per video resolution (4096, 3840, 2720 wide).
- Optical flow cannot check the velocity signs: flipping either velocity sign moves the camera track by only ~0.1 m. The signs are checked against GPS instead (`tests/test_sample_logs.py`).
