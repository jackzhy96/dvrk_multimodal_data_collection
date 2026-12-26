---
venue: ICRA
year: 2026
repo: jackzhy96__dvrk_multimodal_data_collection
url: https://github.com/jackzhy96/dvrk_multimodal_data_collection
commit: 4e9db9e
paper: "SurgSync: Time-Synchronized Multi-Modal Data Collection Framework and Dataset for Surgical Robotics"
languages: Python
ros: none (the ROS recorders of the paper are not in the repository)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_release.py, docker/check_sync.py, docker/check_roundtrip.py, docker/suggested_fixes.patch
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: "downloaded, 1.5 GB of the public 714 GB SurgSync v1.0 (all small files of 205 episodes, videos of 2 episodes)"
demo: "test suite; latency and counts recomputed from all 205 episodes; unpack-build-unpack of the smallest online and offline episode compared pixel by pixel"
run_command: docker build -t osrr/jackzhy96__dvrk_multimodal_data_collection:demo . && docker run --rm --init osrr/jackzhy96__dvrk_multimodal_data_collection:demo
result: partial
result_detail: "108 tests pass, 42 skipped (sample data not shipped); 205 episodes and 168132 frames as on the dataset card (paper 214); online latency of the release 12.47 ms mean, 7.97 median (paper 6.36, 5.58), 47 % of kinematic samples above the 10 ms tolerance; offline 0.37 ms with the closest sample (paper 1.35 with five closest, not comparable); round trip exact online, offline loses the side video on rebuild unless a folder is renamed"
fixes: "stand-in .surgsync_complete.json (missing on Hugging Face); include_preprocess=false include_video_processed=false for raw-only clips; image/side linked as image/side1 for offline clips; no conda, CUDA or flash-attn"
image_size: 1.19 GB
build_minutes: 3
work_minutes: 69
date: "2026-12-26"
---

## Summary
The processing toolbox works and the packed format is lossless on the two episodes tried, but two defects break the documented path from the public dataset. The synchronisation figures of the paper's online recorder are not those of the released online data: latency is about twice as large. The offline figure cannot be compared, because the release keeps one sample per frame and the paper used five.

## Repository
Post-processing, packing (`surgsync build`), reading and unpacking of da Vinci Research Kit recordings. The C++ online and offline recorders, the main contribution of the paper, are not in it, so nothing about recording could be run. The dataset is on Hugging Face (CC-BY-NC-4.0, no account needed).

## Steps
1. The criterion was written before the first run. It asked for: tests without failure; counts equal to the dataset card; paper mean and median inside the central 95 % of random draws of 4 episodes (the paper used 4 unnamed ones per recorder); at least 99 % of online kinematic latencies within 10 ms; an exact round trip.
2. CPU image with the numpy and OpenCV versions pinned upstream. Depth (FoundationStereo) and optical flow (RAFT) were left out: networks of others, not needed here.
3. Tests: 108 passed, 42 skipped, 0 failed. The skipped ones, including the upstream round-trip and full smoke tests, need the raw clips `data/online_data/2` and `data/offline_data/3`, or a packed set at the author's path; neither is shipped.
4. `check_sync.py` (own code) read all 205 `timestamp.parquet`. Its values equal the shipped `time_sync_stat.json` to 1e-14 ms.
5. As downloaded, `surgsync validate` fails with `.surgsync_complete.json missing`, and `surgsync unpack` selects `0/0 episodes` and still prints `unpack OK`. The Hugging Face release has none of these files; `check_roundtrip.py` writes a stand-in.
6. The first `build` skipped the clip (`Required preprocessing output missing`) and exited with 0. The two `include_...=false` options solve it.
7. Offline episode: the rebuild had no side video, with no error, and the result passed `validate`. The unpacker writes `image/side` (`decompose/raw.py`), the packer looks for `image/side1` in offline clips (`ingest/clip.py`, line 92). With a link of that name the round trip is exact.
8. Extra: rectification and kinematic reprojection (CPU) ran on the online episode.

## Result
Latency to the left stereo image, absolute value, all topics except contact:

| | paper (4 instances) | release, all episodes | 95 % of 4-episode draws |
|---|---|---|---|
| online mean ± std (ms) | 6.36 ± 4.72 | 12.47 ± 15.49 | 8.46 to 18.23 |
| online median (ms) | 5.58 | 7.97 | 2.68 to 11.48 |
| online kinematic within 10 ms | tolerance 10 ms | 53.3 % | - |
| offline mean ± std (ms) | 1.35 ± 0.81 (five closest) | 0.37 ± 0.85 (closest) | 0.36 to 0.40 |
| offline median (ms) | 1.33 | 0.31 | 0.30 to 0.30 |
| offline rate (Hz) | 10 | 10.00, uniform | - |
| online rate (Hz) | 4.04 ± 1.69 | 4.80 (frames over duration), median interval 149 ms | not usable |

- Online: no episode has 99 % of its latencies within 10 ms, also when only the measured arm topics are counted (60 % within). The paper mentions 100 ms for its 9 UBC instances; they are not marked in the release, but they cannot explain this, since the median episode mean is 10.7 ms. The jaw topics are the slowest (mean 26 ms). The packer's own default online tolerance is 100 ms, with a comment that 10 to 30 ms is common.
- Looked at afterwards, outside the criterion: none of the groups of 4 online episodes with exactly 1523 frames gives the paper's mean and standard deviation, for any of four choices of topics. The nearest (6.358 ± 4.738 ms) counts only the measured arm topics; among thousands of groups this can be chance. So a favourable choice of instances and topics could come close to the paper, but which ones it used is not stated.
- Offline: for an ideal 1 kHz stream the five closest samples would average 1.25 ms and the closest 0.25 ms, so the two numbers are compatible, but this is an estimate, not a check. Right and side image latencies are exactly 0 in every offline frame, and the clock is exactly uniform: these are assigned times, not measured ones.
- The per-frame online rate cannot be averaged: 2627 intervals are under 20 ms and one is not positive. The planned rate check therefore has no value.
- The design claims that hold: offline latency is smaller than online, and its interval is uniform.

Counts: 205 episodes (109 online, 96 offline), 168,132 frames, 6.62 h; skill 74/94/37; tasks 92/18/25/70. All equal to the dataset card. The paper has 214 (112/102; tasks 104/18/21/71); the card declares the difference.

Round trip (shipped, unpacked, rebuilt, unpacked again):

| episode | frames x cameras | differing pixels | tables, JSON, calibration |
|---|---|---|---|
| online tissue_manipulation/73 | 44 x 3 | 0 | equal |
| offline cold_cut_dissection/84, as it is | 263 x 3 | left and right 0; side video lost on rebuild | equal |
| the same with `image/side1` linked | 263 x 3 | 0 | equal |

Reprojection, judged by eye on the first, middle and last frame: the PSM2 frame lies on the instrument near the jaw; the PSM1 frame lies about 20 pixels (of 512) beside the tip.

Against the criterion: tests, counts and the online round trip pass; the offline round trip fails without the workaround; the online latency and tolerance fail; the offline latency is outside the draws, for the reason given.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jackzhy96__dvrk_multimodal_data_collection.git
cd jackzhy96__dvrk_multimodal_data_collection
I=osrr/jackzhy96__dvrk_multimodal_data_collection:demo
docker build -t $I . && docker run --rm --init $I
mkdir -p <data> <out>
R="docker run --rm --init -u $(id -u) -v <data>:/data -v <out>:/out"
$R $I python docker/fetch_release.py /data online_data/episodes/tissue_manipulation/73/ offline_data/episodes/cold_cut_dissection/84/
$R $I python docker/check_sync.py /data
$R $I python docker/check_roundtrip.py /data online_data tissue_manipulation 73 /out/on
$R $I python docker/check_roundtrip.py /data offline_data cold_cut_dissection 84 /out/off               # FAIL, side video
$R $I python docker/check_roundtrip.py /data offline_data cold_cut_dissection 84 /out/off --side1-link  # PASS
```

## Limitations / notes
- The original PNG files are not public, so the first packing step (raw to packed) was not checked against them.
- Two short episodes of 205 were used for the round trip; the other videos were not downloaded.
- Not run: recorders, contact sensor, depth, optical flow, and the skill-assessment network (training).

## Reviewer note (2026-12-26)
- Latencies, frame counts and the 53.3 % recomputed from the 205 `timestamp.parquet` with separate code: same values. Both defects confirmed in the source.
- The online episodes form two groups. In 64 of 109 (65 % of frames) the delays of the right image, the side image and all endoscope-arm (ECM) topics are exactly 0 in every frame, so they look assigned, not measured; the instrument-arm delays are real values. These zeros lower the pooled online latency: 9.62 ± 12.21 ms (median 4.70) in these 64 episodes, 17.80 ± 19.14 ms (median 10.88) in the other 45. The mean of the paper (6.36 ms) is below both.

## Test of this branch
Done on 2026-12-26 on a second computer (2 CPU cores, 24 GB, no GPU), with the data downloaded again, first with the image above and then from a fresh clone of this branch. All results are the same as above.
- Tests: 108 passed, 42 skipped, 0 failed. Image: 1.13 GB, because `.dockerignore` leaves out `.git`.
- `check_sync.py`: the same counts, latencies and draws. It now also prints the groups with zero delays and each criterion with PASS or FAIL. The counts, the shipped statistics and the online median pass. The online mean, the online 10 ms limit, and the offline mean and median fail, so it ends with FAIL.
- Zero delays: 64 of 109 online episodes (42,429 of 65,107 frames) have only zero delays for the right image, the side image and all ECM topics.
- Round trips: online PASS; offline FAIL (side video lost on rebuild); offline with `--side1-link` PASS.
- Tolerances found: 10 ms in the paper, 2 ms in the dataset card and in `meta/dataset.json`, 100 ms for kinematics by default in the packer.
- `fetch_release.py` now waits when the site answers "too many requests". We met this limit for a short time in the first download. This new code did not have to act in our test.

About the two defects:
- `.surgsync_complete.json`: the dataset card lists the file in every episode, but the pattern `.surgsync_*.json` in `base_ignore` (`config/surgsync/upload_hf.yaml`) keeps it out of the upload. We found no command or option that writes it for a downloaded release. An empty file (`{}`) is enough for `validate` and `unpack`.
- `image/side1`: this is the right name in the raw recordings of the offline recorder (`tests/surgsync/ingest/test_clip.py`), so the packer is right for them. The README, the dataset card and the unpacker use `image/side` for all clips.

`docker/suggested_fixes.patch` was tested in a separate image. The test suite gives the same result; the offline round trip passes without `--side1-link`; the packer still takes `image/side1` when it exists; `unpack` on the release as downloaded stops with a message and exit code 1; and the ignore list keeps `.surgsync_complete.json` in the upload (checked with the filter function of `huggingface_hub`, nothing was uploaded).
