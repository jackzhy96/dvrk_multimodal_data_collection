#!/usr/bin/env python3
"""Shipped episode -> validate -> unpack -> build -> unpack, compared value by value.

check_roundtrip.py <release dir> <online_data|offline_data> <task> <clip> <work dir> [--side1-link]
A second call with the same work dir reuses what is finished. --side1-link gives
the packer the side images under the name it expects for offline clips (side1).
The comparison uses ffmpeg, OpenCV and pyarrow directly, not the package.
"""
import filecmp
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq

CAMS = {"left": "stereo_left", "right": "stereo_right", "side": "side"}
SHAPE = (1080, 1920, 3)


def run(*args):
    print("+", " ".join(args), flush=True)
    done = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print("\n".join(done.stdout.splitlines()[-12:]), f"\n[exit {done.returncode}]", flush=True)
    return done.returncode


def frames(video):
    size = int(np.prod(SHAPE))
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, np.uint8).reshape(SHAPE)


def compare_images(shipped, rebuilt, raws, index):
    bad = 0
    for cam, video in CAMS.items():
        count = [0, 0, 0, 0]
        again = frames(os.path.join(rebuilt, "video_raw", video + ".mkv"))
        for frame in frames(os.path.join(shipped, "video_raw", video + ".mkv")):
            name = f"{index[count[0]]}.png"
            count[0] += 1
            for k, raw in enumerate(raws):
                png = cv2.imread(os.path.join(raw, "image", cam, name), cv2.IMREAD_UNCHANGED)
                count[1 + k] += int(png is None or not np.array_equal(png, frame))
            other = next(again, None)
            count[3] += int(other is None or not np.array_equal(other, frame))
        extra = sum(1 for _ in again)
        dirs = [os.path.join(raw, "image", cam) for raw in raws]
        files = [len(os.listdir(d)) if os.path.isdir(d) else 0 for d in dirs]
        print(f"{cam}: {count[0]} shipped frames, PNG files {files}; differing: "
              f"unpack1 {count[1]}, unpack2 {count[2]}, rebuilt mkv {count[3]}, extra {extra}", flush=True)
        bad += sum(count[1:]) + extra + int(files != [len(index)] * 2) + int(count[0] != len(index))
    return bad


def compare_tables(shipped, rebuilt):
    bad = 0
    for name in ("timestamp", "ECM", "PSM1", "PSM2", "annotation"):
        one, two = (pq.read_table(os.path.join(d, name + ".parquet")) for d in (shipped, rebuilt))
        diff = [c for c in one.column_names if c not in two.column_names
                or one.column(c).to_pylist() != two.column(c).to_pylist()]
        diff += [c for c in two.column_names if c not in one.column_names]
        empty = [c for c in one.column_names if one.column(c).null_count == len(one)]
        print(f"{name}.parquet: {len(one)} rows, {len(one.column_names)} columns "
              f"({len(empty)} all null), differing columns: {diff}")
        bad += len(diff)
    return bad


def compare_trees(one, two):
    names, bad = 0, []
    for base, _, files in os.walk(one):
        for name in files:
            if name.endswith(".png") or name.startswith(".surgsync"):
                continue
            path = os.path.join(base, name)
            other = os.path.join(two, os.path.relpath(path, one))
            names += 1
            if not os.path.exists(other) or not filecmp.cmp(path, other, shallow=False):
                bad.append(os.path.relpath(path, one))
    print(f"unpack1 against unpack2: {names} other files, {len(bad)} differ {bad[:5]}")
    return len(bad)


def link(target, name):
    if not os.path.lexists(name):
        os.symlink(target, name)


def main():
    root, part, task, clip, work = sys.argv[1:6]
    rel = os.path.join(part, "episodes", task, clip)
    source = os.path.join(root, rel)
    shipped = os.path.join(work, "shipped", rel)
    os.makedirs(shipped, exist_ok=True)
    for name in os.listdir(source):
        link(os.path.join(source, name), os.path.join(shipped, name))
    link(os.path.join(root, "meta"), os.path.join(work, "shipped", "meta"))
    select = ["--clip", f"{part}/{clip}", "--workers-per-clip", "2"]
    validate = ["surgsync", "validate", "--layer", "episode", "--episode"]

    marker = os.path.join(shipped, ".surgsync_complete.json")
    if not os.path.exists(marker):
        print("-- as downloaded")
        run(*validate, shipped)
        run("surgsync", "unpack", os.path.join(work, "shipped"), "--out", os.path.join(work, "raw0"), *select)
        print("-- the release has no .surgsync_complete.json; a stand-in is written")
        meta = json.load(open(os.path.join(source, "episode_meta.json")))
        with open(marker, "w") as out:
            json.dump({"schema_version": "1.0.0", "kind": "complete", "episode_id": meta["episode_id"],
                       "dataset_name": part, "task": task, "clip_index": clip,
                       "length_frames": meta["length_frames"], "duration_s": meta["duration_s"]}, out)
    bad = run(*validate, shipped) != 0
    side1 = "--side1-link" in sys.argv[6:]
    raw1 = os.path.join(work, "raw1")
    raw2, packed = (os.path.join(work, d + "_side1" * side1) for d in ("raw2", "packed"))
    bad += run("surgsync", "unpack", os.path.join(work, "shipped"), "--out", raw1, *select) != 0
    if side1:
        link("side", os.path.join(raw1, part, clip, "image", "side1"))
    bad += run("surgsync", "build", "clips.source=list", f"clips.list=[{part}/{clip}]", f"tasks.default_task={task}",
               "include_preprocess=false", "include_video_processed=false",
               f"path_config.data_dir={raw1}", f"path_config.dataset_root={packed}",
               f"hydra.run.dir={work}/hydra") != 0
    rebuilt = os.path.join(packed, rel)
    bad += run(*validate, rebuilt) != 0
    bad += run("surgsync", "unpack", packed, "--out", raw2, *select) != 0

    print("-- comparison")
    index = pq.read_table(os.path.join(source, "timestamp.parquet")).column("source_frame_index").to_pylist()
    clips = [os.path.join(r, part, clip) for r in (raw1, raw2)]
    bad += compare_images(source, rebuilt, clips, index)
    bad += compare_tables(source, rebuilt)
    bad += compare_trees(*clips)
    for name in ("left.yaml", "right.yaml", "stereo_calib_params.json"):
        same = filecmp.cmp(os.path.join(source, "calibration", name),
                           os.path.join(clips[0], "camera_calibration", name), shallow=False)
        bad += not same
        print("calibration", name, "equal" if same else "DIFFERENT")
    for name in os.listdir(os.path.join(source, "calibration", "hand_eye")):
        same = filecmp.cmp(os.path.join(source, "calibration", "hand_eye", name),
                           os.path.join(clips[0], "hand_eye_calibration", name), shallow=False)
        bad += not same
        print("calibration", name, "equal" if same else "DIFFERENT")
    print("[demo] RESULT:", "FAIL" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
