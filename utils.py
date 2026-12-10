import csv
import time
import folium
import math
import cv2
import numpy as np
import json
import re
import pyrealsense2 as rs
import pandas as pd
import streamlit as st

from ultralytics import YOLO
from shapely.geometry import Polygon, LineString,Point
from pathlib import Path
from feature_models.orb import detect_and_compute_orb
from feature_models.sift import detect_and_compute_sift
from feature_models.superpoint import detect_and_compute_superpoint, superpoint_match
from io import BytesIO

def detect_and_compute(img, detector, kp_choice):

    if kp_choice == "ORB":
        return detect_and_compute_orb(img, detector)

    elif kp_choice == "SIFT":
        return detect_and_compute_sift(img, detector)

    elif kp_choice == "SuperPoint":
        return detect_and_compute_superpoint(img, detector)

    else:
        raise ValueError(f"Unknown keypoint: {kp_choice}")

def match_features(des1, des2, matcher):
    """Match features across consecutive frames"""
    matches = matcher.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    return matches

def knn_match_features(des1, des2, matcher, ratio=0.75):
    """KNN matching with Lowe's ratio test"""

    knn_matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for m, n in knn_matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
    good_matches = sorted(good_matches, key=lambda x: x.distance)

    return good_matches

def find_essential_matrix_superpoint(pts1, pts2, K):
    """Ransac filter for find essential matrix between kp matches"""
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None: raise ValueError("Essential matrix estimation failed.")
    return E, mask

def find_essential_matrix(matches, kp1, kp2, K):
    """Ransac filter for find essential matrix between kp matches"""
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    return E, mask

def recover_camera_pose(E, pts1, pts2, K, mask):
    """Estimate camera pose from essential matrix"""
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K, mask)
    return R, t

def transform_camera_pose(pts1, pts2):
    """Estimate camera pose from homography"""
    M, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC,5.0)
    return M

def extract_frame_number(filename):
    match = re.search(r"frame_(\d+)_jpg", filename)
    if match:
        return int(match.group(1))
    return float("inf")

def extract_frame_number(filename):
    match = re.search(r"frame_(\d+)_jpg", filename)
    if match:
        return int(match.group(1))
    return float("inf")


def load_coco_images_and_segmentations(file, parent_dir):
    """Open json file"""
    coco = json.load(file)

    seg_dict = {}

    # Take dict from annotation group
    for ann in coco["annotations"]:
        image_id = ann["image_id"]

        if image_id not in seg_dict:
            seg_dict[image_id] = []

        seg_dict[image_id].extend(ann["segmentation"])

    image_paths = []
    segmentations = []

    # Sort images by frame number
    sorted_images = sorted(
        coco["images"],
        key=lambda img: extract_frame_number(img["file_name"])
    )

    # Take dict from images group
    for img in sorted_images:
        image_id = img["id"]

        image_path = str(Path(parent_dir) / img["file_name"])

        image_paths.append(image_path)
        segmentations.append(seg_dict.get(image_id, []))

    # Convert segmentation coordinates into xy pair
    polygon_points = []

    for segs in segmentations:
        img_polygons = []

        for seg in segs:
            pts = [(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)]
            img_polygons.append(pts)

        polygon_points.append(img_polygons)

    return image_paths, polygon_points

def bbox_iou(boxA, boxB):
    """
    box = [xmin, ymin, xmax, ymax]
    """

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = areaA + areaB - inter

    if union == 0:
        return 0

    return inter / union

def polygon_iou(poly1_pts, poly2_pts):

    poly1 = Polygon(poly1_pts)
    poly2 = Polygon(poly2_pts)

    if not poly1.is_valid:
        poly1 = poly1.buffer(0)

    if not poly2.is_valid:
        poly2 = poly2.buffer(0)

    intersection = poly1.intersection(poly2).area
    union = poly1.union(poly2).area

    if union == 0:
        return 0

    return intersection / union

def scale_polygons(polygon_points, scale):
    for i in range(len(polygon_points)):
        for j in range(len(polygon_points[i])):
            polygon_points[i][j] = [
                (x * scale, y * scale)
                for x, y in polygon_points[i][j]
            ]
    return polygon_points

def scale_polygon(polygon_points, scale):
    """
    Scale a single polygon.

    Parameters
    ----------
    polygon_points : list
        Polygon points in the format:
        [
            [x1, y1],
            [x2, y2],
            [x3, y3],
            [x4, y4]
        ]

    scale : float
        Scaling factor.

    Returns
    -------
    list
        Scaled polygon points.
    """

    return [[x * scale, y * scale] for x, y in polygon_points]

def predict_polygon_pose(origin_polygon, W, H, M):
    """Convert the polygon pose based on camera pose matrix and clamp it"""
    pred_polygon = cv2.perspectiveTransform(origin_polygon.reshape(-1,1,2),M).reshape(-1,2)

    # Clamp coordinate
    pred_polygon[:,0] = np.clip(pred_polygon[:,0],0,W - 1)
    pred_polygon[:,1] = np.clip(pred_polygon[:,1],0,H - 1)

    return pred_polygon
def match_and_transform_pose(kp1, kp2, des1, des2, matcher, K):
        # Matching
        matches = match_features(des1, des2, matcher)
        # Estimate the essential matrix using matched features
        E, mask = find_essential_matrix(matches, kp1, kp2, K) # use RANSAC 
        # filter the matches based on the essential matrix mask
        filtered_matches = [m for m, inlier in zip(matches, mask.ravel()) if inlier]
        pts1 = np.float32([kp1[m.queryIdx].pt for m in filtered_matches]).reshape(-1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in filtered_matches]).reshape(-1, 2)
        # Recover camera pose using the filtered matches
        M = transform_camera_pose(pts1, pts2)
        num_match = len(filtered_matches)
        return M, num_match 

def process_kp_slam(W,H,K,image_paths, polygon_points, kp_choice, detector, matcher):
    IOU_list = []
    pred_polygon_points = []
    result_images = []
    process_times = []
    blur_list = []
    num_match_list = []

    for idx, img_path in enumerate(image_paths):
        # if idx == 1: continue

        img = cv2.imread(img_path)
        img = cv2.resize(img, (W, H))
        start_time = time.perf_counter()
        kp2, des2 = detect_and_compute(img, detector, kp_choice)
        gt_polygon = np.array(polygon_points[idx][0],dtype=np.float32)

        if idx == 0:
            pred_polygon = gt_polygon.copy()
            kp1 = kp2
            des1 = des2
            pred_polygon_points.append(pred_polygon)
            continue
        
        M, num_match = match_and_transform_pose(kp1, kp2, des1, des2, matcher, K)
        end_time = time.perf_counter()

        num_match_list.append(num_match)

        pred_polygon = predict_polygon_pose(pred_polygon, W, H, M)
        pred_polygon_points.append(pred_polygon)

        # IoU
        iou = polygon_iou(pred_polygon,gt_polygon)
        IOU_list.append(iou)

        # Time
        elapsed_time = end_time - start_time
        process_times.append(elapsed_time)

        # Laplacian
        blur = variance_of_laplacian(img)
        blur_list.append(blur)

        vis = img.copy()
        cv2.polylines(vis,[gt_polygon.astype(np.int32)],True,(0,255,0),5)
        cv2.polylines(vis,[pred_polygon.astype(np.int32)],True,(0,0,255),5)
        cv2.putText(vis,f"IOU={iou:.3f}",(50,80),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        cv2.putText(vis,f"Blur={blur:.3f}",(50,150),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        cv2.putText(vis,f"Matches KP={num_match}",(50,220),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        cv2.putText(vis,f"Time ={elapsed_time:.3f}",(50,290),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        result_images.append(vis_rgb)

        # Update
        kp1 = kp2
        des1 = des2

    IOU_array = np.array(IOU_list)
    process_times = np.array(process_times)
    blur_array = np.array(blur_list)
    return {
        "images": result_images,
        "pred_polygon_points": pred_polygon_points,
        "iou": IOU_array,
        "mean_iou": float(IOU_array.mean()),
        "median_iou": float(np.median(IOU_array)),
        "min_iou": float(IOU_array.min()),
        "max_iou": float(IOU_array.max()),
        "lowest_blur":float(blur_array.min()),
        "average_time": float(process_times.mean()),
        "median_time":float(np.median(process_times)),
        "blur_list":blur_list,
        "match_list":num_match_list,
    }

def process_superpoint_slam(W,H,K,image_paths,polygon_points,matching,):

    IOU_list = []
    pred_polygon_points = []
    result_images = []
    process_times = []
    blur_list = []
    num_match_list = []

    pred_polygon = None

    for idx, img_path in enumerate(image_paths):

        # if idx == 1:
        #     continue

        img = cv2.imread(img_path)
        img = cv2.resize(img, (W, H))

        gt_polygon = np.array(polygon_points[idx][0],dtype=np.float32)

        if idx == 0:
            pred_polygon = gt_polygon.copy()
            img_prev = img.copy()
            pred_polygon_points.append(pred_polygon)
            continue

        # SuperPoint + SuperGlue
        start_time = time.perf_counter()
        pts1, pts2 = superpoint_match(img_prev,img,matching)
        num_match = len(pts1)
        M = transform_camera_pose(pts1,pts2)
        end_time = time.perf_counter()
        pred_polygon = predict_polygon_pose(pred_polygon, W, H, M)
        pred_polygon_points.append(pred_polygon)
        
        # Number of matches
        num_match_list.append(num_match)

        # IOU
        iou = polygon_iou(pred_polygon,gt_polygon)
        IOU_list.append(iou)
        vis = img.copy()

        # Time
        elapsed_time = end_time - start_time
        process_times.append(elapsed_time)

        # Laplacian
        blur = variance_of_laplacian(img)
        blur_list.append(blur)

        cv2.polylines(vis,[gt_polygon.astype(np.int32)],True,(0,255,0),5)
        cv2.polylines(vis,[pred_polygon.astype(np.int32)],True,(0,0,255),5)
        cv2.putText(vis,f"IOU={iou:.3f}",(50,80),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        cv2.putText(vis,f"Blur={variance_of_laplacian(img):.3f}",(50,150),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        cv2.putText(vis,f"Matches KP={num_match}",(50,220),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)
        cv2.putText(vis,f"Time ={elapsed_time:.3f}",(50,290),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),3)

        result_images.append(
            cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        )

        img_prev = img.copy()

    IOU_array = np.array(IOU_list)
    process_times = np.array(process_times)
    blur_array = np.array(blur_list)

    return {
        "images": result_images,
        "pred_polygon_points": pred_polygon_points,
        "iou": IOU_array,
        "mean_iou": float(IOU_array.mean()),
        "median_iou": float(np.median(IOU_array)),
        "min_iou": float(IOU_array.min()),
        "max_iou": float(IOU_array.max()),
        "lowest_blur":float(blur_array.min()),
        "average_time": float(process_times.mean()),
        "median_time":float(np.median(process_times)),
        "blur_list":blur_list,
        "match_list":num_match_list,
    }

def load_t265_bag(bag_path):
    config = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)
    config.enable_stream(rs.stream.pose)
    config.enable_stream(rs.stream.gyro)
    config.enable_stream(rs.stream.accel)

    pipeline = rs.pipeline()
    profile = pipeline.start(config)

    device = profile.get_device()
    playback = device.as_playback()
    playback.set_real_time(False)

    pose_data = []
    gyro_data = []
    accel_data = []

    first_timestamp = None

    try:        
        print("Reading bag...")
        while True:
            frames = pipeline.wait_for_frames()

            timestamp = (frames.get_timestamp() / 1000.0)
            if first_timestamp is None:
                first_timestamp = timestamp
            time = (timestamp - first_timestamp)

            # get pose
            pose = frames.get_pose_frame()
            if pose:
                p = pose.get_pose_data()

                pose_data.append({
                    "timestamp": timestamp,
                    "time": time,
                    "tx": p.translation.x,
                    "ty": p.translation.y,
                    "tz": p.translation.z,

                    "qx": p.rotation.x,
                    "qy": p.rotation.y,
                    "qz": p.rotation.z,
                    "qw": p.rotation.w
                })  
                
            gyro = frames.first_or_default(rs.stream.gyro)
            if gyro:

                g = gyro.as_motion_frame() \
                        .get_motion_data()

                gyro_data.append({

                    "timestamp": timestamp,

                    "time": time,

                    "x": g.x,
                    "y": g.y,
                    "z": g.z,

                    "gyro_mag":
                        np.sqrt(
                            g.x**2 +
                            g.y**2 +
                            g.z**2
                        )

                })
    except RuntimeError:
        pass

    pipeline.stop()
    print("Finished reading bag")
    return pose_data

def process_bag2pose(bag_path, start_lat, start_lon, start_azimuth):
    poses = load_t265_bag(bag_path)

    ## Convert to route
    lat = start_lat
    lon = start_lon

    lat_per_meter = 1 / 111320
    lon_per_meter = 1 / (111320 * math.cos(math.radians(start_lat)))

    theta = start_azimuth

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    lat_per_meter = 1 / 111320
    lon_per_meter = 1 / (111320 * math.cos(math.radians(start_lat)))

    route = []
    for p in poses:

        x = p[0]
        z = p[2]

        # Rotate local coordinate
        forward = -z
        right = x

        east = forward * sin_t + right * cos_t
        north = forward * cos_t - right * sin_t

        lat = start_lat + north * lat_per_meter
        lon = start_lon + east * lon_per_meter

        route.append([lat, lon])
    # Draw folium
    m = folium.Map(location=route[0],zoom_start=18, tiles='https://cyberjapandata.gsi.go.jp/xyz/ort/{z}/{x}/{y}.jpg', attr='GSI')
    folium.PolyLine(route,color="blue",weight=4).add_to(m)
    folium.Marker(route[0],tooltip="Start",icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(route[-1],tooltip="Finish",icon=folium.Icon(color="red")).add_to(m)
    print("Sending back to the UI")
    return m, route

def load_groundtruth_geojson(geojson_file):
    """
    Read LineString from GeoJSON.
    Returns:
        gt_route = [[lat, lon], ...]
    """

    if geojson_file is None:
        return None

    data = json.load(geojson_file)

    gt_route = []

    for feature in data["features"]:

        if feature["geometry"]["type"] != "LineString":
            continue

        for lon, lat in feature["geometry"]["coordinates"]:
            gt_route.append([lat, lon])

    return gt_route

def draw_groundtruth(m, gt_route):

    if gt_route is None:
        return m

    folium.PolyLine(
        gt_route,
        color="red",
        weight=4,
        tooltip="Ground Truth"
    ).add_to(m)

    return m

def calculate_route_error(pred_route, gt_route):
    """
    Mean distance (meter) from each predicted point
    to the nearest ground truth point.
    """

    if pred_route is None or gt_route is None:
        return None

    errors = []

    for p in pred_route:

        plat, plon = p

        dmin = float("inf")

        for g in gt_route:

            glat, glon = g

            dlat = (plat - glat) * 111320
            dlon = (plon - glon) * 111320 * np.cos(np.radians(glat))

            d = np.sqrt(dlat**2 + dlon**2)

            dmin = min(dmin, d)

        errors.append(dmin)
    print(errors)
    return {
        "mean": np.mean(errors),
        "max": np.max(errors),
        "rmse": np.sqrt(np.mean(np.square(errors)))
    }

def create_map(route, gt_route=None):
    m = folium.Map(
        location=route[0],
        zoom_start=18,
        tiles='https://cyberjapandata.gsi.go.jp/xyz/ort/{z}/{x}/{y}.jpg',
        attr='GSI'
    )

    folium.PolyLine(
        route,
        color="blue",
        weight=4
    ).add_to(m)

    folium.Marker(route[0],tooltip="Start",icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(route[-1],tooltip="Finish",icon=folium.Icon(color="red")).add_to(m)

    if gt_route is not None:

        folium.PolyLine(
            gt_route,
            color="red",
            weight=4
        ).add_to(m)

    return m

def latlon_to_xy(route):
    """
    Convert latitude-longitude to local XY coordinates (meters).
    X = East
    Y = North
    """

    lat0, lon0 = route[0]

    xy = []

    for lat, lon in route:

        x = (lon - lon0) * 111320 * np.cos(np.radians(lat0))
        y = (lat - lat0) * 111320

        xy.append([x, y])

    return np.asarray(xy)

def calculate_polyline_error(pred_route, gt_route):
    """
    Point-to-polyline distance.
    Returns error in meters.
    """

    pred_xy = latlon_to_xy(pred_route)
    gt_xy = latlon_to_xy(gt_route)

    gt_line = LineString(gt_xy)

    errors = []

    for p in pred_xy:

        pt = Point(p)

        errors.append(pt.distance(gt_line))

    errors = np.asarray(errors)

    return {
        "mean": errors.mean(),
        "rmse": np.sqrt(np.mean(errors**2)),
        "max": errors.max()
    }

def resample_route(route, n_points):
    """
    Uniform resampling.
    """

    route = np.asarray(route)

    old_idx = np.linspace(0, 1, len(route))
    new_idx = np.linspace(0, 1, n_points)

    lat = np.interp(new_idx, old_idx, route[:,0])
    lon = np.interp(new_idx, old_idx, route[:,1])

    return np.column_stack((lat, lon))

def calculate_ate(pred_route, gt_route):

    n = max(len(pred_route), len(gt_route))

    pred = resample_route(pred_route, n)
    gt = resample_route(gt_route, n)

    pred_xy = latlon_to_xy(pred)
    gt_xy = latlon_to_xy(gt)

    errors = np.linalg.norm(pred_xy - gt_xy, axis=1)

    return {
        "mean": errors.mean(),
        "rmse": np.sqrt(np.mean(errors**2)),
        "max": errors.max()
    }

def variance_of_laplacian(image):
	# compute the Laplacian of the image and then return the focus
	# measure, which is simply the variance of the Laplacian
    gray = img2gray(image)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def get_polygon_points(image_name, annotation):
    # Find based on image_id
    image_id = next(
        (img["id"] for img in annotation["images"]
         if img["extra"]["name"] == image_name),
        None
    )
    if image_id is None:
        return []
    
    # Look for annotation based on image_id
    ann = next(
        (ann for ann in annotation["annotations"]
         if ann["image_id"] == image_id),
        None
    )
    if ann is None:
        return []
    
    polygon_points = []
    for seg in ann["segmentation"]:
        pts = [(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)]
        polygon_points.append(pts)

    return polygon_points

def img2gray(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray

def get_new_pose_kp(img, W, H, K, polygon_points, kp_choice, detector, matcher, kp1, des1):
    img = cv2.resize(img, (W, H))
    kp2, des2 = detect_and_compute(img, detector, kp_choice)
    
    M = match_and_transform_pose(kp1, kp2, des1, des2, matcher, K)
    img = cv2.resize(img, (W, H))
    kp2, des2 = detect_and_compute(img, detector, kp_choice)
    return polygon_points

def resample_dataframe(df, target_hz):
    """
    Resample dataframe based on timestamp column.
    Timestamp is assumed to be in nanoseconds.
    """

    if "timestamp" not in df.columns:
        raise Exception("Column 'timestamp' not found.")

    df = df.sort_values("timestamp").reset_index(drop=True)

    timestamp = df["timestamp"].values.astype(np.int64)

    start_time = timestamp[0]
    end_time = timestamp[-1]

    period_ns = int(1e9 / target_hz)

    new_timestamp = np.arange(start_time,end_time + period_ns,period_ns,dtype=np.int64)

    result = pd.DataFrame({"timestamp": new_timestamp})

    numeric_cols = [c for c in df.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(df[c])]

    # Using numpy linear interpolation to fill the data at desired timestamp
    for col in numeric_cols:
        result[col] = np.interp(new_timestamp,timestamp,df[col].values)

    return result


def dataframe_to_csv_bytes(df):
    output = BytesIO()
    output.write(df.to_csv(index=False).encode("utf-8"))
    output.seek(0)
    return output

def estimate_sampling_rate(df, timestamp_col="timestamp", skip_first=2):
    """
    Estimate sampling frequency (Hz) based on timestamp.

    Parameters
    ----------
    df : pandas.DataFrame
    timestamp_col : str
    skip_first : int
        Number of skipped sample.

    Returns
    -------
    dict
    """

    ts = df[timestamp_col].to_numpy(dtype=np.int64)

    if len(ts) < skip_first + 2:
        raise ValueError("Jumlah data terlalu sedikit.")

    # time difference
    dt = np.diff(ts)
    # Omit first samples
    dt = dt[skip_first:]
    # Omit invalid time (0 or below)
    dt = dt[dt > 0]

    hz = 1e9 / dt

    return {
        "median_hz": np.median(hz),
        "mean_hz": np.mean(hz),
        "min_hz": np.min(hz),
        "max_hz": np.max(hz),
        "std_hz": np.std(hz),
    }

def natural_key(filename):
    """
    Sort file naturally.
    frame_2.jpg < frame_10.jpg
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r'(\d+)', filename)
    ]

@st.cache_data
def load_images(folder):
    folder = Path(folder)

    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]

    files = []
    for ext in exts:
        files.extend(folder.glob(ext))

    files = sorted(files, key=lambda x: natural_key(x.name))
    return files

def draw_polygon_preview(image_path, points):
    """
    points :
    [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
    """

    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    valid = all(
        p[0] is not None and p[1] is not None
        for p in points
    )

    if valid:

        pts = np.array(points, dtype=np.int32)

        cv2.polylines(
            img,
            [pts],
            True,
            (0,255,0),
            3
        )

        for p in pts:
            cv2.circle(img, tuple(p), 5, (255,0,0), -1)

    return img

def _sort_image_paths_by_frame(image_paths):
    """
    Sort image paths by frame number from smallest to largest.

    Supports filenames such as:
        frame_1_jpg.jpg
        frame_2_jpg.jpg
        frame_10_jpg.jpg

    If no frame number is found, natural filename ordering is used.
    """
    return sorted(
        image_paths,
        key=lambda p: (
            extract_frame_number(Path(p).name),
            natural_key(Path(p).name)
        )
    )


def _prepare_polygon(points):
    """
    Convert polygon points to OpenCV float32 format.

    Accepts:
        [[x1, y1], [x2, y2], ...]

    Returns:
        numpy array with shape (N, 2), dtype float32
    """
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def _draw_filtered_slam_result(
    img,
    pred_polygon,
    gt_polygon,
    iou,
    blur,
    num_keypoints,
    elapsed_time,
    skipped_count
):
    """
    Draw prediction and ground truth polygon on the image.
    """

    vis = img.copy()

    # Ground truth = green
    if gt_polygon is not None and len(gt_polygon) >= 3:
        cv2.polylines(
            vis,
            [gt_polygon.astype(np.int32)],
            True,
            (0, 255, 0),
            5
        )

    # Prediction = red
    if pred_polygon is not None and len(pred_polygon) >= 3:
        cv2.polylines(
            vis,
            [pred_polygon.astype(np.int32)],
            True,
            (0, 0, 255),
            5
        )

    cv2.putText(
        vis,
        f"IoU = {iou:.3f}",
        (50, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (255, 0, 0),
        3
    )

    cv2.putText(
        vis,
        f"Blur = {blur:.3f}",
        (50, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (255, 0, 0),
        3
    )

    # cv2.putText(
    #     vis,
    #     f"Keypoints/Matches = {num_keypoints}",
    #     (50, 220),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     2,
    #     (255, 0, 0),
    #     3
    # )

    cv2.putText(
        vis,
        f"Process Time = {elapsed_time:.3f} s",
        (50, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (255, 0, 0),
        3
    )

    cv2.putText(
        vis,
        f"Skipped Frames = {skipped_count}",
        (50, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (255, 0, 0),
        3
    )

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def process_filtered_kp_slam(
    W,
    H,
    K,
    image_paths,
    start_polygon_points,
    end_polygon_points,
    kp_choice,
    detector,
    matcher,
    blur_threshold=300,
    kp_count_threshold=100
):
    """
    Process filtered keypoint-based SLAM using ORB or SIFT.

    Processing logic:
    -----------------
    1. Sort image_paths by frame number.
    2. The first frame is initialized using start_polygon_points.
    3. For every subsequent frame:
       - Calculate Laplacian blur.
       - Detect keypoints.
       - Skip the frame if:
           blur < blur_threshold
           OR
           number of keypoints < kp_count_threshold
       - If skipped, the previous valid frame remains the reference.
       - If valid, estimate camera motion from the previous valid
         frame to the current frame.
       - Transform the previously predicted polygon.
    4. The last frame in image_paths is always returned as the final
       visualization. If it was skipped, the polygon is predicted from
       the last valid frame to the last frame.
    5. end_polygon_points is used as the ground-truth polygon for
       the final frame.

    Returns
    -------
    dict
        {
            "image": final RGB visualization,
            "iou": final IoU,
            "average_time": average processing time of valid frames,
            "processed_frames": number of successfully processed frames,
            "skipped_frames": number of skipped frames,
            "skip_indices": list of skipped frame indices,
            "skip_filenames": list of skipped filenames,
            "final_pred_polygon": final predicted polygon,
            "final_gt_polygon": final ground-truth polygon,
            "process_times": list of processing times,
            "blur_list": list of blur values,
            "keypoint_list": list of detected keypoint counts
        }
    """

    if image_paths is None or len(image_paths) == 0:
        raise ValueError("image_paths is empty.")

    if start_polygon_points is None or len(start_polygon_points) < 3:
        raise ValueError(
            "start_polygon_points must contain at least 3 points."
        )

    if end_polygon_points is None or len(end_polygon_points) < 3:
        raise ValueError(
            "end_polygon_points must contain at least 3 points."
        )

    # ---------------------------------------------------------
    # Sort frames
    # ---------------------------------------------------------
    image_paths = _sort_image_paths_by_frame(image_paths)

    # ---------------------------------------------------------
    # Initial polygon
    # ---------------------------------------------------------
    pred_polygon = _prepare_polygon(start_polygon_points)

    # Ground truth of the final frame
    gt_polygon = _prepare_polygon(end_polygon_points)

    # ---------------------------------------------------------
    # Variables
    # ---------------------------------------------------------
    process_times = []
    blur_list = []
    keypoint_list = []

    skipped_indices = []
    skipped_filenames = []

    processed_frames = 0
    skipped_frames = 0

    # Previous VALID frame
    prev_img = None
    kp1 = None
    des1 = None

    # ---------------------------------------------------------
    # Process frames sequentially
    # ---------------------------------------------------------
    for idx, img_path in enumerate(image_paths):

        img = cv2.imread(str(img_path))

        if img is None:
            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1
            continue

        img = cv2.resize(img, (W, H))

        # -----------------------------------------------------
        # First frame
        # -----------------------------------------------------
        if idx == 0:

            blur = variance_of_laplacian(img)

            kp1, des1 = detect_and_compute(
                img,
                detector,
                kp_choice
            )

            num_keypoints = 0 if kp1 is None else len(kp1)

            blur_list.append(blur)
            keypoint_list.append(num_keypoints)

            # The initial frame becomes the first valid reference
            if (
                blur >= blur_threshold
                and num_keypoints >= kp_count_threshold
            ):
                prev_img = img.copy()
                processed_frames += 1

            else:
                # Even if the first frame fails the filtering condition,
                # we still need a reference frame to start the trajectory.
                #
                # The initial polygon is known from ground truth, so
                # we keep the first frame as initialization.
                prev_img = img.copy()
                processed_frames += 1

            continue

        # -----------------------------------------------------
        # Blur filtering
        # -----------------------------------------------------
        blur = variance_of_laplacian(img)

        if blur < blur_threshold:

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            blur_list.append(blur)
            keypoint_list.append(0)

            continue

        # -----------------------------------------------------
        # Start timer
        # -----------------------------------------------------
        start_time = time.perf_counter()

        # -----------------------------------------------------
        # Detect keypoints
        # -----------------------------------------------------
        kp2, des2 = detect_and_compute(
            img,
            detector,
            kp_choice
        )

        num_keypoints = 0 if kp2 is None else len(kp2)

        blur_list.append(blur)
        keypoint_list.append(num_keypoints)

        # -----------------------------------------------------
        # Keypoint count filtering
        # -----------------------------------------------------
        if num_keypoints < kp_count_threshold:

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            continue

        # -----------------------------------------------------
        # Check descriptors
        # -----------------------------------------------------
        if (
            prev_img is None
            or kp1 is None
            or des1 is None
            or kp2 is None
            or des2 is None
        ):

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            continue

        # -----------------------------------------------------
        # Estimate camera motion
        # -----------------------------------------------------
        try:

            M, num_match = match_and_transform_pose(
                kp1,
                kp2,
                des1,
                des2,
                matcher,
                K
            )

        except Exception:
            # The function above requires a matcher.
            # This branch is replaced below by the actual matcher
            # implementation in the wrapper-compatible version.
            raise

        # -----------------------------------------------------
        # Predict polygon
        # -----------------------------------------------------
        pred_polygon = predict_polygon_pose(
            pred_polygon,
            W,
            H,
            M
        )

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time

        process_times.append(elapsed_time)
        processed_frames += 1

        # -----------------------------------------------------
        # Update ONLY after successful processing
        # -----------------------------------------------------
        prev_img = img.copy()
        kp1 = kp2
        des1 = des2

    # ---------------------------------------------------------
    # Final frame
    # ---------------------------------------------------------
    final_img = cv2.imread(str(image_paths[-1]))

    if final_img is None:
        raise ValueError(
            f"Cannot read final frame: {image_paths[-1]}"
        )

    final_img = cv2.resize(final_img, (W, H))

    final_blur = variance_of_laplacian(final_img)

    final_iou = polygon_iou(
        pred_polygon,
        gt_polygon
    )

    average_time = (
        float(np.mean(process_times))
        if len(process_times) > 0
        else 0.0
    )

    final_vis = _draw_filtered_slam_result(
        final_img,
        pred_polygon,
        gt_polygon,
        final_iou,
        final_blur,
        keypoint_list[-1] if len(keypoint_list) > 0 else 0,
        process_times[-1] if len(process_times) > 0 else 0.0,
        skipped_frames
    )

    return {
        "image": final_vis,
        "iou": float(final_iou),
        "average_time": average_time,
        "processed_frames": processed_frames,
        "skipped_frames": skipped_frames,
        "skip_indices": skipped_indices,
        "skip_filenames": skipped_filenames,
        "final_pred_polygon": pred_polygon,
        "final_gt_polygon": gt_polygon,
        "process_times": process_times,
        "blur_list": blur_list,
        "keypoint_list": keypoint_list,
    }


def process_filtered_superpoint_slam(
    W,
    H,
    image_paths,
    start_polygon_points,
    end_polygon_points,
    matching,
    blur_threshold=300,
    kp_count_threshold=100
):
    """
    Process filtered SuperPoint + SuperGlue SLAM.

    Processing logic:
    -----------------
    1. Sort image_paths by frame number.
    2. The first frame is initialized using start_polygon_points.
    3. For every subsequent frame:
       - Calculate Laplacian blur.
       - Run SuperPoint + SuperGlue matching.
       - Skip the frame if:
           blur < blur_threshold
           OR
           number of matched keypoints < kp_count_threshold
       - If skipped, the previous valid frame remains the reference.
       - If valid, estimate the camera transformation from the
         previous valid frame to the current frame.
       - Transform the previously predicted polygon.
    4. The final frame is always visualized.
    5. end_polygon_points is used as the ground truth polygon
       of the final frame.

    Returns
    -------
    dict
        {
            "image": final RGB visualization,
            "iou": final IoU,
            "average_time": average processing time,
            ...
        }
    """

    if image_paths is None or len(image_paths) == 0:
        raise ValueError("image_paths is empty.")

    if start_polygon_points is None or len(start_polygon_points) < 3:
        raise ValueError(
            "start_polygon_points must contain at least 3 points."
        )

    if end_polygon_points is None or len(end_polygon_points) < 3:
        raise ValueError(
            "end_polygon_points must contain at least 3 points."
        )

    # ---------------------------------------------------------
    # Sort frames
    # ---------------------------------------------------------
    image_paths = _sort_image_paths_by_frame(image_paths)

    # ---------------------------------------------------------
    # Initial polygon
    # ---------------------------------------------------------
    pred_polygon = _prepare_polygon(start_polygon_points)

    # Final ground truth
    gt_polygon = _prepare_polygon(end_polygon_points)

    # ---------------------------------------------------------
    # Variables
    # ---------------------------------------------------------
    process_times = []
    blur_list = []
    match_list = []

    skipped_indices = []
    skipped_filenames = []

    processed_frames = 0
    skipped_frames = 0

    # Previous VALID frame
    img_prev = None

    # ---------------------------------------------------------
    # Process frames
    # ---------------------------------------------------------
    for idx, img_path in enumerate(image_paths):

        img = cv2.imread(str(img_path))

        if img is None:
            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1
            continue

        img = cv2.resize(img, (W, H))

        # -----------------------------------------------------
        # First frame
        # -----------------------------------------------------
        if idx == 0:

            img_prev = img.copy()

            blur = variance_of_laplacian(img)

            blur_list.append(blur)
            match_list.append(0)

            processed_frames += 1

            continue

        # -----------------------------------------------------
        # Blur filtering
        # -----------------------------------------------------
        blur = variance_of_laplacian(img)

        blur_list.append(blur)

        if blur < blur_threshold:

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            match_list.append(0)

            continue

        # -----------------------------------------------------
        # SuperPoint + SuperGlue
        # -----------------------------------------------------
        start_time = time.perf_counter()

        try:

            pts1, pts2 = superpoint_match(
                img_prev,
                img,
                matching
            )

        except Exception:

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            match_list.append(0)

            continue

        num_match = len(pts1)

        # -----------------------------------------------------
        # Keypoint/match filtering
        # -----------------------------------------------------
        if num_match < kp_count_threshold:

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            match_list.append(num_match)

            continue

        # -----------------------------------------------------
        # Estimate camera transformation
        # -----------------------------------------------------
        try:

            M = transform_camera_pose(
                pts1,
                pts2
            )

        except Exception:

            skipped_indices.append(idx)
            skipped_filenames.append(Path(img_path).name)
            skipped_frames += 1

            match_list.append(num_match)

            continue

        # -----------------------------------------------------
        # Predict polygon
        # -----------------------------------------------------
        pred_polygon = predict_polygon_pose(
            pred_polygon,
            W,
            H,
            M
        )

        end_time = time.perf_counter()

        elapsed_time = end_time - start_time

        process_times.append(elapsed_time)
        match_list.append(num_match)

        processed_frames += 1

        # -----------------------------------------------------
        # Update previous frame ONLY after successful process
        # -----------------------------------------------------
        img_prev = img.copy()

    # ---------------------------------------------------------
    # Final frame
    # ---------------------------------------------------------
    final_img = cv2.imread(str(image_paths[-1]))

    if final_img is None:
        raise ValueError(
            f"Cannot read final frame: {image_paths[-1]}"
        )

    final_img = cv2.resize(final_img, (W, H))

    final_blur = variance_of_laplacian(final_img)

    final_iou = polygon_iou(
        pred_polygon,
        gt_polygon
    )

    average_time = (
        float(np.mean(process_times))
        if len(process_times) > 0
        else 0.0
    )

    final_match_count = (
        match_list[-1]
        if len(match_list) > 0
        else 0
    )

    final_elapsed_time = (
        process_times[-1]
        if len(process_times) > 0
        else 0.0
    )

    final_vis = _draw_filtered_slam_result(
        final_img,
        pred_polygon,
        gt_polygon,
        final_iou,
        final_blur,
        final_match_count,
        final_elapsed_time,
        skipped_frames
    )

    return {
        "image": final_vis,
        "iou": float(final_iou),
        "average_time": average_time,
        "processed_frames": processed_frames,
        "skipped_frames": skipped_frames,
        "skip_indices": skipped_indices,
        "skip_filenames": skipped_filenames,
        "final_pred_polygon": pred_polygon,
        "final_gt_polygon": gt_polygon,
        "process_times": process_times,
        "blur_list": blur_list,
        "match_list": match_list,
    }

def get_yolo_seg(image, model_path, conf=0.25, device="cuda"):
    """
    Run YOLO26-Seg inference on a single image.

    Args:
        image (numpy.ndarray): Input image (BGR, OpenCV format).
        model_path (str): Path to YOLO26-Seg model (.pt).
        conf (float): Confidence threshold.
        device (str | None): "cpu", "cuda", "0", dll.

    Returns:
        ultralytics.engine.results.Results:
            Prediction result.
    """
    model = YOLO(model_path)

    results = model.predict(
        source=image,
        conf=conf,
        device=device,
        verbose=False
    )

    return results[0]

def get_largest_segmentation(results, class_id=0):
    """
    Take object from certain class with the largest segmentation region.

    Args:
        results: ultralytics.engine.results.Results
        class_id (int): Class.

    Returns:
        dict or None:
            {
                "index": object index results,
                "mask": binary mask (H, W),
                "polygon": polygon (Nx2),
                "box": xyxy,
                "confidence": confidence,
                "area": mask region (pixel)
            }
    """

    if results.masks is None:
        return None

    masks = results.masks.data.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)
    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    polygons = results.masks.xy

    largest = None
    max_area = -1

    for i in range(len(classes)):
        if classes[i] != class_id:
            continue

        area = np.count_nonzero(masks[i])

        if area > max_area:
            max_area = area
            largest = {
                "index": i,
                "mask": masks[i],
                "polygon": polygons[i],
                "box": boxes[i],
                "confidence": confs[i],
                "area": area,
            }

    return largest

def get_centroid(mask):
    """
    Fetch centroid from segmentation mask.

    Args:
        mask : np.uint8

    Returns:
        tuple or None:
            (cx, cy) in pixel coordinate.
    """

    M = cv2.moments(mask)

    if M["m00"] == 0:
        return None

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]

    return (cx, cy)

def triangulate_points(P1, P2, pts1, pts2):
    """Compute 3D world points from camera poses and kp matches"""
    points_4D = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    points_4D /= points_4D[3]
    points_3D = points_4D[:3]
    return points_3D

def scale_rotation(
    rotation: np.ndarray,
    gain: float,
    axes: np.ndarray,
) -> np.ndarray:
    """Mask and scale the X/Y/Z components of an SO(3) rotation vector."""
    # Convert the 3x3 rotation matrix into a rotation angle.
    # For a valid rotation matrix, cos(theta) = (trace(R) - 1) / 2.
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cosine))
    if angle < 1e-12:
        return np.eye(3)  # Nearly zero rotation -> identity matrix
    # Extract the rotation axis from the antisymmetric part of R.
    skew = (rotation - rotation.T) / (2.0 * np.sin(angle))
    rotation_axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    # Apply the axis mask and scaling factor.
    # This keeps only the selected X/Y/Z directions and changes the rotation magnitude.
    scaled_vector = gain * axes * angle * rotation_axis
    scaled_angle = float(np.linalg.norm(scaled_vector))
    if scaled_angle < 1e-12:
        return np.eye(3)  # After masking, no effective rotation remains
    # Normalize the scaled axis to make it a unit vector.
    scaled_axis = scaled_vector / scaled_angle
    # Build the skew-symmetric matrix from the new axis.
    skew = np.array([
        [0.0, -scaled_axis[2], scaled_axis[1]],
        [scaled_axis[2], 0.0, -scaled_axis[0]],
        [-scaled_axis[1], scaled_axis[0], 0.0],
    ])
    # Rodrigues' rotation formula to reconstruct a new rotation matrix.
    return (
        np.eye(3)
        + np.sin(scaled_angle) * skew
        + (1.0 - np.cos(scaled_angle)) * (skew @ skew)
    )

def mat_to_str(M):
    """Convert scalar, 1D, or 2D array into readable multiline string."""
    M = np.asarray(M)

    # Skalar
    if M.ndim == 0:
        return f"[{M:.6f}]"

    # Vektor 1D: satu baris
    if M.ndim == 1:
        row = "[" + " ".join(f"{v:.6f}" for v in M) + "]"
        return row

    # Matrix 2D: beberapa baris
    rows = ["[" + " ".join(f"{v:.6f}" for v in row) + "]" for row in M]
    return "\n".join(rows)

def mask_iou(mask1, mask2):
    """
    Compute IoU between two binary masks (numpy arrays, same shape).

    Args:
        mask1, mask2 : np.ndarray
            Binary/boolean mask (H, W).

    Returns:
        float : IoU value (0.0 - 1.0)
    """
    if mask1.shape != mask2.shape:
        raise ValueError(
            f"mask_iou: shape mismatch {mask1.shape} vs {mask2.shape}. "
            "Resize both masks to the same size before calling mask_iou()."
        )

    m1 = mask1.astype(bool)
    m2 = mask2.astype(bool)

    intersection = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()

    if union == 0:
        return 0.0

    return float(intersection) / float(union)


def resize_mask_to(mask, W, H):
    """
    Resize a binary segmentation mask to a target (W, H) so it aligns
    with the resized video frame. YOLO-Seg mask output resolution does
    not necessarily match the frame size used elsewhere in the pipeline.

    Args:
        mask : np.ndarray
            Binary/float mask, any shape.
        W, H : int
            Target width and height (same convention as cv2.resize).

    Returns:
        np.ndarray (H, W) uint8, values in {0, 1}.
    """
    mask = mask.astype(np.uint8)

    if mask.shape[0] != H or mask.shape[1] != W:
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

    return mask


def _run_superpoint_trajectory_pass(
    video_path,
    W, H, K,
    matching,
    blur_threshold=0,
    kp_count_threshold=2,
    yolo_model_path=None,
    yolo_conf=0.25,
    yolo_device="cuda",
    seg_class_id=0,
    seg_iou_threshold=0.7,
    seg_centroid_dist_threshold=50.0,
    apply_seg_filter=True,
):
    """
    Satu kali proses penuh video untuk menghasilkan trajectory.

    apply_seg_filter=True  -> fitur skip berbasis IoU segmentasi YOLO aktif
                               (get_yolo_seg dipanggil, frame dengan IoU
                               segmentasi rendah di-skip).
    apply_seg_filter=False -> fitur skip berbasis IoU segmentasi YOLO
                               dinonaktifkan total (get_yolo_seg TIDAK
                               dipanggil), semua frame yang lolos blur &
                               kp_count & pose recovery langsung
                               diakumulasikan ke trajectory.
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    process_times = []
    blur_list = []
    match_list = []

    processed_frames = 0
    skipped_frames = 0

    img_prev = None

    # -------------------------------
    # Global pose
    # -------------------------------
    R_global = np.eye(3)
    t_global = np.zeros((3, 1)) * 0.1

    trajectory = []
    trajectory.append([0.0, 0.0])

    # ---------------------------------
    # Save analysis
    # ---------------------------------
    R_record = []
    t_record = []
    R_scaled_record = []
    R_global_record = []
    t_global_record = []
    frame_number = -1
    frame_record = []
    IoU_record = []  # 1 nilai per entri di frame_record (NaN bila tidak dihitung)

    # ---------------------------------
    # Segmentation tracking state
    # (mengacu pada frame yang sedang tersimpan sebagai img_prev)
    # ---------------------------------
    seg_enabled = apply_seg_filter and (yolo_model_path is not None)
    prev_seg_data = None  # {"mask": ..., "centroid": ...}

    while True:

        ret, img = cap.read()

        if not ret:
            break

        # ## TODO: DELETE DEBUG AFTER EXCEL SAVING SUCCESS
        # if frame_number == 10 :
        #     break

        frame_number += 1

        img = cv2.resize(img, (W, H))

        # ---------------------------------
        # First frame
        # ---------------------------------
        if img_prev is None:

            img_prev = img.copy()

            blur = variance_of_laplacian(img)

            blur_list.append(blur)
            match_list.append(0)

            processed_frames += 1

            # Ambil segmentasi objek terbesar dari frame pertama
            # sebagai acuan pembanding untuk frame berikutnya.
            if seg_enabled:
                seg_results = get_yolo_seg(
                    img, yolo_model_path, conf=yolo_conf, device=yolo_device
                )
                largest = get_largest_segmentation(seg_results, class_id=seg_class_id)

                if largest is not None:
                    largest_mask = resize_mask_to(largest["mask"], W, H)
                    prev_seg_data = {
                        "mask": largest_mask,
                        "centroid": get_centroid(largest_mask),
                    }

            continue

        # ---------------------------------
        # Blur filtering
        # ---------------------------------
        blur = variance_of_laplacian(img)
        blur_list.append(blur)

        if blur < blur_threshold:

            skipped_frames += 1
            match_list.append(0)
            print("frame skipped due to blur")

            continue

        # ---------------------------------
        # Matching
        # ---------------------------------
        start_time = time.perf_counter()

        try:

            pts1, pts2 = superpoint_match(img_prev, img, matching, )

        except Exception:

            skipped_frames += 1
            match_list.append(0)

            continue

        num_match = len(pts1)

        if num_match < kp_count_threshold:

            skipped_frames += 1
            match_list.append(num_match)
            print("frame skipped due to low kp")

            continue

        # ---------------------------------
        # Segmentation-based skip check
        # ---------------------------------
        skip_due_to_segmentation = False
        current_largest = None
        seg_iou_value = np.nan  # NaN jika IoU tidak sempat dihitung di frame ini

        if seg_enabled:

            current_seg_results = get_yolo_seg(
                img, yolo_model_path, conf=yolo_conf, device=yolo_device
            )
            current_largest = get_largest_segmentation(
                current_seg_results, class_id=seg_class_id
            )

            if prev_seg_data is not None:

                # Rotasi/transform segmentasi objek terbesar frame-1
                # menggunakan homography dari titik-titik match saat ini.
                try:
                    M_seg = transform_camera_pose(pts1, pts2)
        
                except Exception:
        
                    skipped_frames += 1
                    match_list.append(num_match)
                    print("frame skipped due to lack of matched points")
        
                    continue
                

                if M_seg is not None:

                    warped_mask = cv2.warpPerspective(
                        prev_seg_data["mask"], M_seg, (W, H)
                    )
                    warped_mask = (warped_mask > 0.5).astype(np.uint8)
                    warped_centroid = get_centroid(warped_mask)

                    if current_largest is not None and warped_centroid is not None:

                        current_mask = resize_mask_to(current_largest["mask"], W, H)
                        current_centroid = get_centroid(current_mask)

                        if current_centroid is not None:

                            centroid_dist = math.hypot(
                                warped_centroid[0] - current_centroid[0],
                                warped_centroid[1] - current_centroid[1],
                            )

                            if centroid_dist <= seg_centroid_dist_threshold:
                                # Objek dipastikan sama -> bandingkan IoU
                                seg_iou_value = mask_iou(warped_mask, current_mask)

                                if seg_iou_value < seg_iou_threshold:
                                    skip_due_to_segmentation = True

                            # else: objek terbesar berbeda identitas ->
                            # fitur skip tidak diterapkan, frame tetap lolos.

                    # else: objek terbesar frame-1 sudah menghilang di
                    # frame saat ini -> fitur skip tidak diterapkan,
                    # frame tetap lolos.

        if skip_due_to_segmentation:

            skipped_frames += 1
            match_list.append(num_match)
            print("frame skipped due to low segmentation IoU")

            continue

        # ---------------------------------
        # Relative camera pose
        # ---------------------------------
        try:
            E, mask = find_essential_matrix_superpoint(pts1, pts2, K)
            R, t = recover_camera_pose(E, pts1, pts2, K, mask)

            R_record.append(R)
            t_record.append(t)

        except Exception:

            skipped_frames += 1
            match_list.append(num_match)
            print("frame skipped due to failed camera pose")

            continue

        # ---------------------------------
        # Accumulate pose
        # ---------------------------------
        # Translation scale calculated by dividing traveling distance by number of video frame.
        t_global = t_global + R_global @ (-0.06 * t)  

        R_scaled = scale_rotation(R, 1, np.array([0, 1, 1]))
        R_global = R_global @ R_scaled.T

        R_scaled_record.append(R_scaled)
        R_global_record.append(R_global)
        t_global_record.append(t_global)
        frame_record.append(frame_number)
        IoU_record.append(seg_iou_value)

        trajectory.append([
            float(t_global[0, 0]),
            float(t_global[2, 0])
        ])

        elapsed = time.perf_counter() - start_time

        process_times.append(elapsed)

        match_list.append(num_match)

        processed_frames += 1

        img_prev = img.copy()

        # ---------------------------------
        # Update stored segmentation, mengacu pada img_prev yang baru
        # ---------------------------------
        if seg_enabled:

            if current_largest is not None:
                current_mask = resize_mask_to(current_largest["mask"], W, H)
                prev_seg_data = {
                    "mask": current_mask,
                    "centroid": get_centroid(current_mask),
                }
            else:
                prev_seg_data = None

    cap.release()

    trajectory = np.asarray(trajectory)

    average_time = (
        float(np.mean(process_times))
        if len(process_times) > 0
        else 0.0
    )

    return {
        "trajectory": trajectory,
        "average_time": average_time,
        "processed_frames": processed_frames,
        "skipped_frames": skipped_frames,
        "process_times": process_times,
        "blur_list": blur_list,
        "match_list": match_list,
        "R_record": R_record,
        "t_record": t_record,
        "R_scaled_record": R_scaled_record,
        "R_global_record": R_global_record,
        "t_global_record": t_global_record,
        "IoU_record": IoU_record,
        "frame_record": frame_record,
    }


def _save_trajectory_excel(result, output_path):
    """
    Simpan hasil satu pass trajectory (dari _run_superpoint_trajectory_pass)
    ke file Excel.
    """
    R_record_str = [mat_to_str(R) for R in result["R_record"]]
    R_scaled_str = [mat_to_str(R) for R in result["R_scaled_record"]]
    R_global_str = [mat_to_str(R) for R in result["R_global_record"]]
    t_record_str = [mat_to_str(t) for t in result["t_record"]]
    t_global_str = [mat_to_str(t) for t in result["t_global_record"]]
    IoU_record_str = [mat_to_str(v) for v in result["IoU_record"]]
    trajectory_str = [mat_to_str(p) for p in result["trajectory"][1:]]

    df = pd.DataFrame({
        "frame": result["frame_record"],
        "R_record": R_record_str,
        "R_scaled": R_scaled_str,
        "t_record": t_record_str,
        "R_global": R_global_str,
        "t_global": t_global_str,
        "IoU_record": IoU_record_str,
        "trajectory": trajectory_str
    })

    df.to_excel(output_path, index=False)


def process_superpoint_trajectory(
    video_path,
    gt_csv_path,
    W, H, K,
    matching,
    blur_threshold=0,
    kp_count_threshold=2,
    yolo_model_path=None,
    yolo_conf=0.25,
    yolo_device="cuda",
    seg_class_id=0,
    seg_iou_threshold=0.7,
    seg_centroid_dist_threshold=50.0,
    enable_seg_skip=True,
    excel_path_yolo_filter="analysis_record_yolo_filter.xlsx",
    excel_path_no_filter="analysis_record_no_filter.xlsx",
):
    """
    Estimate 2D trajectory using SuperPoint + SuperGlue.

    Fungsi ini menjalankan video sebanyak DUA KALI (dua pass independen)
    untuk membandingkan:

        1. "yolo_filter" -> fitur skip berbasis IoU segmentasi YOLO AKTIF.
           Frame di-skip (posisi tidak diakumulasikan) apabila objek
           segmentasi terbesar (class `seg_class_id`) pada frame
           sebelumnya (img_prev), setelah dirotasi/ditransformasi
           menggunakan homography M = transform_camera_pose(pts1, pts2),
           memiliki IoU < seg_iou_threshold terhadap objek segmentasi
           terbesar pada frame saat ini. Kesamaan objek diverifikasi
           dulu lewat jarak centroid (<= seg_centroid_dist_threshold).
           Jika objek terbesar frame-1 menghilang di frame saat ini,
           ATAU identitas objeknya berbeda (jarak centroid terlalu jauh),
           fitur skip ini TIDAK diterapkan (frame tetap diloloskan),
           namun segmentasi frame saat ini tetap disimpan untuk
           dibandingkan dengan frame berikutnya.

        2. "no_filter" -> fitur skip berbasis IoU segmentasi YOLO
           DIMATIKAN total (get_yolo_seg tidak dipanggil sama sekali).
           Semua frame yang lolos blur_threshold, kp_count_threshold,
           dan pose recovery langsung diakumulasikan ke trajectory.

    Kedua pass memakai kriteria blur_threshold, kp_count_threshold, dan
    logika essential matrix / pose recovery yang identik -- satu-satunya
    perbedaan adalah ada/tidaknya gating berbasis segmentasi YOLO. Video
    diproses dua kali secara independen (bukan dalam satu loop yang sama)
    karena pass "yolo_filter" bisa menahan img_prev saat sebuah frame
    di-skip akibat IoU rendah, sedangkan pass "no_filter" tidak pernah
    menahan img_prev karena alasan ini -- sehingga urutan pasangan frame
    yang di-matching (img_prev, img) bisa berbeda antara kedua pass
    seiring berjalannya video.

    Parameters (baru)
    ------------------
    yolo_model_path : str atau None
        Path ke model YOLO-Seg (.pt). Jika None, pass "yolo_filter" akan
        berperilaku sama seperti "no_filter" (karena get_yolo_seg tidak
        bisa dipanggil).
    yolo_conf, yolo_device : lihat get_yolo_seg().
    seg_class_id : int
        Class id objek yang dijadikan acuan "objek terbesar".
    seg_iou_threshold : float
        Batas bawah IoU untuk pass "yolo_filter" (default 0.8).
    seg_centroid_dist_threshold : float
        Batas jarak centroid (pixel) untuk memastikan objek terbesar
        di frame-1 dan frame saat ini adalah objek yang sama.
    enable_seg_skip : bool
        Toggle on/off fitur skip berbasis segmentasi untuk pass
        "yolo_filter" (pass "no_filter" selalu mematikan fitur ini).
    excel_path_yolo_filter, excel_path_no_filter : str
        Path file Excel keluaran untuk masing-masing pass. Kolom
        "IoU_record" berisi nilai IoU segmentasi untuk setiap frame
        yang masuk trajectory (kosong/NaN bila IoU tidak dihitung di
        frame tersebut, mis. objek belum terdeteksi, menghilang, atau
        identitasnya berbeda).

    Returns
    -------
    dict
    {
        "trajectory_yolo_filter": Nx2 numpy array,
        "trajectory_no_filter": Nx2 numpy array,
        "gt_trajectory": Nx2 numpy array,
        "yolo_filter": {
            "average_time", "processed_frames", "skipped_frames",
            "process_times", "blur_list", "match_list"
        },
        "no_filter": {
            "average_time", "processed_frames", "skipped_frames",
            "process_times", "blur_list", "match_list"
        },
    }
    """

    # Ground truth (dimuat sekali, dipakai untuk kedua pass)
    gt_df = pd.read_csv(gt_csv_path)
    required_cols = ["video2_frame", "x", "y"]
    for col in required_cols:
        if col not in gt_df.columns:
            raise ValueError(f"Column '{col}' not found in {gt_csv_path}")

    gt_df = gt_df.sort_values("video2_frame")
    gt_trajectory = gt_df[["x", "y"]].to_numpy(dtype=np.float64)

    # ---------------------------------
    # Pass 1: dengan filter segmentasi YOLO
    # ---------------------------------
    result_yolo_filter = _run_superpoint_trajectory_pass(
        video_path, W, H, K, matching,
        blur_threshold=blur_threshold,
        kp_count_threshold=kp_count_threshold,
        yolo_model_path=yolo_model_path,
        yolo_conf=yolo_conf,
        yolo_device=yolo_device,
        seg_class_id=seg_class_id,
        seg_iou_threshold=seg_iou_threshold,
        seg_centroid_dist_threshold=seg_centroid_dist_threshold,
        apply_seg_filter=enable_seg_skip,
    )

    # ---------------------------------
    # Pass 2: tanpa filter segmentasi YOLO
    # ---------------------------------
    result_no_filter = _run_superpoint_trajectory_pass(
        video_path, W, H, K, matching,
        blur_threshold=blur_threshold,
        kp_count_threshold=kp_count_threshold,
        yolo_model_path=yolo_model_path,
        yolo_conf=yolo_conf,
        yolo_device=yolo_device,
        seg_class_id=seg_class_id,
        seg_iou_threshold=seg_iou_threshold,
        seg_centroid_dist_threshold=seg_centroid_dist_threshold,
        apply_seg_filter=False,
    )

    # ---------------------------------
    # Simpan masing-masing hasil ke file Excel terpisah
    # ---------------------------------
    _save_trajectory_excel(result_yolo_filter, excel_path_yolo_filter)
    _save_trajectory_excel(result_no_filter, excel_path_no_filter)

    return {
        "trajectory_yolo_filter": result_yolo_filter["trajectory"],
        "trajectory_no_filter": result_no_filter["trajectory"],
        "gt_trajectory": gt_trajectory,
        "yolo_filter": {
            "average_time": result_yolo_filter["average_time"],
            "processed_frames": result_yolo_filter["processed_frames"],
            "skipped_frames": result_yolo_filter["skipped_frames"],
            "process_times": result_yolo_filter["process_times"],
            "blur_list": result_yolo_filter["blur_list"],
            "match_list": result_yolo_filter["match_list"],
        },
        "no_filter": {
            "average_time": result_no_filter["average_time"],
            "processed_frames": result_no_filter["processed_frames"],
            "skipped_frames": result_no_filter["skipped_frames"],
            "process_times": result_no_filter["process_times"],
            "blur_list": result_no_filter["blur_list"],
            "match_list": result_no_filter["match_list"],
        },
    }


def _ridi_folder_categories(folder_name):
    """Extract non-numeric category tokens from a RIDI recording folder name."""
    categories = []
    for token in folder_name.split("_"):
        category = re.sub(r"\d+$", "", token).strip()
        if category:
            categories.append(category.lower())
    return categories


def get_ridi_categories(dataset_folder):
    """Return category names found in immediate RIDI recording subfolders."""
    dataset_folder = Path(dataset_folder).expanduser()
    if not dataset_folder.is_dir():
        return []

    categories = {
        category
        for folder in dataset_folder.iterdir()
        if folder.is_dir()
        for category in _ridi_folder_categories(folder.name)
    }
    return sorted(categories)


def get_ridi_folder_names(dataset_folder):
    """Return names of immediate recording subfolders in a RIDI dataset."""
    dataset_folder = Path(dataset_folder).expanduser()
    if not dataset_folder.is_dir():
        return []

    return sorted(
        (folder.name for folder in dataset_folder.iterdir() if folder.is_dir()),
        key=str.lower,
    )


def load_ridi_step_length_comparison_errors(results_folder):
    """Load per-step absolute errors and infer estimator methods from CSV names."""
    results_folder = Path(results_folder).expanduser()
    if not results_folder.is_dir():
        return pd.DataFrame(), [f"Results folder does not exist: {results_folder}"]

    csv_files = sorted(results_folder.glob("*.csv"), key=lambda path: path.name.lower())
    if not csv_files:
        return pd.DataFrame(), [f"No CSV files were found in {results_folder}."]

    records = []
    errors = []
    method_names = {
        "weinberg": "Weinberg",
        "kim": "Kim",
        "alvarez": "Alvarez",
    }

    for csv_path in csv_files:
        method_key = csv_path.stem.rsplit("_", 1)[-1].strip().lower()
        method_name = method_names.get(method_key, method_key.replace("-", " ").title())
        try:
            data = pd.read_csv(csv_path)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            errors.append(f"{csv_path.name}: could not be read ({error}).")
            continue

        normalized_columns = {
            str(column).strip().casefold(): column for column in data.columns
        }
        error_column = normalized_columns.get("absolute error (m)")
        if error_column is None:
            error_column = next(
                (
                    column
                    for normalized_name, column in normalized_columns.items()
                    if "absolute error" in normalized_name
                ),
                None,
            )
        if error_column is None:
            errors.append(f"{csv_path.name}: Absolute Error column was not found.")
            continue

        step_column = normalized_columns.get("detected step")
        absolute_errors = pd.to_numeric(data[error_column], errors="coerce")
        if step_column is None:
            step_orders = pd.Series(np.arange(1, len(data) + 1), index=data.index)
        else:
            step_text = data[step_column].astype(str)
            extracted_steps = step_text.str.extract(r"(\d+)", expand=False)
            step_orders = pd.to_numeric(extracted_steps, errors="coerce")
            fallback_orders = pd.Series(np.arange(1, len(data) + 1), index=data.index)
            step_orders = step_orders.fillna(fallback_orders)

        valid_rows = absolute_errors.notna() & step_orders.notna()
        for row_index in data.index[valid_rows]:
            records.append(
                {
                    "Step order": int(step_orders.loc[row_index]),
                    "Method": method_name,
                    "Absolute error (m)": float(absolute_errors.loc[row_index]),
                    "Source file": csv_path.name,
                }
            )

    return pd.DataFrame(
        records,
        columns=["Step order", "Method", "Absolute error (m)", "Source file"],
    ), errors


def load_ridi_imu_recording(recording_folder):
    """Load RIDI accelerometer, gyroscope, and detected step timestamps."""
    recording_folder = Path(recording_folder).expanduser()
    streams = {}
    errors = []

    for file_name, stream_name in (("linacce.txt", "Acceleration"), ("gyro.txt", "Angular velocity")):
        file_path = recording_folder / file_name
        if not file_path.is_file():
            errors.append(f"{file_name} was not found.")
            continue
        try:
            data = pd.read_csv(
                file_path,
                sep=r"\s+",
                comment="#",
                header=None,
                names=["timestamp", "X", "Y", "Z"],
                usecols=[0, 1, 2, 3],
            )
            for column in ("timestamp", "X", "Y", "Z"):
                data[column] = pd.to_numeric(data[column], errors="coerce")
            data = data.dropna().sort_values("timestamp").drop_duplicates("timestamp")
            if data.empty:
                errors.append(f"{file_name} contains no valid samples.")
                continue
            data["time"] = (data["timestamp"] - data["timestamp"].iloc[0]) / 1_000_000_000.0
            data.attrs["label"] = stream_name
            streams[stream_name] = data.reset_index(drop=True)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            errors.append(f"Could not read {file_name}: {error}")

    step_path = recording_folder / "step.txt"
    steps = pd.DataFrame(columns=["timestamp", "step"])
    if not step_path.is_file():
        errors.append("step.txt was not found.")
    else:
        try:
            steps = pd.read_csv(
                step_path,
                sep=r"\s+",
                comment="#",
                header=None,
                names=["timestamp", "step"],
                usecols=[0, 1],
            )
            steps["timestamp"] = pd.to_numeric(steps["timestamp"], errors="coerce")
            steps["step"] = pd.to_numeric(steps["step"], errors="coerce")
            steps = steps.dropna().sort_values("step").reset_index(drop=True)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            errors.append(f"Could not read step.txt: {error}")

    return streams, steps, errors


def smooth_ridi_imu_stream(data, window_size=5):
    """Return an IMU stream with centered rolling-mean axis values."""
    smoothed_data = data.copy()
    for axis_name in ("X", "Y", "Z"):
        smoothed_data[axis_name] = smoothed_data[axis_name].rolling(
            window=window_size,
            center=True,
            min_periods=1,
        ).mean()
    return smoothed_data


def load_ridi_step_length_recording(recording_folder):
    """Load RIDI pose, detected steps, and linear acceleration for step analysis."""
    recording_folder = Path(recording_folder).expanduser()
    file_specs = {
        "pose.txt": (["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"], 8),
        "linacce.txt": (["timestamp", "X", "Y", "Z"], 4),
    }
    loaded = {}

    for file_name, (columns, column_count) in file_specs.items():
        file_path = recording_folder / file_name
        if not file_path.is_file():
            return None, None, None, f"{file_name} was not found in {recording_folder}."
        try:
            data = pd.read_csv(
                file_path,
                sep=r"\s+",
                comment="#",
                header=None,
                names=columns,
                usecols=range(column_count),
            )
            for column in columns:
                data[column] = pd.to_numeric(data[column], errors="coerce")
            data = data.dropna().sort_values("timestamp").drop_duplicates("timestamp")
            if data.empty:
                return None, None, None, f"{file_name} contains no valid data."
            loaded[file_name] = data.reset_index(drop=True)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            return None, None, None, f"Could not read {file_name}: {error}"

    pose = loaded["pose.txt"]
    step_path = recording_folder / "step.txt"
    steps = pd.DataFrame(columns=["timestamp", "step"])
    if step_path.is_file():
        try:
            steps = pd.read_csv(
                step_path,
                sep=r"\s+",
                comment="#",
                header=None,
                names=["timestamp", "step"],
                usecols=[0, 1],
            )
            steps["timestamp"] = pd.to_numeric(steps["timestamp"], errors="coerce")
            steps["step"] = pd.to_numeric(steps["step"], errors="coerce")
            steps = steps.dropna().sort_values("step").reset_index(drop=True)
        except (OSError, ValueError, pd.errors.ParserError):
            steps = pd.DataFrame(columns=["timestamp", "step"])
    imu = loaded["linacce.txt"]
    pose["time"] = (pose["timestamp"] - pose["timestamp"].iloc[0]) / 1_000_000_000.0
    imu["time"] = (imu["timestamp"] - pose["timestamp"].iloc[0]) / 1_000_000_000.0
    return pose, steps, imu, None


def get_ridi_step_analysis_range(steps, pose, starting_step, ending_step):
    """Map selected step bounds to nearest pose timestamps for analysis filtering."""
    if steps.empty or pose.empty:
        raise ValueError("Both step.txt and pose.txt must contain valid samples.")

    step_values = steps["step"].astype(int).to_numpy()
    start_matches = np.flatnonzero(step_values == int(starting_step))
    end_matches = np.flatnonzero(step_values == int(ending_step))
    if len(start_matches) == 0 or len(end_matches) == 0:
        raise ValueError("The selected step is missing from step.txt.")

    first_pose_timestamp = float(pose["timestamp"].iloc[0])
    last_pose_timestamp = float(pose["timestamp"].iloc[-1])
    start_step_index = int(start_matches[0])
    end_step_index = int(end_matches[0])

    if start_step_index == 0:
        requested_start_timestamp = first_pose_timestamp
    else:
        requested_start_timestamp = float(steps["timestamp"].iloc[start_step_index - 1])

    if end_step_index == len(steps) - 1:
        requested_end_timestamp = last_pose_timestamp
    else:
        requested_end_timestamp = float(steps["timestamp"].iloc[end_step_index + 1])

    pose_timestamps = pose["timestamp"].to_numpy(dtype=np.float64)

    def nearest_pose_index(timestamp):
        insertion_index = int(np.searchsorted(pose_timestamps, timestamp, side="left"))
        candidates = [
            min(max(insertion_index - 1, 0), len(pose_timestamps) - 1),
            min(max(insertion_index, 0), len(pose_timestamps) - 1),
        ]
        return min(candidates, key=lambda index: abs(pose_timestamps[index] - timestamp))

    start_pose_index = nearest_pose_index(requested_start_timestamp)
    end_pose_index = nearest_pose_index(requested_end_timestamp)
    if end_pose_index < start_pose_index:
        raise ValueError("The ending step must be at or after the starting step.")

    return {
        "start_pose_index": start_pose_index,
        "end_pose_index": end_pose_index,
        "start_timestamp": float(pose_timestamps[start_pose_index]),
        "end_timestamp": float(pose_timestamps[end_pose_index]),
    }


def get_ridi_time_analysis_range(pose, starting_time, ending_time):
    """Map relative pose times to nearest pose samples for analysis filtering."""
    if pose.empty:
        raise ValueError("pose.txt must contain valid samples.")
    if starting_time < 0 or ending_time < starting_time:
        raise ValueError("The time range must start at or after zero and end after its start.")

    pose_timestamps = pose["timestamp"].to_numpy(dtype=np.float64)
    first_timestamp = float(pose_timestamps[0])
    requested_start = first_timestamp + float(starting_time) * 1_000_000_000.0
    requested_end = first_timestamp + float(ending_time) * 1_000_000_000.0
    requested_start = np.clip(requested_start, pose_timestamps[0], pose_timestamps[-1])
    requested_end = np.clip(requested_end, pose_timestamps[0], pose_timestamps[-1])

    def nearest_pose_index(timestamp):
        insertion_index = int(np.searchsorted(pose_timestamps, timestamp, side="left"))
        candidates = [
            min(max(insertion_index - 1, 0), len(pose_timestamps) - 1),
            min(max(insertion_index, 0), len(pose_timestamps) - 1),
        ]
        return min(candidates, key=lambda index: abs(pose_timestamps[index] - timestamp))

    start_pose_index = nearest_pose_index(requested_start)
    end_pose_index = nearest_pose_index(requested_end)
    if end_pose_index < start_pose_index:
        raise ValueError("Ending time must be at or after starting time.")

    return {
        "start_pose_index": start_pose_index,
        "end_pose_index": end_pose_index,
        "start_timestamp": float(pose_timestamps[start_pose_index]),
        "end_timestamp": float(pose_timestamps[end_pose_index]),
    }


def detect_ridi_steps_and_ranges(imu, start_timestamp, end_timestamp, parameters):
    """Detect positive-Y acceleration peaks and find their valley-to-peak ranges."""
    from scipy.signal import find_peaks

    analysis_imu = imu[
        (imu["timestamp"] >= start_timestamp)
        & (imu["timestamp"] <= end_timestamp)
    ].copy().reset_index(drop=True)
    if len(analysis_imu) < 3:
        return analysis_imu, pd.DataFrame(), "The selected analysis range has too few IMU samples."

    timestamps = analysis_imu["timestamp"].to_numpy(dtype=np.float64)
    time_seconds = analysis_imu["time"].to_numpy(dtype=np.float64)
    sample_intervals = np.diff(timestamps) / 1_000_000_000.0
    positive_intervals = sample_intervals[sample_intervals > 0]
    if len(positive_intervals) == 0:
        return analysis_imu, pd.DataFrame(), "Could not determine the IMU sampling interval."

    sample_interval = float(np.median(positive_intervals))
    sampling_rate = 1.0 / sample_interval
    vertical_acceleration = analysis_imu["Y"].to_numpy(dtype=np.float64)
    signal = pd.Series(vertical_acceleration)
    smoothed_acceleration = signal.rolling(
        window=max(1, int(parameters["smoothing_window"])),
        center=True,
        min_periods=1,
    ).mean()
    analysis_imu["vertical_acceleration"] = vertical_acceleration
    analysis_imu["vertical_acceleration_smooth"] = smoothed_acceleration.to_numpy()

    threshold = np.full(len(analysis_imu), float(parameters["min_peak_threshold"]))
    if parameters["adaptive_threshold"]:
        adaptive_window = max(3, int(parameters["adaptive_window_samples"]))
        smooth_series = pd.Series(analysis_imu["vertical_acceleration_smooth"])
        baseline = smooth_series.rolling(
            window=adaptive_window,
            center=True,
            min_periods=1,
        ).median()
        variation = smooth_series.rolling(
            window=adaptive_window,
            center=True,
            min_periods=1,
        ).std().fillna(0.0)
        adaptive_threshold = baseline + float(parameters["adaptive_threshold_factor"]) * variation
        threshold = np.maximum(threshold, adaptive_threshold.to_numpy())
    analysis_imu["peak_threshold"] = threshold

    standstill_window_samples = max(
        3,
        int(round(float(parameters["standstill_window_seconds"]) * sampling_rate)),
    )
    local_variation = signal.rolling(
        window=standstill_window_samples,
        center=True,
        min_periods=1,
    ).std().fillna(0.0).to_numpy()
    standstill_mask = local_variation < float(parameters["standstill_threshold"])

    min_distance_samples = max(
        1,
        int(np.ceil(float(parameters["min_step_interval_seconds"]) * sampling_rate)),
    )
    candidate_peaks, _ = find_peaks(
        analysis_imu["vertical_acceleration_smooth"].to_numpy(),
        distance=min_distance_samples,
        height=threshold,
        prominence=float(parameters["min_prominence"]),
    )
    detected_peaks = [peak for peak in candidate_peaks if not standstill_mask[peak]]

    step_ranges = []
    search_start = 0
    smoothed_values = analysis_imu["vertical_acceleration_smooth"].to_numpy()
    for step_number, peak_index in enumerate(detected_peaks, start=1):
        search_values = smoothed_values[search_start:peak_index]
        valley_index = None
        valley_threshold = (
            float(smoothed_values[peak_index])
            * float(parameters.get("minimum_valley_threshold_multiplier", -0.4))
        )
        if len(search_values) > 0:
            valley_candidates, _ = find_peaks(-search_values)
            if len(valley_candidates) < 2:
                valley_candidates = np.argsort(search_values)[: min(2, len(search_values))]
            else:
                valley_candidates = valley_candidates[
                    np.argsort(search_values[valley_candidates])[:2]
                ]

            valley_indices = search_start + valley_candidates
            valid_valleys = valley_indices[
                smoothed_values[valley_indices] <= valley_threshold
            ]
            if len(valid_valleys) > 0:
                valley_index = int(valid_valleys[np.argmin(peak_index - valid_valleys)])

        step_ranges.append(
            {
                "step": step_number,
                "range_valid": valley_index is not None,
                "start_index": np.nan if valley_index is None else valley_index,
                "end_index": int(peak_index),
                "start_timestamp": np.nan if valley_index is None else float(timestamps[valley_index]),
                "end_timestamp": float(timestamps[peak_index]),
                "start_time": np.nan if valley_index is None else float(time_seconds[valley_index]),
                "end_time": float(time_seconds[peak_index]),
                "peak_time": float(time_seconds[peak_index]),
                "peak_value": float(smoothed_values[peak_index]),
                "valley_threshold": valley_threshold,
            }
        )
        search_start = peak_index + 1

    step_range_columns = [
        "step",
        "range_valid",
        "start_index",
        "end_index",
        "start_timestamp",
        "end_timestamp",
        "start_time",
        "end_time",
        "peak_time",
        "peak_value",
        "valley_threshold",
    ]
    return analysis_imu, pd.DataFrame(step_ranges, columns=step_range_columns), None


def estimate_ridi_step_length(step_range, imu_signal, method, k1, k2=None):
    """Estimate step length using Weinberg, Kim, or Alvarez signal features."""
    if not bool(step_range.get("range_valid", True)):
        return np.nan
    start_index = int(step_range["start_index"])
    end_index = int(step_range["end_index"])
    acceleration = imu_signal["vertical_acceleration_smooth"].iloc[
        start_index : end_index + 1
    ].to_numpy(dtype=np.float64)
    if len(acceleration) == 0:
        return np.nan

    if method == "Weinberg":
        feature = max(float(np.max(acceleration) - np.min(acceleration)), 0.0) ** 0.25
        return float(k1 * feature)
    if method == "Kim":
        feature = float(np.mean(np.abs(acceleration))) ** (1.0 / 3.0)
        return float(k1 * feature)
    if method == "Alvarez":
        duration = float(step_range["end_time"] - step_range["start_time"])
        if duration <= 0:
            return np.nan
        return float(k1 / duration + k2)
    raise ValueError(f"Unsupported step length method: {method}")


def get_ridi_ground_truth_distance(pose, start_timestamp, end_timestamp):
    """Sum XY ground-truth displacement between nearest pose samples to two times."""
    timestamps = pose["timestamp"].to_numpy(dtype=np.float64)
    if len(timestamps) == 0:
        return np.nan

    def nearest_pose_index(timestamp):
        insertion_index = int(np.searchsorted(timestamps, timestamp, side="left"))
        candidates = [
            min(max(insertion_index - 1, 0), len(timestamps) - 1),
            min(max(insertion_index, 0), len(timestamps) - 1),
        ]
        return min(candidates, key=lambda index: abs(timestamps[index] - timestamp))

    start_index = nearest_pose_index(start_timestamp)
    end_index = nearest_pose_index(end_timestamp)
    if end_index <= start_index:
        return 0.0
    positions = pose[["x", "y"]].to_numpy(dtype=np.float64)[start_index : end_index + 1]
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())


def get_ridi_ground_truth_step_distance(
    pose,
    steps,
    detected_step_timestamp,
    start_timestamp_override=None,
):
    """Measure XY distance from the preceding GT step event to the detected step time."""
    if start_timestamp_override is not None:
        start_timestamp = float(start_timestamp_override)
    elif steps.empty:
        return np.nan
    else:
        step_timestamps = steps["timestamp"].to_numpy(dtype=np.float64)
        matched_step_index = int(np.argmin(np.abs(step_timestamps - detected_step_timestamp)))
        start_timestamp = (
            float(pose["timestamp"].iloc[0])
            if matched_step_index == 0
            else float(step_timestamps[matched_step_index - 1])
        )
    return get_ridi_ground_truth_distance(
        pose,
        start_timestamp,
        detected_step_timestamp,
    )


def get_ridi_step_time_range(steps, starting_step, ending_step, sensor_timestamps):
    """Return inclusive timestamp bounds for a selected RIDI step range."""
    if not sensor_timestamps:
        return None, None

    first_timestamp = min(sensor_timestamps)
    last_timestamp = max(sensor_timestamps)
    if steps.empty:
        return first_timestamp, last_timestamp

    first_number = int(steps["step"].iloc[0])
    last_number = int(steps["step"].iloc[-1])

    start_time = first_timestamp
    if starting_step > first_number:
        previous = steps.loc[steps["step"] == starting_step - 1, "timestamp"]
        if not previous.empty:
            start_time = float(previous.iloc[0])

    end_time = last_timestamp
    if ending_step < last_number:
        following = steps.loc[steps["step"] == ending_step + 1, "timestamp"]
        if not following.empty:
            end_time = float(following.iloc[0])

    return start_time, end_time


def load_ridi_orientation(recording_folder):
    """Load normalized xyzw phone orientation quaternions from a RIDI recording."""
    recording_folder = Path(recording_folder).expanduser()
    orientation_path = recording_folder / "orientation.txt"
    if not orientation_path.is_file():
        return pd.DataFrame(), f"orientation.txt was not found in {recording_folder}."

    try:
        data = pd.read_csv(
            orientation_path,
            sep=r"\s+",
            comment="#",
            header=None,
            names=["timestamp", "x", "y", "z", "w"],
            usecols=[0, 1, 2, 3, 4],
        )
        for column in ("timestamp", "x", "y", "z", "w"):
            data[column] = pd.to_numeric(data[column], errors="coerce")
        data = data.dropna().sort_values("timestamp").drop_duplicates("timestamp")
        if data.empty:
            return pd.DataFrame(), "orientation.txt contains no valid quaternion samples."

        quaternion_values = data[["x", "y", "z", "w"]].to_numpy(dtype=np.float64)
        quaternion_norms = np.linalg.norm(quaternion_values, axis=1)
        valid_quaternions = quaternion_norms > 0
        data = data.loc[valid_quaternions].copy()
        quaternion_norms = quaternion_norms[valid_quaternions]
        if data.empty:
            return pd.DataFrame(), "orientation.txt contains no non-zero quaternions."

        data[["x", "y", "z", "w"]] = (
            data[["x", "y", "z", "w"]].to_numpy(dtype=np.float64)
            / quaternion_norms[:, None]
        )
        data["time"] = (data["timestamp"] - data["timestamp"].iloc[0]) / 1_000_000_000.0
        return data.reset_index(drop=True), None
    except (OSError, ValueError, pd.errors.ParserError) as error:
        return pd.DataFrame(), f"Could not read orientation.txt: {error}"


def load_ridi_pose_with_orientation(recording_folder):
    """Load pose positions and align phone orientations to the first pose frame."""
    recording_folder = Path(recording_folder).expanduser()
    pose_path = recording_folder / "pose.txt"
    if not pose_path.is_file():
        return pd.DataFrame(), f"pose.txt was not found in {recording_folder}."

    try:
        pose = pd.read_csv(
            pose_path,
            sep=r"\s+",
            comment="#",
            header=None,
            names=["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"],
            usecols=range(8),
        )
        for column in pose.columns:
            pose[column] = pd.to_numeric(pose[column], errors="coerce")
        pose = pose.dropna().sort_values("timestamp").drop_duplicates("timestamp")
        if pose.empty:
            return pd.DataFrame(), "pose.txt contains no valid pose samples."

        orientation, orientation_error = load_ridi_orientation(recording_folder)
        if orientation_error:
            return pd.DataFrame(), orientation_error

        pose_quaternions = pose[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
        pose_norms = np.linalg.norm(pose_quaternions, axis=1)
        valid_pose_quaternions = pose_norms > 0
        pose = pose.loc[valid_pose_quaternions].reset_index(drop=True)
        pose_quaternions = pose_quaternions[valid_pose_quaternions] / pose_norms[
            valid_pose_quaternions, None
        ]
        if pose.empty:
            return pd.DataFrame(), "pose.txt contains no non-zero pose quaternions."

        orientation_times = orientation["timestamp"].to_numpy(dtype=np.float64)
        pose_times = pose["timestamp"].to_numpy(dtype=np.float64)
        right_indices = np.searchsorted(orientation_times, pose_times, side="left")
        right_indices = np.clip(right_indices, 0, len(orientation_times) - 1)
        left_indices = np.maximum(right_indices - 1, 0)
        left_differences = np.abs(pose_times - orientation_times[left_indices])
        right_differences = np.abs(pose_times - orientation_times[right_indices])
        nearest_indices = np.where(
            left_differences <= right_differences,
            left_indices,
            right_indices,
        )

        orientation_quaternions = orientation[
            ["x", "y", "z", "w"]
        ].to_numpy(dtype=np.float64)[nearest_indices]
        initial_orientation = orientation_quaternions[0]
        initial_pose = pose_quaternions[0]

        # Compose q_pose_initial * inverse(q_orientation_initial) as a fixed frame alignment.
        inverse_initial_orientation = np.array(
            [
                -initial_orientation[0],
                -initial_orientation[1],
                -initial_orientation[2],
                initial_orientation[3],
            ]
        )
        alignment_vector = (
            initial_pose[3] * inverse_initial_orientation[:3]
            + inverse_initial_orientation[3] * initial_pose[:3]
            + np.cross(initial_pose[:3], inverse_initial_orientation[:3])
        )
        alignment_scalar = (
            initial_pose[3] * inverse_initial_orientation[3]
            - np.dot(initial_pose[:3], inverse_initial_orientation[:3])
        )
        alignment = np.append(alignment_vector, alignment_scalar)

        aligned_vector = (
            alignment[3] * orientation_quaternions[:, :3]
            + orientation_quaternions[:, 3, None] * alignment[:3]
            + np.cross(alignment[:3], orientation_quaternions[:, :3])
        )
        aligned_scalar = (
            alignment[3] * orientation_quaternions[:, 3]
            - np.sum(alignment[:3] * orientation_quaternions[:, :3], axis=1)
        )
        aligned_quaternions = np.column_stack((aligned_vector, aligned_scalar))
        aligned_norms = np.linalg.norm(aligned_quaternions, axis=1)
        aligned_quaternions = aligned_quaternions / aligned_norms[:, None]

        # Rotate device -Z into the pose/world frame for the direction arrow.
        device_forward = np.array([0.0, 0.0, -1.0])
        quaternion_vectors = aligned_quaternions[:, :3]
        first_cross = np.cross(quaternion_vectors, device_forward)
        forward_vectors = device_forward + 2 * (
            aligned_quaternions[:, 3, None] * first_cross
            + np.cross(quaternion_vectors, first_cross)
        )
        horizontal_forward = forward_vectors[:, :2]
        horizontal_norms = np.linalg.norm(horizontal_forward, axis=1)
        valid_headings = horizontal_norms > 1e-8
        horizontal_forward[valid_headings] /= horizontal_norms[valid_headings, None]
        horizontal_forward[~valid_headings] = np.nan

        positions = pose[["x", "y"]].to_numpy(dtype=np.float64)
        relative_positions = positions - positions[0]
        result = pd.DataFrame(
            {
                "timestamp": pose_times,
                "time": (pose_times - pose_times[0]) / 1_000_000_000.0,
                "x": relative_positions[:, 0],
                "y": relative_positions[:, 1],
                "forward_x": horizontal_forward[:, 0],
                "forward_y": horizontal_forward[:, 1],
            }
        )
        return result, None
    except (OSError, ValueError, pd.errors.ParserError) as error:
        return pd.DataFrame(), f"Could not read pose/orientation data: {error}"


def load_ridi_trajectories(dataset_folder, category_filter="All", folder_filter=None):
    """Load RIDI ground-truth XY trajectories and their traveled distances."""
    dataset_folder = Path(dataset_folder).expanduser()
    if not dataset_folder.is_dir():
        return [], [f"Dataset folder does not exist: {dataset_folder}"]

    trajectories = []
    errors = []

    recording_folders = sorted(
        (folder for folder in dataset_folder.iterdir() if folder.is_dir()),
        key=lambda folder: folder.name.lower(),
    )

    for recording_folder in recording_folders:
        if folder_filter is not None and recording_folder.name != folder_filter:
            continue

        folder_categories = _ridi_folder_categories(recording_folder.name)
        if category_filter != "All" and category_filter.lower() not in folder_categories:
            continue

        preferred_csv = recording_folder / "processed" / "data.csv"
        if preferred_csv.is_file():
            data_path = preferred_csv
        else:
            candidates = sorted(recording_folder.rglob("data.csv"))
            if not candidates:
                errors.append(f"{recording_folder.name}: processed/data.csv was not found.")
                continue
            data_path = candidates[0]

        try:
            data = pd.read_csv(data_path)
            required_columns = {"pos_x", "pos_y"}
            missing_columns = required_columns.difference(data.columns)
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                errors.append(f"{recording_folder.name}: missing columns {missing}.")
                continue

            positions = data[["pos_x", "pos_y"]].apply(
                pd.to_numeric,
                errors="coerce",
            ).dropna().to_numpy(dtype=np.float64)
            if len(positions) < 2:
                errors.append(f"{recording_folder.name}: fewer than two valid positions.")
                continue

            relative_positions = positions - positions[0]
            step_distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            trajectories.append(
                {
                    "folder_name": recording_folder.name,
                    "positions": relative_positions,
                    "total_distance_m": float(np.sum(step_distances)),
                }
            )
        except Exception as error:
            errors.append(f"{recording_folder.name}: could not read trajectory ({error}).")

    return trajectories, errors
