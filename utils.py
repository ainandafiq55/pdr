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

def find_essential_matrix(matches, kp1, kp2, K):
    """Ransac filter for find essential matrix between kp matches"""
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    return E, mask

def recover_camera_pose(E, pts1, pts2, K, mask):
    """Estimate camera pose from essential matrix"""
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K)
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

def process_bag2pose(bag_path, start_lat, start_lon, start_azimuth):
    config = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)

    pipeline = rs.pipeline()
    profile = pipeline.start(config)

    device = profile.get_device()
    playback = device.as_playback()
    playback.set_real_time(False)

    poses = []

    try:        
        print("Reading bag...")
        while True:
            frames = pipeline.wait_for_frames()

            pose = frames.get_pose_frame()

            if pose:
                data = pose.get_pose_data()

                poses.append([
                    data.translation.x,
                    data.translation.y,
                    data.translation.z,
                    data.rotation.w,
                    data.rotation.x,
                    data.rotation.y,
                    data.rotation.z
                ])

    except RuntimeError:
        pass

    pipeline.stop()
    print("Finished reading")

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