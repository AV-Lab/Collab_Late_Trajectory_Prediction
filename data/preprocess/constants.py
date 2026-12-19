class Constants:
    # Shared preprocessing parameters
    OCCLUSION_RAYS_K = 31
    OCCLUSION_EPS = 1e-2
    OCCLUSION_VERTICAL_CHECK = True
    YAW_IN_DEGREES = False
    KEEP_RADIUS_M = 50.0
    MIN_LIDAR_POINTS = {
        "vehicle": 10,
        "pedestrian": 5,
        "cyclist": 5,
        "motorcyclist": 5,
    }

    # Association and evaluation defaults
    MATCHING_DISTANCE_M = 0.2
    EVALUATION_IOU_THRESHOLD = 0.7

    # DeepAccident
    DEEPACCIDENT_CAMERA_SENSORS = [
        "Camera_FrontLeft",
        "Camera_Front",
        "Camera_FrontRight",
        "Camera_BackLeft",
        "Camera_Back",
        "Camera_BackRight",
    ]
    DEEPACCIDENT_LIDAR_SENSOR = "lidar01"
    DEEPACCIDENT_AGENTS = [
        "ego_vehicle",
        "ego_vehicle_behind",
        "other_vehicle",
        "other_vehicle_behind",
    ]
    DEEPACCIDENT_FPS = 10
    DEEPACCIDENT_STEP = 1.0 / DEEPACCIDENT_FPS

    # OPV2V
    OPV2V_FPS = 10
    OPV2V_STEP = 1.0 / OPV2V_FPS

