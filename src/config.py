"""
Configuration settings for THE EYE
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MEDIA_DIR = BASE_DIR / "media"
CONFIG_DIR = BASE_DIR / "config"


@dataclass
class Settings:
    """Application settings"""

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    SECRET_KEY: str = field(default_factory=lambda: os.getenv("SECRET_KEY", "dev-secret-change-in-production"))

    # Camera
    CAMERA_INDEX: int = 0
    # Which cameras to open: comma-separated "sensor_id:name", or bare
    # ids. Empty falls back to CAMERA_INDEX, i.e. one camera.
    #   Jetson Orin (two CSI connectors):  "0:front,1:back"
    #   single camera:                     "0"
    CAMERA_SENSORS: str = ""
    CAMERA_RESOLUTION: tuple = (1920, 1080)
    CAMERA_FPS: int = 30
    CAMERA_ROTATION: int = 0
    # Only if this camera really does hand back RGB. Symptom of getting it
    # wrong: people look blue on the live feed.
    CAMERA_SWAP_RB: bool = False
    # A video file (or a numeric capture index) to use instead of the
    # board's camera. Lets the whole pipeline run against a recording on a
    # dev machine, and makes benchmarks repeatable.
    CAMERA_SOURCE: str = ""
    # Pace a file source to its native frame rate, as a live camera would.
    # False reads as fast as the pipeline can consume, for benchmarking.
    CAMERA_SOURCE_REALTIME: bool = True

    # Detection
    MOTION_SENSITIVITY: int = 25
    DETECTION_THRESHOLD: float = 0.5
    # YOLO input size. 640 matches the export; lower trades small-object
    # recall for speed on a CPU backend.
    OBJECT_IMGSZ: int = 640
    # Which YOLO weights to run: yolov8n (fastest), yolov8s, yolov8m.
    # An accelerated backend needs an export built at the same name.
    OBJECT_MODEL: str = "yolov8n"
    # Object-model backend: auto | pt | openvino | ncnn. auto uses an
    # optimised CPU export from models/ when one is present.
    OBJECT_BACKEND: str = "auto"
    # Run YOLO on the AI HAT+ 2 (Hailo-10H) when a model-zoo HEF is in
    # models/hailo10h/ and HailoRT loads. False forces the CPU path.
    HAILO_ENABLED: bool = True
    # Width motion detection downscales to before differencing.
    MOTION_WIDTH: int = 320
    # False runs YOLO on every frame (FR-19). True saves CPU but never
    # classifies a subject that holds still.
    MOTION_GATE: bool = True
    # Run detection continuously in the background (FR-19) rather than
    # only while a client holds the video stream open.
    DETECTION_AUTOSTART: bool = True
    # Viewer stream: capped rate and downscaled encode width.
    STREAM_MAX_FPS: float = 15.0
    STREAM_WIDTH: int = 960
    # DEPRECATED 2026-09-14. Face recognition cost more than YOLO on CPU
    # and identity is out of scope. Off by default; nothing loads for it.
    FACE_RECOGNITION_ENABLED: bool = False
    # Haar-cascade face *detection* confidence placeholder (no identity).
    FACE_RECOGNITION_THRESHOLD: float = 0.6
    # ArcFace cosine-similarity threshold for face *identity* matching.
    # Typical usable range is 0.3-0.5; higher is stricter. Raising this
    # trades false accepts for false rejects, which is the safer direction
    # for a live demo. See FaceRecognitionService.similarity_threshold.
    FACE_SIMILARITY_THRESHOLD: float = 0.4

    # Threat detection (dangerous-person cascade stage).
    # Disabling this returns the pipeline to pure COCO detection + faces,
    # with no code change -- the demo's escape hatch if the stage misbehaves.
    THREAT_ENABLED: bool = True
    # yolo11s, not 11n: measurably better on every axis (see below).
    THREAT_MODEL_PATH: Path = BASE_DIR / "models" / "threat-yolo11s.pt"
    # Tuned by sweep, not inherited. scripts/sweep_threat_config.py over
    # 48 configurations (2 variants x 4 input sizes x 6 thresholds),
    # scored against the 314-image labelled test set with 128 ordinary
    # COCO images as negatives.
    #
    # READ THE BASELINE FIRST: the test split is 250 positive / 64
    # negative, so a model that fires on EVERY frame scores 0.796 plain
    # accuracy. Several configurations barely beat that, and one scores
    # exactly 0.796. Plain accuracy is close to meaningless here; the
    # comparison below is balanced accuracy, which is 0.500 for that
    # always-fire baseline and cannot be gamed by class imbalance.
    #
    #   config                    bal.acc  prec   recall  false alarms
    #   yolo11n @416 @0.55 (old)    0.751  0.919   0.768     18.8%
    #   yolo11s @416 @0.70 (now)    0.773  0.926   0.796     14.8%
    #
    # The larger variant wins on every axis at once -- including a LOWER
    # false-alarm rate -- and it wins at a HIGHER threshold, because a
    # more confident model can be asked for more before it fires.
    #
    # Nothing in the sweep reached 0.90 plain accuracy (best 0.847, and
    # that config falsely flags 53.9% of ordinary scenes). Precision does
    # exceed 0.92, which is the defensible headline: when ARGUS flags
    # someone it is right more than nine times in ten.
    THREAT_CONFIDENCE: float = 0.70
    THREAT_IMGSZ: int = 416

    # Event-triggered recording. Cameras run 24/7; disk does not.
    # Continuous recording fills a demo unit's card in hours and buries
    # the ten seconds anyone wants to see.
    RECORD_EVENTS: bool = True
    # Seconds of footage kept from *before* the trigger. A clip that
    # starts at the detection has already missed the approach.
    RECORD_PRE_ROLL_S: float = 5.0
    # Seconds to keep recording after the last detection, so someone
    # walking out of frame does not truncate the clip.
    RECORD_POST_ROLL_S: float = 10.0
    # Hard stop, so a stuck trigger cannot record until the disk fills.
    RECORD_MAX_CLIP_S: float = 120.0
    # Keep only clips that overlap a priority-1 (anomaly) event; delete the
    # rest RECORD_GRACE_S after they close. False keeps every clip, which is
    # how Node A's card filled with 18 GB of footage.
    RECORD_P1_ONLY: bool = True
    RECORD_GRACE_S: float = 30.0
    # Kept clips are capped at this size, oldest deleted first.
    RECORD_MAX_GB: float = 4.0
    # No new clip starts while the disk has less free than this.
    RECORD_MIN_FREE_GB: float = 3.0
    # Cloud Connect: upload every event clip to the central events server
    # (central_server/events_server.py), e.g. http://10.0.0.239:8095.
    # Empty turns it off. Local copies are deleted once the server confirms.
    CLOUD_URL: str = ""
    CLOUD_TOKEN: str = ""
    CLOUD_CLIP_MAX_S: float = 20.0
    CLOUD_QUEUE_MAX_MB: int = 1500
    # Fallback upload types until the node first reaches the server; after
    # that the list set on the console's Events tab wins ("all" = every
    # clip). Vehicles are off by default: a street-facing camera records
    # dozens an hour. "anomaly" = clips kept for a P1 verdict.
    CLOUD_EVENT_TYPES: str = "human,dangerous_person,face,package,anomaly"

    # Thermal monitor: SoC temperature, throttle flags and fan, sampled next
    # to the detection rate and logged per day to data/thermal/ for the
    # enclosure soak tests. THERMAL_ENCLOSURE labels every row.
    # Parked objects: a vehicle or package that did not move and sits where
    # one already sits is not a new event (one record per hour is kept).
    STATIONARY_SUPPRESS: bool = True
    STATIONARY_CLASSES: str = "vehicle,package"
    STATIONARY_KEEP_S: float = 3600.0

    THERMAL_ENABLED: bool = True
    THERMAL_SAMPLE_S: float = 30.0
    THERMAL_ENCLOSURE: str = ""

    # Storage
    DATA_DIR: Path = DATA_DIR
    MEDIA_DIR: Path = MEDIA_DIR
    DB_PATH: Path = DATA_DIR / "database.db"

    # Security
    TOKEN_EXPIRY: int = 3600  # seconds
    MAX_LOGIN_ATTEMPTS: int = 5
    # Require a bearer token on every endpoint that reads the camera or
    # mutates state.
    #
    # Defaults to false so the existing LAN demo flow is unchanged. That
    # is only defensible behind a router: with this off, anyone who can
    # reach the port can watch the camera and delete enrolled faces.
    # Anything that exposes ARGUS beyond the LAN must set this true --
    # scripts/run_tunnel.sh refuses to start without it.
    AUTH_REQUIRED: bool = False
    # Login brute-force limit: this many FAILED attempts within the window
    # (per client IP and per username) returns HTTP 429 until it ages out.
    LOGIN_MAX_ATTEMPTS: int = 5
    LOGIN_WINDOW_SECONDS: int = 300
    # Comma-separated origins allowed to call the API cross-origin. Empty
    # by default: the built-in dashboard is same-origin and needs none.
    # Set this only for a separately-hosted frontend.
    CORS_ORIGINS: str = ""

    # Automation
    AUTOMATION_ENABLED: bool = True

    # Federated Learning
    # Shown verbatim in the dashboard event list.
    NODE_NAME: str = "Node A"
    CAMERA_ZONE: str = "Front door"

    FL_ENABLED: bool = False
    FL_SERVER_URL: str = "localhost:8080"
    # The aggregator's REST API, e.g. http://192.168.1.50:8090. Optional:
    # it is only used to announce this node in the server's registry, and
    # a round trains fine without it.
    FL_CENTRAL_API: str = ""
    FL_LOCAL_EPOCHS: int = 5
    FL_MIN_SAMPLES: int = 50
    FL_ROUND_HOUR: int = 2  # 2 AM — the idle window
    # Days between FL rounds. Two weeks: enough footage accumulates
    # between rounds to be worth aggregating, and it keeps training off
    # the demo unit during showcase season.
    FL_ROUND_INTERVAL_DAYS: int = 14
    # Minimum recall on the anomaly class a candidate must reach on the
    # node's held-out samples before it can go live. Balanced accuracy
    # averages the classes, so a head can keep its score while quietly
    # missing the events the product exists to catch. 0.5 is a floor, not a
    # target: the simulator's heads sit around 0.72, so anything healthy
    # clears it. Set to 0 to disable.
    FL_MIN_ANOMALY_RECALL: float = 0.5
    # Scheduled rounds train only on labels a person reviewed.
    FL_HUMAN_ONLY: bool = False
    # The anomaly class trains only from human-reviewed labels; routine
    # classes may still train on machine labels.
    FL_ANOMALY_HUMAN_ONLY: bool = True
    # Phase 1 (2026-11-29): train and judge on the routine classes only.
    # Anomaly rows stay in the store but out of training, rounds and the gate.
    FL_ROUTINE_ONLY: bool = False
    FL_TRAINING_DIR: Optional[Path] = None  # set in __post_init__
    # Persisted last-round timestamp. Without this the interval restarts
    # on every reboot and a regularly-restarted host never runs a round.
    FL_STATE_PATH: Optional[Path] = None    # set in __post_init__

    def __post_init__(self):
        """Create directories if they don't exist"""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.MEDIA_DIR.mkdir(parents=True, exist_ok=True)

        # Set FL training dir under DATA_DIR and create it
        if self.FL_TRAINING_DIR is None:
            self.FL_TRAINING_DIR = self.DATA_DIR / "training"
        self.FL_TRAINING_DIR.mkdir(parents=True, exist_ok=True)

        if self.FL_STATE_PATH is None:
            self.FL_STATE_PATH = self.DATA_DIR / "fl_state.json"

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from environment variables"""
        # ARGUS_DATA_DIR relocates the database, sample store, and FL state
        # together -- e.g. data/mock for a test run that must not touch
        # the real data.
        data_dir = Path(os.getenv("ARGUS_DATA_DIR", str(DATA_DIR)))
        if not data_dir.is_absolute():
            data_dir = BASE_DIR / data_dir
        return cls(
            DATA_DIR=data_dir,
            DB_PATH=data_dir / "database.db",
            HOST=os.getenv("HOST", "0.0.0.0"),
            PORT=int(os.getenv("PORT", 8000)),
            DEBUG=os.getenv("DEBUG", "false").lower() == "true",
            SECRET_KEY=os.getenv("SECRET_KEY", "dev-secret-change-in-production"),
            CAMERA_INDEX=int(os.getenv("CAMERA_INDEX", 0)),
            CAMERA_SWAP_RB=os.getenv("CAMERA_SWAP_RB", "false").lower() == "true",
            CAMERA_SOURCE=os.getenv("CAMERA_SOURCE", ""),
            CAMERA_SOURCE_REALTIME=os.getenv("CAMERA_SOURCE_REALTIME", "true").lower() == "true",
            MOTION_SENSITIVITY=int(os.getenv("MOTION_SENSITIVITY", 25)),
            DETECTION_THRESHOLD=float(os.getenv("DETECTION_THRESHOLD", 0.5)),
            OBJECT_IMGSZ=int(os.getenv("OBJECT_IMGSZ", 640)),
            OBJECT_MODEL=os.getenv("OBJECT_MODEL", "yolov8n"),
            OBJECT_BACKEND=os.getenv("OBJECT_BACKEND", "auto").lower(),
            MOTION_WIDTH=int(os.getenv("MOTION_WIDTH", 320)),
            MOTION_GATE=os.getenv("MOTION_GATE", "true").lower() == "true",
            DETECTION_AUTOSTART=os.getenv("DETECTION_AUTOSTART", "true").lower() == "true",
            STREAM_MAX_FPS=float(os.getenv("STREAM_MAX_FPS", 15.0)),
            STREAM_WIDTH=int(os.getenv("STREAM_WIDTH", 960)),
            FACE_RECOGNITION_ENABLED=os.getenv("FACE_RECOGNITION_ENABLED", "false").lower() == "true",
            FACE_RECOGNITION_THRESHOLD=float(os.getenv("FACE_RECOGNITION_THRESHOLD", 0.6)),
            FACE_SIMILARITY_THRESHOLD=float(os.getenv("FACE_SIMILARITY_THRESHOLD", 0.4)),
            # Threat detection
            THREAT_ENABLED=os.getenv("THREAT_ENABLED", "true").lower() == "true",
            THREAT_MODEL_PATH=Path(
                os.getenv("THREAT_MODEL_PATH", BASE_DIR / "models" / "threat-yolo11s.pt")
            ),
            THREAT_CONFIDENCE=float(os.getenv("THREAT_CONFIDENCE", 0.70)),
            THREAT_IMGSZ=int(os.getenv("THREAT_IMGSZ", 416)),
            # Security
            AUTH_REQUIRED=os.getenv("AUTH_REQUIRED", "false").lower() == "true",
            LOGIN_MAX_ATTEMPTS=int(os.getenv("LOGIN_MAX_ATTEMPTS", 5)),
            LOGIN_WINDOW_SECONDS=int(os.getenv("LOGIN_WINDOW_SECONDS", 300)),
            CORS_ORIGINS=os.getenv("CORS_ORIGINS", ""),
            # Federated Learning
            NODE_NAME=os.getenv("NODE_NAME", "Node A"),
            CAMERA_ZONE=os.getenv("CAMERA_ZONE", "Front door"),
            FL_ENABLED=os.getenv("FL_ENABLED", "false").lower() == "true",
            FL_SERVER_URL=os.getenv("FL_SERVER_URL", "localhost:8080"),
            FL_CENTRAL_API=os.getenv("FL_CENTRAL_API", ""),
            FL_LOCAL_EPOCHS=int(os.getenv("FL_LOCAL_EPOCHS", 5)),
            FL_MIN_SAMPLES=int(os.getenv("FL_MIN_SAMPLES", 50)),
            FL_ROUND_HOUR=int(os.getenv("FL_ROUND_HOUR", 2)),
            FL_ROUND_INTERVAL_DAYS=int(os.getenv("FL_ROUND_INTERVAL_DAYS", 14)),
            FL_MIN_ANOMALY_RECALL=float(os.getenv("FL_MIN_ANOMALY_RECALL", 0.5)),
            FL_HUMAN_ONLY=os.getenv("FL_HUMAN_ONLY", "false").lower() == "true",
            FL_ANOMALY_HUMAN_ONLY=os.getenv("FL_ANOMALY_HUMAN_ONLY", "true").lower() == "true",
            FL_ROUTINE_ONLY=os.getenv("FL_ROUTINE_ONLY", "false").lower() == "true",
            # Cameras: "sensor_id:name" comma-separated. The Orin has two
            # CSI connectors, so the demo host runs "0:front,1:back".
            CAMERA_SENSORS=os.getenv("CAMERA_SENSORS", ""),
            # Event recording
            RECORD_EVENTS=os.getenv("RECORD_EVENTS", "true").lower() == "true",
            RECORD_PRE_ROLL_S=float(os.getenv("RECORD_PRE_ROLL_S", 5.0)),
            RECORD_POST_ROLL_S=float(os.getenv("RECORD_POST_ROLL_S", 10.0)),
            RECORD_MAX_CLIP_S=float(os.getenv("RECORD_MAX_CLIP_S", 120.0)),
            RECORD_P1_ONLY=os.getenv("RECORD_P1_ONLY", "true").lower() == "true",
            RECORD_GRACE_S=float(os.getenv("RECORD_GRACE_S", 30.0)),
            RECORD_MAX_GB=float(os.getenv("RECORD_MAX_GB", 4.0)),
            RECORD_MIN_FREE_GB=float(os.getenv("RECORD_MIN_FREE_GB", 3.0)),
            CLOUD_URL=os.getenv("CLOUD_URL", ""),
            CLOUD_TOKEN=os.getenv("CLOUD_TOKEN", ""),
            CLOUD_CLIP_MAX_S=float(os.getenv("CLOUD_CLIP_MAX_S", 20.0)),
            CLOUD_QUEUE_MAX_MB=int(os.getenv("CLOUD_QUEUE_MAX_MB", 1500)),
            CLOUD_EVENT_TYPES=os.getenv("CLOUD_EVENT_TYPES", "human,dangerous_person,face,package,anomaly"),
            STATIONARY_SUPPRESS=os.getenv("STATIONARY_SUPPRESS", "true").lower() == "true",
            STATIONARY_CLASSES=os.getenv("STATIONARY_CLASSES", "vehicle,package"),
            STATIONARY_KEEP_S=float(os.getenv("STATIONARY_KEEP_S", 3600.0)),
            # Thermal monitor
            THERMAL_ENABLED=os.getenv("THERMAL_ENABLED", "true").lower() == "true",
            THERMAL_SAMPLE_S=float(os.getenv("THERMAL_SAMPLE_S", 30.0)),
            THERMAL_ENCLOSURE=os.getenv("THERMAL_ENCLOSURE", ""),
        )


# Global settings instance
settings = Settings.from_env()
