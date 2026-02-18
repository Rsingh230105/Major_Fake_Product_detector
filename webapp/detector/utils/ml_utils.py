from typing import Dict, List, Union
import numpy as np
import tensorflow as tf
import cv2
import logging
from pathlib import Path
from datetime import datetime
import json
import importlib.util
from threading import Lock

logger = logging.getLogger(__name__)


# ==========================================================
# ML PREDICTOR
# ==========================================================

class MLPredictor:
    """
    Production ML Predictor aligned EXACTLY with training pipeline
    """

    def __init__(self):
        self.model = None
        self.is_available = False
        self.load_error = None
        self.target_size = (224, 224)
        self.model_path = Path(__file__).parent.parent.parent.parent / "models" / "mobilenet_v2_food_production.keras"
        self.metadata_path = self.model_path.parent / "metadata.json"
        self.threshold = 0.5
        self.real_class_index = 1
        self._load_threshold_from_pipeline_config()
        self._load_metadata()
        self._load_model()

    # ------------------------------------------------------

    def _load_threshold_from_pipeline_config(self):
        """Load unified threshold from model_pipeline/config.py."""
        try:
            config_path = Path(__file__).parent.parent.parent.parent / "model_pipeline" / "config.py"
            spec = importlib.util.spec_from_file_location("model_pipeline_config", config_path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.threshold = float(getattr(module, "MODEL_THRESHOLD", self.threshold))
        except Exception:
            logger.warning("Using default threshold=0.5 (config load failed)")

    def _load_metadata(self):
        """Load metadata for safe label-index mapping."""
        try:
            if not self.metadata_path.exists():
                return
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            real_idx = metadata.get("real_class_index")
            if isinstance(real_idx, int):
                self.real_class_index = real_idx
            self.threshold = float(metadata.get("model_threshold", self.threshold))
        except Exception as e:
            logger.warning(f"Metadata load failed; using defaults. Error: {e}")

    # ------------------------------------------------------

    def _load_model(self):
        try:
            if self.model is None:
                if not self.model_path.exists():
                    raise FileNotFoundError(f"Model not found at {self.model_path}")

                self.model = tf.keras.models.load_model(str(self.model_path))
                logger.info("ML model loaded successfully")
                self._warmup_model()
                self.is_available = True
                self.load_error = None

        except Exception as e:
            self.is_available = False
            self.load_error = str(e)
            logger.error(f"Model loading failed: {e}")

    def _warmup_model(self):
        """Run one dry inference after load to stabilize first-request latency."""
        warmup = np.zeros((1, self.target_size[0], self.target_size[1], 3), dtype=np.float32)
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        warmup = preprocess_input(warmup)
        self.model.predict(warmup, verbose=0)
        logger.info("ML model warmup completed")

    # ------------------------------------------------------

    def preprocess_image(self, image_data: Union[bytes, np.ndarray]) -> np.ndarray:
        """
        EXACT SAME preprocessing as training:
        - RGB
        - Resize 224x224
        - mobilenet_v2.preprocess_input
        """

        try:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

            # Convert bytes to image
            if isinstance(image_data, bytes):
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            else:
                img = image_data

            # BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Resize EXACT like training
            img = cv2.resize(img, self.target_size)

            img = img.astype(np.float32)

            # 🔥 CRITICAL FIX
            img = preprocess_input(img)

            # Add batch dimension
            img = np.expand_dims(img, axis=0)

            return img

        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise

    # ------------------------------------------------------

    def predict_single(self, image_data: Union[bytes, np.ndarray]) -> float:

        try:
            if not self.is_available or self.model is None:
                raise RuntimeError(f"ML model unavailable: {self.load_error or 'unknown load error'}")
            processed_img = self.preprocess_image(image_data)
            prediction = float(self.model.predict(processed_img, verbose=0)[0][0])
            probability_real = prediction if self.real_class_index == 1 else (1.0 - prediction)
            return float(probability_real)

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise


# ==========================================================
# SINGLETON INSTANCE
# ==========================================================

_ml_predictor_instance = None
_ml_predictor_lock = Lock()


def get_ml_predictor():
    global _ml_predictor_instance
    if _ml_predictor_instance is None:
        with _ml_predictor_lock:
            if _ml_predictor_instance is None:
                _ml_predictor_instance = MLPredictor()
    return _ml_predictor_instance


# ==========================================================
# MAIN PROCESS FUNCTION
# ==========================================================

def process_product_images(images: Union[Dict[str, bytes], List[Dict[str, bytes]]], brand_name: str):

    try:
        start_time = datetime.now()

        ml_predictor = get_ml_predictor()

        image_items: List[bytes]
        if isinstance(images, dict):
            # Backward compatibility
            image_items = list(images.values())
        else:
            image_items = [item["image_data"] for item in images]

        probabilities = [ml_predictor.predict_single(image_data) for image_data in image_items]
        final_probability = float(np.mean(probabilities)) if probabilities else 0.0
        final_status = "Real" if final_probability >= ml_predictor.threshold else "Fake"
        final_score = round(final_probability * 100, 2)

        return {
            "final_status": final_status,
            "final_score": final_score,
            "final_probability": final_probability,
            "component_scores": {
                "barcode_score": None,
                "logo_score": None,
                "ocr_score": None,
                "packaging_score": final_score
            },
            "detailed_analysis": {
                "scoring_basis": "ml_probability_only",
                "component_status": {
                    "barcode": "not_computed",
                    "logo": "not_computed",
                    "ocr": "not_computed",
                    "packaging": "computed"
                }
            },
            "failure_reasons": [],
            "processing_time": (datetime.now() - start_time).total_seconds()
        }

    except Exception as e:
        logger.error(f"Processing failed: {e}")
        raise
