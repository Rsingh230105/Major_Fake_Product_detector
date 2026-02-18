"""
Single image prediction interface.
"""
import tensorflow as tf
import json
from config import MODEL_PATH, CLASS_NAMES, MODEL_THRESHOLD, METADATA_PATH

class FoodDetector:
    """Production-ready food detector."""
    
    def __init__(self, model_path=MODEL_PATH):
        """Load trained model."""
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = CLASS_NAMES
        self.threshold = MODEL_THRESHOLD
        self.real_class_index = 1
        self._load_metadata()

    def _load_metadata(self):
        """Load class mapping metadata to avoid implicit label-index assumptions."""
        try:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            class_names = metadata.get("class_names")
            if isinstance(class_names, list) and class_names:
                self.class_names = class_names
            real_idx = metadata.get("real_class_index")
            if isinstance(real_idx, int):
                self.real_class_index = real_idx
            self.threshold = float(metadata.get("model_threshold", self.threshold))
        except Exception:
            # Safe fallback for legacy runs without metadata
            self.real_class_index = 1
    
    def predict(self, image_path):
        """
        Predict if food product is fake or real.
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict with prediction, confidence, and class
        """
        # Load and preprocess image
        img = tf.io.read_file(image_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, (224, 224))
        img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
        img = tf.expand_dims(img, 0)
        
        # Predict
        prediction = self.model.predict(img, verbose=0)[0][0]
        probability_real = float(prediction if self.real_class_index == 1 else (1.0 - prediction))
        predicted_class = 'real' if probability_real >= self.threshold else 'fake'
        
        return {
            'prediction': predicted_class,
            'confidence': probability_real,
            'raw_score': probability_real,
            'is_fake': predicted_class == 'fake',
            'is_real': predicted_class == 'real'
        }

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print(f"Loading model: {MODEL_PATH}")
    detector = FoodDetector()
    
    print(f"Analyzing: {image_path}")
    result = detector.predict(image_path)
    
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Prediction: {result['prediction'].upper()}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Raw Score: {result['raw_score']:.4f}")
    print("=" * 60)
