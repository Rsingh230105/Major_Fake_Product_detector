"""
Training pipeline with class weight handling.
"""
import os
import tensorflow as tf
from datetime import datetime
from model import build_model, compile_model
from config import (TRAIN_DIR, VAL_DIR, BATCH_SIZE, EPOCHS, 
                   LEARNING_RATE, MODEL_PATH, LOGS_DIR, CLASS_NAMES, save_training_metadata)
from data_loader import count_images_in_split, calculate_class_weights

def create_dataset(directory, batch_size, shuffle=True):
    """Create tf.data.Dataset from directory."""
    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        directory,
        labels='inferred',
        label_mode='binary',
        class_names=CLASS_NAMES,
        batch_size=batch_size,
        image_size=(224, 224),
        shuffle=shuffle
    )
    class_names = list(dataset.class_names)
    
    # Apply MobileNetV2 preprocessing
    normalization = tf.keras.applications.mobilenet_v2.preprocess_input
    dataset = dataset.map(lambda x, y: (normalization(x), y))
    
    # Performance optimization
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset, class_names


def compute_dynamic_class_weights():
    """Compute class weights from current training dataset."""
    train_counts = count_images_in_split(TRAIN_DIR)
    total = sum(train_counts.values())
    fake_count = train_counts.get('fake', 0)
    real_count = train_counts.get('real', 0)
    ratio = f"{(fake_count / real_count):.2f}:1" if real_count > 0 else "N/A"

    class_weights_by_name = calculate_class_weights(train_counts)
    class_weights = {
        idx: float(class_weights_by_name[class_name])
        for idx, class_name in enumerate(CLASS_NAMES)
    }

    print("\nTRAIN CLASS DISTRIBUTION:")
    print(f"  fake={fake_count}, real={real_count}, total={total}, ratio(F:R)={ratio}")
    print(f"Computed class_weight: {class_weights}")

    return class_weights

def train_model(class_weights=None, epochs=EPOCHS, fine_tune=False):
    """
    Train model with class weights.
    
    Args:
        class_weights: Dict mapping class indices to weights (auto-computed if None)
        epochs: Number of training epochs
        fine_tune: If True, unfreeze base model for fine-tuning
    """
    print("=" * 60)
    print("PHASE 2: MODEL TRAINING")
    print("=" * 60)
    
    # Create datasets
    print("\nLoading datasets...")
    train_ds, class_names = create_dataset(TRAIN_DIR, BATCH_SIZE, shuffle=True)
    val_ds, _ = create_dataset(VAL_DIR, BATCH_SIZE, shuffle=False)
    if class_weights is None:
        class_weights = compute_dynamic_class_weights()
    
    # Build model
    print("\nBuilding model...")
    model = build_model(trainable_base=fine_tune)
    model = compile_model(model, learning_rate=LEARNING_RATE)
    
    print(f"\nModel architecture:")
    print(f"  Base: MobileNetV2 (trainable={fine_tune})")
    print(f"  Head: GlobalAvgPool -> Dropout(0.5) -> Dense(1, sigmoid)")
    print(f"  Total params: {model.count_params():,}")
    
    # Callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(LOGS_DIR, f"training_{timestamp}")
    
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=log_dir)
    ]
    
    # Train
    print(f"\nTraining with class weights: {class_weights}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print("-" * 60)
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    # Final results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model saved: {MODEL_PATH}")
    metadata = save_training_metadata(class_names=class_names, class_weights=class_weights)
    print(f"Metadata saved: {metadata.get('model_name')} -> labels {metadata.get('class_to_index')}")
    print(f"Logs saved: {log_dir}")
    
    final_acc = history.history['val_accuracy'][-1]
    final_loss = history.history['val_loss'][-1]
    print(f"\nFinal validation accuracy: {final_acc:.4f}")
    print(f"Final validation loss: {final_loss:.4f}")
    
    return model, history

if __name__ == '__main__':
    print("\nStarting training...")
    print("Stage: Initial training (frozen base)")
    
    model, history = train_model(
        class_weights=None,
        epochs=EPOCHS,
        fine_tune=False
    )
    
    print("\n" + "=" * 60)
    print("Next: Run evaluate.py to check performance")
    print("=" * 60)
