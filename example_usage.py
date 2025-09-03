#!/usr/bin/env python
"""
Example usage of the Wheat Classification Library
Demonstrates how to use the library for crop classification tasks
"""

from wheat_library import WheatClassificationLibrary
import pandas as pd

def main():
    """Example usage of the wheat classification library"""
    print("🌾 WHEAT CLASSIFICATION LIBRARY - EXAMPLE USAGE")
    print("=" * 60)
    
    # Initialize the library
    print("1. Initializing Wheat Classification Library...")
    wheat_lib = WheatClassificationLibrary()
    
    # Load training data
    print("\n2. Loading multi-temporal training data...")
    success = wheat_lib.load_training_data(
        '../wheat_classification_production/Training_data/training_samples_robust_multitemporal_35bands.csv'
    )
    
    if not success:
        print("❌ Failed to load training data")
        return
    
    # Train the model (optional - can also load pre-trained model)
    print("\n3. Training Random Forest classifier...")
    wheat_lib.train_random_forest(
        n_estimators=500,  # Smaller forest for faster training
        test_size=0.2      # 80% train, 20% test
    )
    
    # Save the model
    print("\n4. Saving trained model...")
    wheat_lib.save_model('wheat_model_example.joblib')
    
    # Create visualization
    print("\n5. Creating interactive map...")
    viz_map = wheat_lib.create_visualization_map(center_lat=31.0, center_lon=75.0)
    viz_map.save('example_wheat_map.html')
    print("📍 Map saved to: example_wheat_map.html")
    
    # Generate report
    print("\n6. Generating summary report...")
    wheat_lib.generate_summary_report('example_summary_report.txt')
    
    print("\n✅ Example completed successfully!")
    print("\nGenerated files:")
    print("  📊 wheat_model_example.joblib - Trained Random Forest model")  
    print("  🗺️ example_wheat_map.html - Interactive visualization map")
    print("  📋 example_summary_report.txt - Detailed summary report")
    
    # Show some training data statistics
    print(f"\n📈 Training Data Summary:")
    print(f"   Total samples: {len(wheat_lib.training_data)}")
    print(f"   Feature bands: {len(wheat_lib.feature_columns)}")
    print(f"   Classes: {wheat_lib.training_data['class_name'].nunique()}")
    
    # Show class distribution
    print(f"\n🎯 Class Distribution:")
    class_counts = wheat_lib.training_data['class_name'].value_counts()
    for class_name, count in class_counts.items():
        percentage = (count / len(wheat_lib.training_data)) * 100
        print(f"   {class_name:10s}: {count:4d} samples ({percentage:5.1f}%)")

def load_and_use_existing_model():
    """Example of loading and using a pre-trained model"""
    print("\n🔄 LOADING PRE-TRAINED MODEL EXAMPLE")
    print("=" * 50)
    
    # Initialize library
    wheat_lib = WheatClassificationLibrary()
    
    # Load training data (needed for feature names)
    wheat_lib.load_training_data(
        '../wheat_classification_production/Training_data/training_samples_robust_multitemporal_35bands.csv'
    )
    
    # Load pre-trained model
    if wheat_lib.load_model('wheat_random_forest_model.joblib'):
        print("✅ Pre-trained model loaded successfully!")
        
        # You can now use the model for predictions
        # For example, classify new data...
        print("🎯 Model ready for classification tasks")
        
        # Show model info
        if hasattr(wheat_lib.classifier, 'n_estimators'):
            print(f"📊 Model has {wheat_lib.classifier.n_estimators} trees")
        print(f"🎯 Model uses {len(wheat_lib.feature_columns)} features")
    else:
        print("❌ Failed to load pre-trained model")

if __name__ == "__main__":
    # Run main example
    main()
    
    # Run pre-trained model example
    load_and_use_existing_model()
    
    print("\n🚀 All examples completed!")
