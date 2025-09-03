#!/usr/bin/env python
"""
Wheat Classification Library - Random Forest Implementation
Python conversion of the JavaScript Random Forest classification approach
Uses 7-period training data from training_samples_7_PERIODS_ALL_5_CLASSES_CONVERTED.csv
with all 5 classes: Wheat, Potato, Sugarcane, Other, Plantation

Author: Converted from JavaScript version
Date: September 2025
"""

import ee
import pandas as pd
import numpy as np
import folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os
from datetime import datetime

# Suppress linting warnings for Earth Engine API
# pylint: disable=no-member

class WheatClassificationLibrary:
    """
    Complete wheat classification library using Random Forest and Earth Engine
    """
    
    def __init__(self, project_id='sar-automation-439705'):
        """Initialize the library with Earth Engine"""
        self.project_id = project_id
        self.training_data = None
        self.classifier = None
        self.class_mapping = {
            1: 'Wheat',
            2: 'Potato', 
            3: 'Sugarcane',
            4: 'Other',
            5: 'Plantation'
        }
        
        # Color palette matching JavaScript (high contrast)
        self.color_palette = ['ff3333', '6bff33', '333cff', '33ffda', 'ff33eb', 'fff833']
        
        # Initialize Earth Engine
        self.initialize_earth_engine()
        
    def initialize_earth_engine(self):
        """Initialize Earth Engine with error handling"""
        try:
            ee.Initialize(project=self.project_id)
            print(f"✅ Earth Engine initialized successfully with project: {self.project_id}")
            return True
        except Exception as e:
            try:
                ee.Initialize()
                print("✅ Earth Engine initialized with default credentials")
                return True
            except Exception as e2:
                print(f"❌ Failed to initialize Earth Engine: {e2}")
                return False
    
    def load_training_data(self, csv_path='../wheat_classification_production/training_samples_7_PERIODS_ALL_5_CLASSES_CONVERTED.csv'):
        """Load 7-period training data with all 5 classes from CSV"""
        print(f"📂 Loading 7-period training data (all 5 classes) from: {csv_path}")
        
        try:
            # Load the CSV file
            self.training_data = pd.read_csv(csv_path)
            print(f"✅ Loaded {len(self.training_data)} training samples")
            
            # Display class distribution
            print("📊 Training data class distribution (All 5 Classes):")
            class_counts = self.training_data['class_name'].value_counts()
            total_samples = len(self.training_data)
            
            for class_name, count in sorted(class_counts.items()):
                percentage = (count / total_samples) * 100
                print(f"   {class_name:12s}: {count:4d} samples ({percentage:5.1f}%)")
            
            # Get feature columns (7 periods × 5 bands = 35 features)
            # Expected features: B11_Period1_Nov01_15, B3_Period1_Nov01_15, etc.
            metadata_cols = ['class', 'class_name', 'polygon_id', 'original_row', 'longitude', 'latitude', 
                           'buffer_size', 'extraction_method', 'area_hectares', 'periods_used']
            
            self.feature_columns = [col for col in self.training_data.columns if col not in metadata_cols]
            
            print(f"🎯 Feature bands: {len(self.feature_columns)} bands (7 periods × 5 bands)")
            print(f"📋 Time periods: Period1_Nov01_15 to Period7_Feb01_06")
            print(f"📋 Spectral bands per period: B11, B3, B4, B8, NDVI")
            
            # Verify we have the expected 35 features
            expected_features = 35  # 7 periods × 5 bands
            if len(self.feature_columns) == expected_features:
                print(f"✅ Confirmed {expected_features} features (JS-compatible 7-period structure)")
            else:
                print(f"⚠️  Expected {expected_features} features, got {len(self.feature_columns)}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading training data: {e}")
            return False
    
    def create_multitemporal_composite(self):
        """Create the multi-temporal composite matching JavaScript approach"""
        print("🛰️ Creating multi-temporal composite matching JavaScript...")
        
        # Punjab bounding box
        BB = ee.Geometry.Rectangle([73.5, 29.5, 77.0, 32.5])
        print("📍 Using Punjab bounding box for study area")
        
        # Define addNDVI function
        def addNDVI(image):
            ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
            return image.addBands(ndvi)
        
        # Time periods matching JavaScript exactly
        periods = [
            ('2024-11-01', '2024-11-15'),
            ('2024-11-16', '2024-11-30'),
            ('2024-12-01', '2024-12-15'),
            ('2024-12-16', '2024-12-30'),
            ('2025-01-01', '2025-01-15'),
            ('2025-01-16', '2025-01-30'),
            ('2025-02-01', '2025-02-06')
        ]
        
        print(f"📅 Processing {len(periods)} time periods...")
        
        # Create image collections for each period
        images = []
        for i, (start_date, end_date) in enumerate(periods, 1):
            print(f"   Period {i}: {start_date} to {end_date}")
            image = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                    .filterDate(start_date, end_date)
                    .filterBounds(BB))
            images.append(image)
        
        # Add NDVI to all collections
        print("🌿 Adding NDVI bands...")
        withNDVI = [img.map(addNDVI) for img in images]
        
        # Create greenest pixel composites
        print("🌾 Creating greenest pixel composites...")
        greenest = []
        for i, ndvi_collection in enumerate(withNDVI):
            composite = (ndvi_collection.qualityMosaic('NDVI')
                        .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
                        .clip(BB))
            greenest.append(composite)
        
        # Create NDVI layers with masking and focal filtering
        print("📊 Computing NDVI with masking and focal filtering...")
        ndvi_layers = []
        for i, composite in enumerate(greenest):
            ndvi = (composite.normalizedDifference(['B8', 'B4'])
                   .mask(composite.select('B2').lt(0.18))  # Convert DN to reflectance
                   .rename(f'NDVI{i+1}')
                   .focalMode(radius=3, kernelType='square'))
            ndvi_layers.append(ndvi)
        
        # Stack NDVI (periods 2,3,4,6,7 as in JavaScript)
        print("📦 Stacking NDVI bands...")
        stacked_ndvi = ndvi_layers[1].addBands([ndvi_layers[2], ndvi_layers[3], 
                                               ndvi_layers[5], ndvi_layers[6]])
        
        # Stack spectral bands (B3, B4, B8 from periods 2,3,4,6,7)
        print("📦 Stacking spectral bands...")
        stacked_bands = (greenest[1].select(['B3', 'B4', 'B8'])
                        .addBands(greenest[2].select(['B3', 'B4', 'B8']))
                        .addBands(greenest[3].select(['B3', 'B4', 'B8']))
                        .addBands(greenest[5].select(['B3', 'B4', 'B8']))
                        .addBands(greenest[6].select(['B3', 'B4', 'B8'])))
        
        # Combine NDVI and spectral bands
        stacked_ndvi_bands = stacked_ndvi.addBands(stacked_bands)
        
        # Rename bands to match JavaScript (b1 to b20)
        newBandNames = [
            'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'b10',
            'b11', 'b12', 'b13', 'b14', 'b15', 'b16', 'b17', 'b18', 'b19', 'b20'
        ]
        
        renamedStackedBands = stacked_ndvi_bands.rename(newBandNames)
        
        print(f"✅ Multi-temporal composite created with {len(newBandNames)} bands")
        print("🎯 Band composition:")
        print("   b1-b5:   NDVI from periods 2,3,4,6,7")
        print("   b6-b8:   B3,B4,B8 from period 2")  
        print("   b9-b11:  B3,B4,B8 from period 3")
        print("   b12-b14: B3,B4,B8 from period 4")
        print("   b15-b17: B3,B4,B8 from period 6")
        print("   b18-b20: B3,B4,B8 from period 7")
        
        return renamedStackedBands
    
    def train_random_forest(self, test_size=0.3, n_estimators=1000, random_state=42):
        """Train Random Forest classifier matching JavaScript approach
        
        Mimics JavaScript code:
        // Add a random value field to the sample and use it to approximately split 80%
        // of the features into a training set and 20% into a validation set.
        var sample = training.randomColumn();
        var trainingSample = training.filter('random <= 0.7');
        var validationSample = training.filter('random > 0.7');
        
        var trainedClassifier = ee.Classifier.smileRandomForest(1000).train({
            features: training,
            classProperty: 'Class',
        });
        """
        print("🤖 Training Random Forest classifier (JS-compatible approach)...")
        print("📊 Matching JavaScript: 70% training, 30% validation, 1000 trees")
        
        if self.training_data is None:
            print("❌ No training data loaded. Call load_training_data() first.")
            return False
        
        # Prepare features and labels (matching JS approach)
        X = self.training_data[self.feature_columns].values
        y = self.training_data['class'].values
        
        print(f"🎯 Features shape: {X.shape}")
        print(f"🏷️  Labels shape: {y.shape}")
        print(f"📋 All 5 classes: {sorted(np.unique(y))}")
        
        # Split data exactly like JavaScript (70% train, 30% validation)  
        # JavaScript: trainingSample = training.filter('random <= 0.7');
        #            validationSample = training.filter('random > 0.7');
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        
        print(f"📊 Training samples: {len(X_train)} (70%)")
        print(f"📊 Validation samples: {len(X_test)} (30%)")
        
        # Check class distribution in splits
        print(f"📈 Training set class distribution:")
        train_unique, train_counts = np.unique(y_train, return_counts=True)
        for class_id, count in zip(train_unique, train_counts):
            class_name = self.class_mapping[class_id]
            print(f"   {class_name}: {count} samples")
        
        print(f"📈 Validation set class distribution:")
        test_unique, test_counts = np.unique(y_test, return_counts=True)
        for class_id, count in zip(test_unique, test_counts):
            class_name = self.class_mapping[class_id]
            print(f"   {class_name}: {count} samples")
        
        # Train Random Forest (exactly matching JavaScript parameters)
        # JavaScript: ee.Classifier.smileRandomForest(1000)
        print(f"🌲 Training smileRandomForest with {n_estimators} trees...")
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,  # Matching JS: 1000 trees
            random_state=random_state,
            n_jobs=-1,  # Use all available cores
            verbose=1
        )
        
        # Train the classifier
        self.classifier.fit(X_train, y_train)
        
        # Training accuracy (matching JS approach)
        y_train_pred = self.classifier.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_train_pred)
        
        # Validation accuracy (matching JS approach)  
        y_test_pred = self.classifier.predict(X_test)
        validation_accuracy = accuracy_score(y_test, y_test_pred)
        
        print("\n🎉 TRAINING RESULTS (JavaScript-Compatible):")
        print("=" * 60)
        print(f"✅ Training overall accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        print(f"✅ Validation accuracy: {validation_accuracy:.4f} ({validation_accuracy*100:.2f}%)")
        
        # Training error matrix (matching JS output)
        print("\n🔍 TRAINING ERROR MATRIX:")
        print("-" * 40)
        train_cm = confusion_matrix(y_train, y_train_pred)
        self._print_confusion_matrix(train_cm, y_train)
        
        # Validation error matrix (matching JS output)
        print("\n🔍 VALIDATION ERROR MATRIX:")
        print("-" * 40)
        validation_cm = confusion_matrix(y_test, y_test_pred)
        self._print_confusion_matrix(validation_cm, y_test)
        
        # Detailed classification report
        print("\n📋 DETAILED CLASSIFICATION REPORT:")
        print("-" * 50)
        
        # Get actual classes present in the data
        unique_classes = sorted(np.unique(y_test))
        target_names = [self.class_mapping[i] for i in unique_classes]
        
        print(classification_report(y_test, y_test_pred, target_names=target_names))
        
        # Feature importance (top features)
        print(f"\n🎯 TOP 10 MOST IMPORTANT FEATURES:")
        print("-" * 50)
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.classifier.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for i, row in feature_importance.head(10).iterrows():
            print(f"   {row['feature']:30s}: {row['importance']:.4f}")
        
        # Save model performance summary
        self._save_training_summary(train_accuracy, validation_accuracy, n_estimators)
        
        return True
        
    def _print_confusion_matrix(self, cm, y_true):
        """Print confusion matrix in JavaScript-compatible format"""
        unique_classes = sorted(np.unique(y_true))
        class_names = [self.class_mapping[i] for i in unique_classes]
        
        print("Predicted →")
        print("True ↓   ", end="")
        for name in class_names:
            print(f"{name[:8]:>8s}", end=" ")
        print()
        
        for i, true_name in enumerate(class_names):
            print(f"{true_name[:8]:>8s}", end=" ")
            for j in range(len(class_names)):
                print(f"{cm[i,j]:8d}", end=" ")
            print()
            
    def _save_training_summary(self, train_accuracy, validation_accuracy, n_estimators):
        """Save training performance summary"""
        try:
            summary_file = f"training_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(summary_file, 'w') as f:
                f.write("🎯 Wheat Classification Training Summary\n")
                f.write("=" * 50 + "\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Training Data: 7-period all-5-classes\n")
                f.write(f"Trees: {n_estimators}\n")
                f.write(f"Training Accuracy: {train_accuracy:.4f}\n")
                f.write(f"Validation Accuracy: {validation_accuracy:.4f}\n")
                f.write(f"Classes: {list(self.class_mapping.values())}\n")
            print(f"📄 Training summary saved to: {summary_file}")
        except Exception as e:
            print(f"⚠️  Could not save training summary: {e}")
        
        
        print("-" * 50)
        if self.classifier is not None:
            feature_importance = list(zip(self.feature_columns, self.classifier.feature_importances_))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            for i, (feature, importance) in enumerate(feature_importance[:10]):
                print(f"{i+1:2d}. {feature:25s}: {importance:.4f}")
        
        return True
    
    def save_model(self, model_path='wheat_random_forest_model.joblib'):
        """Save the trained model"""
        if self.classifier is None:
            print("❌ No trained model to save. Train the model first.")
            return False
        
        try:
            joblib.dump(self.classifier, model_path)
            print(f"✅ Model saved to: {model_path}")
            return True
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return False
    
    def load_model(self, model_path='wheat_random_forest_model.joblib'):
        """Load a pre-trained model"""
        try:
            self.classifier = joblib.load(model_path)
            print(f"✅ Model loaded from: {model_path}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def classify_image(self, composite=None):
        """Classify the composite image using trained Random Forest"""
        print("🗺️ Classifying composite image...")
        
        if self.classifier is None:
            print("❌ No trained classifier available. Train or load a model first.")
            return None
        
        if composite is None:
            print("🛰️ Creating composite for classification...")
            composite = self.create_multitemporal_composite()
        
        # For Earth Engine classification, we would need to convert sklearn model
        # This is a simplified approach - in practice, you'd use ee.Classifier
        print("⚠️  Note: Full Earth Engine integration requires ee.Classifier")
        print("🎯 For now, returning composite for manual classification")
        
        return composite
    
    def export_classification_results(self, classified_image, description='wheat_classification'):
        """Export classification results to Google Drive"""
        try:
            task = ee.batch.Export.image.toDrive(
                image=classified_image,
                description=description,
                scale=10,
                region=ee.Geometry.Rectangle([73.5, 29.5, 77.0, 32.5]),
                maxPixels=1e9
            )
            task.start()
            print(f"✅ Export task started: {description}")
            print(f"📤 Check Google Drive for results")
            return task
        except Exception as e:
            print(f"❌ Error starting export: {e}")
            return None
    
    def create_visualization_map(self, center_lat=31.0, center_lon=75.0):
        """Create interactive map for visualization"""
        print("🗺️ Creating interactive visualization map...")
        
        # Create base map
        map_viz = folium.Map(location=[center_lat, center_lon], zoom_start=8)
        
        # Add Punjab boundary
        punjab_boundary = [
            [32.5, 73.5], [32.5, 77.0], [29.5, 77.0], [29.5, 73.5], [32.5, 73.5]
        ]
        
        folium.Polygon(
            locations=punjab_boundary,
            color='blue',
            weight=3,
            fill=False,
            popup='Punjab Study Area'
        ).add_to(map_viz)
        
        # Add training point locations if available
        if self.training_data is not None and 'longitude' in self.training_data.columns:
            print("📍 Adding training sample locations...")
            
            class_colors = {
                'Wheat': '#ff3333',
                'Potato': '#6bff33', 
                'Sugarcane': '#333cff',
                'Plantation': '#33ffda',
                'Other': '#ff33eb'
            }
            
            for _, row in self.training_data.iterrows():
                if pd.notna(row['longitude']) and pd.notna(row['latitude']):
                    color = class_colors.get(row['class_name'], '#000000')
                    
                    folium.CircleMarker(
                        location=[row['latitude'], row['longitude']],
                        radius=3,
                        color=color,
                        fill=True,
                        popup=f"Class: {row['class_name']}<br>ID: {row['polygon_id']}",
                        tooltip=row['class_name']
                    ).add_to(map_viz)
        
        return map_viz
    
    def generate_summary_report(self, output_file='wheat_classification_summary.txt'):
        """Generate comprehensive summary report"""
        print(f"📊 Generating summary report: {output_file}")
        
        try:
            with open(output_file, 'w') as f:
                f.write("=" * 80 + "\n")
                f.write("WHEAT CLASSIFICATION LIBRARY - SUMMARY REPORT\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                if self.training_data is not None:
                    f.write("TRAINING DATA SUMMARY:\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"Total samples: {len(self.training_data)}\n")
                    f.write(f"Feature bands: {len(self.feature_columns)}\n")
                    f.write(f"Classes: {len(self.class_mapping)}\n\n")
                    
                    f.write("Class distribution:\n")
                    class_counts = self.training_data['class_name'].value_counts()
                    total = len(self.training_data)
                    for class_name, count in class_counts.items():
                        percentage = (count / total) * 100
                        f.write(f"  {class_name:12s}: {count:4d} ({percentage:5.1f}%)\n")
                
                if self.classifier is not None:
                    f.write(f"\nMODEL INFORMATION:\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"Algorithm: Random Forest\n")
                    f.write(f"Trees: {self.classifier.n_estimators}\n")
                    f.write(f"Features: {self.classifier.n_features_in_}\n")
                    
                f.write(f"\nCOLOR PALETTE (High Contrast):\n")
                f.write("-" * 40 + "\n")
                class_colors = ['Wheat: #ff3333 (Red)', 'Potato: #6bff33 (Green)', 
                              'Sugarcane: #333cff (Blue)', 'Plantation: #33ffda (Cyan)', 
                              'Other: #ff33eb (Magenta)']
                for color in class_colors:
                    f.write(f"  {color}\n")
                
                f.write(f"\nFILES GENERATED:\n")
                f.write("-" * 40 + "\n")
                f.write(f"  - Training data: training_samples_7_PERIODS_ALL_5_CLASSES_CONVERTED.csv\n")
                f.write(f"  - Model file: wheat_random_forest_model.joblib\n")
                f.write(f"  - Summary: {output_file}\n")
                
            print(f"✅ Summary report saved to: {output_file}")
            return True
            
        except Exception as e:
            print(f"❌ Error generating report: {e}")
            return False

def main():
    """Main execution function"""
    print("🌾 WHEAT CLASSIFICATION LIBRARY")
    print("=" * 60)
    print("Python implementation of JavaScript Random Forest approach")
    print("Using 7-period Sentinel-2 data with all 5 crop classes")
    print("Classes: Wheat, Potato, Sugarcane, Other, Plantation")
    print("Time periods: Nov 2024 - Feb 2025 (7 periods)")
    print("=" * 60)
    
    # Initialize the library
    wheat_lib = WheatClassificationLibrary()
    
    # Load training data
    if not wheat_lib.load_training_data():
        print("❌ Failed to load training data")
        return False
    
    # Train Random Forest classifier
    if not wheat_lib.train_random_forest():
        print("❌ Failed to train classifier")
        return False
    
    # Save the trained model
    wheat_lib.save_model()
    
    # Create visualization map
    viz_map = wheat_lib.create_visualization_map()
    map_file = 'wheat_classification_map.html'
    viz_map.save(map_file)
    print(f"🗺️ Interactive map saved to: {map_file}")
    
    # Generate summary report
    wheat_lib.generate_summary_report()
    
    print("\n🎉 SUCCESS!")
    print("=" * 60)
    print("✅ Wheat Classification Library setup complete!")
    print("🤖 Random Forest model trained and saved")
    print("🗺️ Interactive visualization created") 
    print("📊 Summary report generated")
    print("\n🚀 Ready for wheat classification tasks!")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ Wheat Classification Library setup failed!")
