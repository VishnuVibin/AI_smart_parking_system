from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
from roboflow import Roboflow
import requests
import json
from datetime import datetime
import os
import threading
import time
import base64
from io import BytesIO
from PIL import Image
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class ImprovedFlaskParkingDetector:
    def __init__(self):
        """Initialize Improved Flask-based Parking Detection System"""
        self.api_key = None
        self.model_id = None
        self.rf = None
        self.model = None
        self.use_sdk = False
        
        # Detection configuration
        self.detection_config = {
            'confidence_threshold': 0.6,
            'filter_outside_bounds': True,
            'boundary_margin': 10,
            'min_detection_area': 100,
            'max_detection_area': 500000
        }
        
        # Image processing bounds
        self.image_bounds = {
            'width': 0,
            'height': 0,
            'valid': False
        }
        
        # Detection statistics
        self.current_stats = {
            'total': 0,
            'occupied': 0,
            'empty': 0,
            'occupancy_rate': 0,
            'detections': [],
            'filtered_detections': [],
            'out_of_bounds_count': 0,
            'timestamp': None,
            'status': 'ready',
            'image_info': {}
        }
        
        # Thread safety
        self.stats_lock = threading.Lock()
        
        # Create uploads directory
        self.upload_dir = 'uploads'
        if not os.path.exists(self.upload_dir):
            os.makedirs(self.upload_dir)
    
    def initialize_model(self, api_key, model_id):
        """Initialize Roboflow model with API credentials"""
        try:
            self.api_key = api_key
            self.model_id = model_id
            
            # Try to initialize Roboflow SDK
            try:
                self.rf = Roboflow(api_key=api_key)
                self.model = self.rf.model(model_id)
                self.use_sdk = True
                logger.info("✅ Roboflow SDK initialized successfully")
                return True, "SDK initialized successfully"
            except Exception as e:
                self.model = None
                self.use_sdk = False
                logger.warning(f"⚠️  SDK failed, using direct API calls: {e}")
                return True, f"Using direct API calls: {str(e)}"
                
        except Exception as e:
            logger.error(f"❌ Model initialization failed: {e}")
            return False, f"Initialization failed: {str(e)}"
    
    def update_detection_config(self, config_updates):
        """Update detection configuration parameters"""
        self.detection_config.update(config_updates)
        logger.info(f"Detection config updated: {config_updates}")
    
    def set_image_bounds(self, width, height):
        """Set the bounds for valid detection area"""
        self.image_bounds = {
            'width': width,
            'height': height,
            'valid': True
        }
        logger.info(f"Image bounds set to: {width}x{height}")
    
    def is_detection_valid(self, detection):
        """
        Check if detection is within valid bounds and meets quality criteria
        
        Args:
            detection (dict): Detection with x, y, width, height
            
        Returns:
            tuple: (is_valid, reason)
        """
        if not self.image_bounds['valid']:
            return True, "No bounds validation"
        
        # Extract detection coordinates
        x = detection.get('x', 0)
        y = detection.get('y', 0)
        width = detection.get('width', 0)
        height = detection.get('height', 0)
        
        # Calculate bounding box
        left = x - width / 2
        right = x + width / 2
        top = y - height / 2
        bottom = y + height / 2
        
        # Check bounds with margin
        margin = self.detection_config['boundary_margin']
        img_width = self.image_bounds['width']
        img_height = self.image_bounds['height']
        
        # Boundary checks
        if left < -margin or right > img_width + margin:
            return False, "Outside horizontal bounds"
        if top < -margin or bottom > img_height + margin:
            return False, "Outside vertical bounds"
        
        # Area checks
        area = width * height
        if area < self.detection_config['min_detection_area']:
            return False, "Detection too small"
        if area > self.detection_config['max_detection_area']:
            return False, "Detection too large"
        
        # Aspect ratio check (reasonable parking space dimensions)
        aspect_ratio = width / height if height > 0 else 1
        if aspect_ratio < 0.2 or aspect_ratio > 5.0:
            return False, "Invalid aspect ratio"
        
        return True, "Valid detection"
    
    def _prepare_api_endpoint(self):
        """Prepare the API endpoint URL"""
        if not self.model_id.startswith('https://'):
            model_endpoint = f"https://detect.roboflow.com/{self.model_id}"
        else:
            model_endpoint = self.model_id
        return model_endpoint
    
    def _make_api_prediction(self, image_path, confidence_threshold):
        """Make prediction using direct API call"""
        try:
            api_url = f"{self._prepare_api_endpoint()}?api_key={self.api_key}&confidence={confidence_threshold}"
            
            with open(image_path, 'rb') as image_file:
                response = requests.post(api_url, files={'file': image_file})
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"API request failed with status code: {response.status_code}")
                return None
                
        except Exception as e:
            logger.error(f"API prediction failed: {e}")
            return None
    
    def process_detections(self, predictions, confidence_threshold):
        """
        Process raw predictions and apply filtering and validation
        
        Args:
            predictions (list): Raw predictions from API
            confidence_threshold (float): Minimum confidence threshold
            
        Returns:
            dict: Processed detection results
        """
        all_detections = []
        valid_detections = []
        occupied_count = 0
        empty_count = 0
        out_of_bounds_count = 0
        
        for pred in predictions:
            if pred['confidence'] < confidence_threshold:
                continue
                
            class_name = pred['class'].lower()
            
            detection_info = {
                'class': pred['class'],
                'confidence': pred['confidence'],
                'x': pred.get('x', 0),
                'y': pred.get('y', 0),
                'width': pred.get('width', 0),
                'height': pred.get('height', 0),
                'area': pred.get('width', 0) * pred.get('height', 0)
            }
            
            # Classify detection status
            if any(keyword in class_name for keyword in ['occupied', 'full', 'taken', 'car', 'vehicle', 'busy']):
                detection_info['status'] = 'occupied'
                detection_info['color'] = '#f44336'
            elif any(keyword in class_name for keyword in ['empty', 'free', 'available', 'vacant', 'open']):
                detection_info['status'] = 'empty'
                detection_info['color'] = '#4CAF50'
            else:
                detection_info['status'] = 'unknown'
                detection_info['color'] = '#ff9800'
            
            # Validate detection
            is_valid, validation_reason = self.is_detection_valid(detection_info)
            detection_info['is_valid'] = is_valid
            detection_info['validation_reason'] = validation_reason
            
            all_detections.append(detection_info)
            
            if is_valid:
                valid_detections.append(detection_info)
                
                # Count valid detections only
                if detection_info['status'] == 'occupied':
                    occupied_count += 1
                elif detection_info['status'] == 'empty':
                    empty_count += 1
            else:
                out_of_bounds_count += 1
        
        return {
            'all_detections': all_detections,
            'valid_detections': valid_detections,
            'occupied_count': occupied_count,
            'empty_count': empty_count,
            'out_of_bounds_count': out_of_bounds_count
        }
    
    def analyze_image(self, image_path, confidence_threshold=0.6, image_width=None, image_height=None):
        """
        Analyze parking image with improved accuracy and boundary detection
        
        Args:
            image_path (str): Path to image file
            confidence_threshold (float): Confidence threshold for detections
            image_width (int): Original image width for bounds checking
            image_height (int): Original image height for bounds checking
            
        Returns:
            dict: Analysis results
        """
        try:
            if not self.api_key or not self.model_id:
                return {
                    'success': False,
                    'error': 'API key and model ID must be configured first'
                }
            
            # Set image bounds if provided
            if image_width and image_height:
                self.set_image_bounds(image_width, image_height)
            
            # Get image information
            try:
                with Image.open(image_path) as img:
                    img_width, img_height = img.size
                    if not self.image_bounds['valid']:
                        self.set_image_bounds(img_width, img_height)
            except Exception as e:
                logger.warning(f"Could not read image dimensions: {e}")
            
            # Update detection configuration
            self.detection_config['confidence_threshold'] = confidence_threshold
            
            # Make prediction
            predictions_data = None
            
            if self.use_sdk and self.model:
                try:
                    prediction = self.model.predict(image_path, confidence=confidence_threshold)
                    predictions_data = prediction.json() if hasattr(prediction, 'json') else prediction
                except Exception as e:
                    logger.warning(f"SDK prediction failed, falling back to API: {e}")
                    predictions_data = self._make_api_prediction(image_path, confidence_threshold)
            else:
                predictions_data = self._make_api_prediction(image_path, confidence_threshold)
            
            if not predictions_data:
                return {
                    'success': False,
                    'error': 'Failed to get predictions from API'
                }
            
            # Process detections
            if 'predictions' not in predictions_data:
                predictions_data['predictions'] = []
            
            processed = self.process_detections(predictions_data['predictions'], confidence_threshold)
            
            # Calculate statistics
            total_valid_slots = processed['occupied_count'] + processed['empty_count']
            occupancy_rate = (processed['occupied_count'] / total_valid_slots * 100) if total_valid_slots > 0 else 0
            
            # Update current stats
            with self.stats_lock:
                self.current_stats = {
                    'total': total_valid_slots,
                    'occupied': processed['occupied_count'],
                    'empty': processed['empty_count'],
                    'occupancy_rate': occupancy_rate,
                    'detections': processed['all_detections'],
                    'filtered_detections': processed['valid_detections'],
                    'out_of_bounds_count': processed['out_of_bounds_count'],
                    'total_detections': len(processed['all_detections']),
                    'timestamp': datetime.now().isoformat(),
                    'status': self._determine_status(processed['empty_count'], total_valid_slots),
                    'image_info': {
                        'width': self.image_bounds.get('width', 0),
                        'height': self.image_bounds.get('height', 0),
                        'bounds_valid': self.image_bounds.get('valid', False)
                    },
                    'detection_config': self.detection_config.copy()
                }
            
            return {
                'success': True,
                'data': self.current_stats,
                'summary': {
                    'total_raw_detections': len(processed['all_detections']),
                    'valid_detections': len(processed['valid_detections']),
                    'out_of_bounds_detections': processed['out_of_bounds_count'],
                    'filtering_enabled': self.detection_config['filter_outside_bounds']
                }
            }
            
        except Exception as e:
            logger.error(f"Analysis error: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _determine_status(self, empty_count, total_slots):
        """Determine overall parking status"""
        if total_slots == 0:
            return 'no_slots'
        elif empty_count > 0:
            return 'available'
        else:
            return 'full'
    
    def get_current_stats(self):
        """Get current parking statistics"""
        with self.stats_lock:
            return self.current_stats.copy()
    
    def generate_detailed_report(self):
        """Generate comprehensive analysis report"""
        stats = self.get_current_stats()
        
        # Calculate additional metrics
        valid_detections = stats.get('filtered_detections', [])
        all_detections = stats.get('detections', [])
        
        confidence_stats = {
            'avg_confidence': np.mean([d['confidence'] for d in valid_detections]) if valid_detections else 0,
            'min_confidence': min([d['confidence'] for d in valid_detections]) if valid_detections else 0,
            'max_confidence': max([d['confidence'] for d in valid_detections]) if valid_detections else 0,
        }
        
        detection_sizes = [d['area'] for d in valid_detections if d.get('area', 0) > 0]
        size_stats = {
            'avg_detection_area': np.mean(detection_sizes) if detection_sizes else 0,
            'min_detection_area': min(detection_sizes) if detection_sizes else 0,
            'max_detection_area': max(detection_sizes) if detection_sizes else 0,
        }
        
        return {
            'timestamp': datetime.now().isoformat(),
            'system_info': {
                'model_id': self.model_id,
                'detection_method': 'SDK' if self.use_sdk else 'Direct API',
                'api_configured': self.api_key is not None,
                'image_bounds': self.image_bounds,
                'detection_config': self.detection_config
            },
            'parking_analysis': stats,
            'quality_metrics': {
                'detection_accuracy': {
                    'total_detections': len(all_detections),
                    'valid_detections': len(valid_detections),
                    'out_of_bounds': stats.get('out_of_bounds_count', 0),
                    'validation_rate': len(valid_detections) / len(all_detections) * 100 if all_detections else 0
                },
                'confidence_stats': confidence_stats,
                'size_stats': size_stats
            },
            'summary': {
                'total_slots': stats['total'],
                'occupied_slots': stats['occupied'],
                'empty_slots': stats['empty'],
                'occupancy_rate': stats['occupancy_rate'],
                'status': stats['status'],
                'availability_text': f"{stats['empty']} spots available" if stats['empty'] > 0 else "Parking full"
            }
        }

# Global detector instance
detector = ImprovedFlaskParkingDetector()

@app.route('/')
def index():
    """Serve the main HTML interface"""
    return send_from_directory('.', 'index.html')

@app.route('/api/configure', methods=['POST'])
def configure_api():
    """Configure API credentials and detection settings"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No configuration data provided'
            }), 400
        
        # Configure API credentials
        if 'api_key' in data and 'model_id' in data:
            api_key = data['api_key']
            model_id = data['model_id']
            
            success, message = detector.initialize_model(api_key, model_id)
            
            if not success:
                return jsonify({
                    'success': False,
                    'error': message
                }), 400
        
        # Update detection configuration
        config_updates = {}
        if 'filter_outside_bounds' in data:
            config_updates['filter_outside_bounds'] = data['filter_outside_bounds']
        if 'boundary_margin' in data:
            config_updates['boundary_margin'] = data['boundary_margin']
        if 'confidence_threshold' in data:
            config_updates['confidence_threshold'] = data['confidence_threshold']
        
        if config_updates:
            detector.update_detection_config(config_updates)
        
        return jsonify({
            'success': True,
            'message': message if 'api_key' in data else 'Configuration updated',
            'config': detector.detection_config
        })
        
    except Exception as e:
        logger.error(f"Configuration error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analyze', methods=['POST'])
def analyze_frame():
    """Analyze uploaded frame for parking detection with boundary validation"""
    try:
        # Check if image data is provided
        if 'image' not in request.files and 'image_data' not in request.form:
            return jsonify({
                'success': False,
                'error': 'No image data provided'
            }), 400
        
        confidence_threshold = float(request.form.get('confidence', 0.6))
        image_width = request.form.get('image_width', type=int)
        image_height = request.form.get('image_height', type=int)
        
        # Handle file upload
        if 'image' in request.files:
            image_file = request.files['image']
            if image_file.filename == '':
                return jsonify({
                    'success': False,
                    'error': 'No image file selected'
                }), 400
            
            # Save uploaded file
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = f"frame_{timestamp}.jpg"
            image_path = os.path.join(detector.upload_dir, filename)
            image_file.save(image_path)
        
        # Handle base64 image data
        elif 'image_data' in request.form:
            image_data = request.form['image_data']
            
            # Remove data URL prefix if present
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            # Decode base64 image
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Get actual image dimensions if not provided
            if not image_width or not image_height:
                image_width, image_height = image.size
            
            # Save as temporary file
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = f"frame_{timestamp}.jpg"
            image_path = os.path.join(detector.upload_dir, filename)
            image.save(image_path, 'JPEG')
        
        # Analyze the image with bounds checking
        result = detector.analyze_image(
            image_path, 
            confidence_threshold=confidence_threshold,
            image_width=image_width,
            image_height=image_height
        )
        
        # Clean up temporary file
        try:
            if os.path.exists(image_path):
                os.remove(image_path)
        except:
            pass
        
        return jsonify(result)
            
    except Exception as e:
        logger.error(f"Analysis endpoint error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get current parking statistics"""
    try:
        stats = detector.get_current_stats()
        return jsonify({
            'success': True,
            'data': stats
        })
    except Exception as e:
        logger.error(f"Stats endpoint error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/report', methods=['GET'])
def generate_report():
    """Generate comprehensive parking report with quality metrics"""
    try:
        report = detector.generate_detailed_report()
        
        return jsonify({
            'success': True,
            'data': report
        })
        
    except Exception as e:
        logger.error(f"Report endpoint error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/bounds', methods=['POST'])
def set_detection_bounds():
    """Set or update detection boundary parameters"""
    try:
        data = request.get_json()
        
        if 'width' in data and 'height' in data:
            detector.set_image_bounds(data['width'], data['height'])
        
        config_updates = {}
        for key in ['boundary_margin', 'min_detection_area', 'max_detection_area', 'filter_outside_bounds']:
            if key in data:
                config_updates[key] = data[key]
        
        if config_updates:
            detector.update_detection_config(config_updates)
        
        return jsonify({
            'success': True,
            'bounds': detector.image_bounds,
            'config': detector.detection_config
        })
        
    except Exception as e:
        logger.error(f"Bounds endpoint error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Enhanced health check with system status"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'api_configured': detector.api_key is not None,
        'sdk_available': detector.use_sdk,
        'image_bounds_set': detector.image_bounds['valid'],
        'detection_config': detector.detection_config
    })

if __name__ == '__main__':
    print("🅿️" + "="*70)
    print("    IMPROVED SMART PARKING DETECTION - FLASK API SERVER")
    print("="*72)
    print("🌐 Starting Flask development server with enhanced accuracy...")
    print("📋 Available endpoints:")
    print("   GET  /                 - Main HTML interface")
    print("   POST /api/configure    - Configure API credentials & settings")
    print("   POST /api/analyze      - Analyze parking image with bounds checking")
    print("   GET  /api/stats        - Get current statistics")
    print("   GET  /api/report       - Generate comprehensive parking report")
    print("   POST /api/bounds       - Set detection boundary parameters")
    print("   GET  /api/health       - Enhanced health check")
    print("="*72)
    print("🎯 NEW FEATURES:")
    print("   • Accurate coordinate mapping and boundary detection")
    print("   • Out-of-bounds detection filtering")
    print("   • Enhanced validation with area and aspect ratio checks")
    print("   • Detailed quality metrics and reporting")
    print("   • Configurable detection parameters")
    print("="*72)
    
    # Create uploads directory
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
        print("📁 Created uploads directory")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)