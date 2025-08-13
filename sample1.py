import cv2
import numpy as np
from roboflow import Roboflow
import requests
import json
from datetime import datetime
import os
import threading
import time
from sklearn.cluster import DBSCAN
import math
from collections import defaultdict

class ImprovedEnhancedParkingDetector:
    def __init__(self, api_key, model_id):
        """
        Improved Enhanced Parking Detection System with accurate coordinate mapping
        
        Args:
            api_key (str): Your Roboflow API key
            model_id (str): The model ID
        """
        self.api_key = api_key
        self.model_id = model_id
        
        # Try to initialize Roboflow model
        try:
            self.rf = Roboflow(api_key=api_key)
            self.model = self.rf.model(model_id)
            self.use_sdk = True
            print("✅ Roboflow SDK initialized successfully")
        except Exception as e:
            self.model = None
            self.use_sdk = False
            print(f"⚠️  SDK failed, using direct API calls: {e}")
        
        # Detection strategies
        self.detection_strategy = 'hybrid'
        self.parking_zones = []
        self.reference_frame = None
        
        # Enhanced detection configuration
        self.detection_config = {
            'confidence_threshold': 0.6,
            'boundary_margin': 20,
            'min_detection_area': 500,
            'max_detection_area': 100000,
            'aspect_ratio_range': (0.2, 5.0),
            'overlap_threshold': 0.3,
            'filter_outside_bounds': True,
            'validate_aspect_ratio': True,
            'validate_area': True
        }
        
        # Frame and display tracking
        self.frame_info = {
            'width': 0,
            'height': 0,
            'display_width': 0,
            'display_height': 0,
            'scale_x': 1.0,
            'scale_y': 1.0,
            'offset_x': 0,
            'offset_y': 0,
            'valid': False
        }
        
        # Traditional CV parameters
        self.min_contour_area = 500
        self.max_contour_area = 50000
        self.parking_space_width_range = (50, 200)
        self.parking_space_height_range = (80, 300)
        
        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True
        )
        
        # Detection variables
        self.occupied_count = 0
        self.empty_count = 0
        self.total_slots = 0
        self.out_of_bounds_count = 0
        self.last_detection_time = None
        self.detection_interval = 2.0
        self.last_analysis_time = 0
        
        # Enhanced detection results
        self.detection_results = {
            'all_detections': [],
            'valid_detections': [],
            'filtered_detections': [],
            'validation_stats': {},
            'quality_metrics': {}
        }
        
        # Camera and display variables
        self.cap = None
        self.is_running = False
        self.analysis_result = None
        self.analysis_lock = threading.Lock()
        
        # Display settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2

    def update_detection_config(self, **kwargs):
        """Update detection configuration parameters"""
        self.detection_config.update(kwargs)
        print(f"🔧 Detection config updated: {kwargs}")

    def set_frame_info(self, frame_width, frame_height, display_width=None, display_height=None):
        """
        Set frame and display information for accurate coordinate mapping
        
        Args:
            frame_width (int): Original frame width
            frame_height (int): Original frame height  
            display_width (int): Display width (optional)
            display_height (int): Display height (optional)
        """
        self.frame_info.update({
            'width': frame_width,
            'height': frame_height,
            'display_width': display_width or frame_width,
            'display_height': display_height or frame_height,
            'scale_x': (display_width or frame_width) / frame_width,
            'scale_y': (display_height or frame_height) / frame_height,
            'valid': True
        })
        print(f"📐 Frame info updated: {frame_width}x{frame_height} -> {self.frame_info['display_width']}x{self.frame_info['display_height']}")

    def is_detection_in_bounds(self, detection):
        """
        Check if detection is within frame bounds with improved validation
        
        Args:
            detection (dict): Detection with x, y, width, height coordinates
            
        Returns:
            tuple: (is_valid, validation_reason)
        """
        if not self.detection_config['filter_outside_bounds']:
            return True, "Filtering disabled"
            
        if not self.frame_info['valid']:
            return True, "No frame bounds set"
        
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
        
        # Get frame bounds with margin
        margin = self.detection_config['boundary_margin']
        frame_width = self.frame_info['width']
        frame_height = self.frame_info['height']
        
        # Boundary validation
        if left < -margin:
            return False, "Left boundary exceeded"
        if right > frame_width + margin:
            return False, "Right boundary exceeded"
        if top < -margin:
            return False, "Top boundary exceeded"
        if bottom > frame_height + margin:
            return False, "Bottom boundary exceeded"
        
        # Area validation
        if self.detection_config['validate_area']:
            area = width * height
            if area < self.detection_config['min_detection_area']:
                return False, f"Area too small ({area:.0f} < {self.detection_config['min_detection_area']})"
            if area > self.detection_config['max_detection_area']:
                return False, f"Area too large ({area:.0f} > {self.detection_config['max_detection_area']})"
        
        # Aspect ratio validation
        if self.detection_config['validate_aspect_ratio'] and height > 0:
            aspect_ratio = width / height
            min_ar, max_ar = self.detection_config['aspect_ratio_range']
            if aspect_ratio < min_ar or aspect_ratio > max_ar:
                return False, f"Invalid aspect ratio ({aspect_ratio:.2f} not in {min_ar}-{max_ar})"
        
        return True, "Valid detection"

    def process_raw_detections(self, raw_detections, confidence_threshold):
        """
        Process raw detections with comprehensive validation and filtering
        
        Args:
            raw_detections (list): Raw detection results
            confidence_threshold (float): Minimum confidence threshold
            
        Returns:
            dict: Processed detection results
        """
        all_detections = []
        valid_detections = []
        occupied_count = 0
        empty_count = 0
        out_of_bounds_count = 0
        
        validation_stats = defaultdict(int)
        
        for detection in raw_detections:
            if detection.get('confidence', 0) < confidence_threshold:
                validation_stats['low_confidence'] += 1
                continue
            
            # Standardize detection format
            processed_detection = {
                'class': detection.get('class', 'unknown'),
                'confidence': detection.get('confidence', 0),
                'x': detection.get('x', 0),
                'y': detection.get('y', 0),
                'width': detection.get('width', 0),
                'height': detection.get('height', 0),
                'area': detection.get('width', 0) * detection.get('height', 0)
            }
            
            # Classify detection status
            class_name = processed_detection['class'].lower()
            if any(keyword in class_name for keyword in ['occupied', 'full', 'taken', 'car', 'vehicle', 'busy']):
                processed_detection['status'] = 'occupied'
                processed_detection['color'] = (0, 0, 255)  # Red
            elif any(keyword in class_name for keyword in ['empty', 'free', 'available', 'vacant', 'open']):
                processed_detection['status'] = 'empty'
                processed_detection['color'] = (0, 255, 0)  # Green
            else:
                processed_detection['status'] = 'unknown'
                processed_detection['color'] = (0, 255, 255)  # Yellow
            
            # Validate detection
            is_valid, validation_reason = self.is_detection_in_bounds(processed_detection)
            processed_detection['is_valid'] = is_valid
            processed_detection['validation_reason'] = validation_reason
            processed_detection['detection_method'] = 'roboflow'
            
            all_detections.append(processed_detection)
            
            if is_valid:
                valid_detections.append(processed_detection)
                if processed_detection['status'] == 'occupied':
                    occupied_count += 1
                elif processed_detection['status'] == 'empty':
                    empty_count += 1
            else:
                out_of_bounds_count += 1
                validation_stats[validation_reason.split(' ')[0].lower()] += 1
        
        # Remove overlapping detections from valid detections
        filtered_detections = self._remove_overlapping_detections(valid_detections)
        
        # Recalculate counts after filtering
        final_occupied = sum(1 for d in filtered_detections if d['status'] == 'occupied')
        final_empty = sum(1 for d in filtered_detections if d['status'] == 'empty')
        
        return {
            'all_detections': all_detections,
            'valid_detections': valid_detections,
            'filtered_detections': filtered_detections,
            'occupied_count': final_occupied,
            'empty_count': final_empty,
            'out_of_bounds_count': out_of_bounds_count,
            'validation_stats': dict(validation_stats),
            'quality_metrics': {
                'total_raw': len(raw_detections),
                'passed_confidence': len(all_detections),
                'passed_validation': len(valid_detections),
                'final_count': len(filtered_detections),
                'validation_rate': len(valid_detections) / len(all_detections) * 100 if all_detections else 0,
                'overlap_filtered': len(valid_detections) - len(filtered_detections)
            }
        }

    def roboflow_detection(self, frame, confidence_threshold):
        """Enhanced Roboflow detection with comprehensive post-processing"""
        try:
            # Update frame info if not set
            if not self.frame_info['valid']:
                self.set_frame_info(frame.shape[1], frame.shape[0])
            
            # Save temporary frame
            temp_path = "temp_parking_frame.jpg"
            cv2.imwrite(temp_path, frame)
            
            # Make prediction
            predictions_data = None
            
            if self.use_sdk and self.model:
                try:
                    prediction = self.model.predict(temp_path, confidence=confidence_threshold)
                    predictions_data = prediction.json() if hasattr(prediction, 'json') else prediction
                except Exception as e:
                    print(f"SDK prediction failed: {e}")
                    predictions_data = self._make_api_prediction(temp_path, confidence_threshold)
            else:
                predictions_data = self._make_api_prediction(temp_path, confidence_threshold)
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if not predictions_data or 'predictions' not in predictions_data:
                return {
                    'detections': [], 
                    'occupied': 0, 
                    'empty': 0, 
                    'total': 0, 
                    'method': 'roboflow',
                    'out_of_bounds': 0,
                    'quality_metrics': {}
                }
            
            # Process predictions with enhanced validation
            results = self.process_raw_detections(predictions_data['predictions'], confidence_threshold)
            
            # Store results for analysis
            with self.analysis_lock:
                self.detection_results = results
                self.out_of_bounds_count = results['out_of_bounds_count']
            
            return {
                'detections': results['filtered_detections'],
                'all_detections': results['all_detections'],
                'occupied': results['occupied_count'],
                'empty': results['empty_count'],
                'total': results['occupied_count'] + results['empty_count'],
                'out_of_bounds': results['out_of_bounds_count'],
                'method': 'roboflow_enhanced',
                'quality_metrics': results['quality_metrics'],
                'validation_stats': results['validation_stats']
            }
            
        except Exception as e:
            print(f"Enhanced Roboflow detection error: {e}")
            return {
                'detections': [], 
                'occupied': 0, 
                'empty': 0, 
                'total': 0, 
                'method': 'roboflow_enhanced',
                'out_of_bounds': 0,
                'error': str(e)
            }

    def _remove_overlapping_detections(self, predictions, overlap_threshold=None):
        """Remove overlapping detections using Non-Maximum Suppression"""
        if overlap_threshold is None:
            overlap_threshold = self.detection_config['overlap_threshold']
            
        if len(predictions) <= 1:
            return predictions
        
        # Convert to format suitable for NMS
        boxes = []
        scores = []
        
        for pred in predictions:
            x = pred.get('x', 0)
            y = pred.get('y', 0)
            w = pred.get('width', 0)
            h = pred.get('height', 0)
            
            x1 = x - w/2
            y1 = y - h/2
            x2 = x + w/2
            y2 = y + h/2
            
            boxes.append([x1, y1, x2, y2])
            scores.append(pred['confidence'])
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(boxes, scores, 0.5, overlap_threshold)
        
        if len(indices) > 0:
            indices = indices.flatten()
            return [predictions[i] for i in indices]
        else:
            return []

    def _make_api_prediction(self, image_path, confidence_threshold):
        """Make prediction using direct API call"""
        try:
            api_url = f"https://detect.roboflow.com/{self.model_id}?api_key={self.api_key}&confidence={confidence_threshold}"
            
            with open(image_path, 'rb') as image_file:
                response = requests.post(api_url, files={'file': image_file})
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"API request failed with status code: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"API prediction failed: {e}")
            return None

    def analyze_frame(self, frame, confidence_threshold=0.6):
        """Analyze frame using enhanced detection with validation"""
        # Update confidence threshold in config
        self.detection_config['confidence_threshold'] = confidence_threshold
        
        if self.detection_strategy == 'roboflow' or self.detection_strategy == 'hybrid':
            return self.roboflow_detection(frame, confidence_threshold)
        elif self.detection_strategy == 'traditional':
            return self.traditional_parking_detection(frame)
        else:
            return self.roboflow_detection(frame, confidence_threshold)

    def traditional_parking_detection(self, frame):
        """Traditional computer vision approach (simplified for brevity)"""
        # This is a placeholder - the original implementation would be enhanced similarly
        return {
            'detections': [],
            'occupied': 0,
            'empty': 0,
            'total': 0,
            'method': 'traditional',
            'out_of_bounds': 0
        }

    def start_detection(self, camera_index=0, confidence_threshold=0.6, 
                       window_name="Improved Enhanced Parking Detection"):
        """Start improved real-time parking detection with accuracy enhancements"""
        print(f"🚀 Starting improved enhanced parking detection...")
        print(f"🎯 Detection Strategy: {self.detection_strategy}")
        print(f"📹 Camera Index: {camera_index}")
        print(f"🔍 Confidence Threshold: {confidence_threshold}")
        print(f"🛡️  Boundary Filtering: {'Enabled' if self.detection_config['filter_outside_bounds'] else 'Disabled'}")
        
        # Initialize camera
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        # Set camera properties and get actual frame size
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Get actual frame dimensions
        ret, test_frame = self.cap.read()
        if ret:
            self.set_frame_info(test_frame.shape[1], test_frame.shape[0])
        
        self.is_running = True
        paused = False
        
        print("\n🎮 IMPROVED ENHANCED CONTROLS:")
        print("   Q - Quit")
        print("   S - Save screenshot")
        print("   R - Save analysis report")
        print("   SPACE - Pause/Resume")
        print("   B - Toggle boundary filtering")
        print("   1 - Switch to Roboflow detection")
        print("   2 - Switch to Traditional detection")
        print("   3 - Switch to Hybrid detection")
        print("   + - Increase confidence threshold")
        print("   - - Decrease confidence threshold")
        print("   I - Show detection info")
        
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Error: Could not read frame")
                    break
                
                current_time = time.time()
                
                # Analyze frame
                if not paused and (current_time - self.last_analysis_time) >= self.detection_interval:
                    result = self.analyze_frame(frame, confidence_threshold)
                    
                    with self.analysis_lock:
                        self.analysis_result = result
                        self.occupied_count = result['occupied']
                        self.empty_count = result['empty']
                        self.total_slots = result['total']
                        self.out_of_bounds_count = result.get('out_of_bounds', 0)
                        self.last_detection_time = datetime.now()
                    
                    self.last_analysis_time = current_time
                
                # Draw results with enhanced visualization
                display_frame = self.draw_enhanced_detections(frame)
                display_frame = self.draw_enhanced_info_panel(display_frame)
                
                if paused:
                    cv2.putText(display_frame, "PAUSED - Press SPACE to resume", 
                              (display_frame.shape[1]//2 - 150, 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                
                cv2.imshow(window_name, display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    break
                elif key == ord('s'):
                    self._save_screenshot(display_frame)
                elif key == ord('r'):
                    self._save_enhanced_analysis_report()
                elif key == ord(' '):
                    paused = not paused
                elif key == ord('b'):
                    self.detection_config['filter_outside_bounds'] = not self.detection_config['filter_outside_bounds']
                    status = "Enabled" if self.detection_config['filter_outside_bounds'] else "Disabled"
                    print(f"🛡️ Boundary filtering: {status}")
                elif key == ord('1'):
                    self.detection_strategy = 'roboflow'
                    print(f"🎯 Detection strategy: {self.detection_strategy}")
                elif key == ord('2'):
                    self.detection_strategy = 'traditional'
                    print(f"🎯 Detection strategy: {self.detection_strategy}")
                elif key == ord('3'):
                    self.detection_strategy = 'hybrid'
                    print(f"🎯 Detection strategy: {self.detection_strategy}")
                elif key == ord('+') or key == ord('='):
                    confidence_threshold = min(1.0, confidence_threshold + 0.1)
                    print(f"🎯 Confidence threshold: {confidence_threshold:.1f}")
                elif key == ord('-'):
                    confidence_threshold = max(0.1, confidence_threshold - 0.1)
                    print(f"🎯 Confidence threshold: {confidence_threshold:.1f}")
                elif key == ord('i'):
                    self._show_detection_info()
                
        except KeyboardInterrupt:
            print("\n⌨️  Keyboard interrupt received")
        except Exception as e:
            print(f"❌ Error during detection: {e}")
        finally:
            self._cleanup()

    def draw_enhanced_detections(self, frame):
        """Draw enhanced detection visualization with validation indicators"""
        if not self.analysis_result:
            return frame
        
        with self.analysis_lock:
            # Draw all detections (including out-of-bounds) if available
            all_detections = self.analysis_result.get('all_detections', self.analysis_result.get('detections', []))
            method = self.analysis_result.get('method', 'unknown')
        
        for detection in all_detections:
            # Get detection coordinates
            x = int(detection['x'] - detection['width'] / 2)
            y = int(detection['y'] - detection['height'] / 2)
            w = int(detection['width'])
            h = int(detection['height'])
            
            # Determine drawing style based on validation
            is_valid = detection.get('is_valid', True)
            color = detection.get('color', (255, 255, 255))
            
            if isinstance(color, tuple) and len(color) == 3:
                color = color  # Already BGR
            else:
                color = (255, 255, 255)  # Default white
            
            # Adjust alpha and line width for invalid detections
            line_width = 3 if is_valid else 1
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, line_width)
            
            # Enhanced label with validation info
            confidence_pct = int(detection['confidence'] * 100)
            label = f"{detection['class']} ({confidence_pct}%)"
            
            if not is_valid:
                label += " [FILTERED]"
                validation_reason = detection.get('validation_reason', 'Invalid')
                # Draw validation reason
                cv2.putText(frame, validation_reason, (x, y + h + 15), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            
            # Draw label background
            label_size = cv2.getTextSize(label, self.font, 0.5, 1)[0]
            label_bg_color = color if is_valid else (100, 100, 100)
            cv2.rectangle(frame, (x, y - 25), (x + label_size[0] + 10, y), label_bg_color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x + 5, y - 5), self.font, 0.5, (255, 255, 255), 1)
        
        # Draw frame boundary if boundary filtering is enabled
        if self.detection_config['filter_outside_bounds'] and self.frame_info['valid']:
            margin = self.detection_config['boundary_margin']
            cv2.rectangle(frame, (margin, margin), 
                         (self.frame_info['width'] - margin, self.frame_info['height'] - margin), 
                         (255, 255, 0), 2)
            cv2.putText(frame, "Detection Boundary", (margin + 5, margin + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        return frame

    def draw_enhanced_info_panel(self, frame):
        """Draw enhanced information panel with quality metrics"""
        overlay = frame.copy()
        panel_height = 320  # Increased height for more info
        cv2.rectangle(overlay, (10, 10), (600, panel_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        with self.analysis_lock:
            if self.analysis_result:
                result = self.analysis_result
                method = result.get('method', 'unknown')
                quality_metrics = result.get('quality_metrics', {})
                
                status_color = (0, 255, 0) if result['empty'] > 0 else (0, 0, 255)
                status_text = "AVAILABLE" if result['empty'] > 0 else "FULL"
                
                info_lines = [
                    (f"🅿️  IMPROVED ENHANCED PARKING SYSTEM", (255, 255, 255)),
                    (f"Strategy: {self.detection_strategy.upper()} | Method: {method.upper()}", (200, 200, 200)),
                    (f"Status: {status_text}", status_color),
                    (f"Total Valid Slots: {result['total']}", (255, 255, 255)),
                    (f"Occupied: {result['occupied']} | Available: {result['empty']}", (255, 255, 255)),
                    (f"Occupancy: {(result['occupied']/result['total']*100) if result['total'] > 0 else 0:.1f}%", (0, 255, 255)),
                    (f"Out of Bounds: {result.get('out_of_bounds', 0)}", (255, 165, 0)),
                    (f"", (255, 255, 255)),  # Spacer
                    (f"📊 QUALITY METRICS", (100, 255, 100)),
                ]
                
                # Add quality metrics if available
                if quality_metrics:
                    info_lines.extend([
                        (f"Raw Detections: {quality_metrics.get('total_raw', 0)}", (200, 200, 200)),
                        (f"Passed Confidence: {quality_metrics.get('passed_confidence', 0)}", (200, 200, 200)),
                        (f"Passed Validation: {quality_metrics.get('passed_validation', 0)}", (200, 200, 200)),
                        (f"Final Count: {quality_metrics.get('final_count', 0)}", (200, 200, 200)),
                        (f"Validation Rate: {quality_metrics.get('validation_rate', 0):.1f}%", (200, 200, 200)),
                        (f"Overlap Filtered: {quality_metrics.get('overlap_filtered', 0)}", (200, 200, 200))
                    ])
                
                info_lines.extend([
                    (f"", (255, 255, 255)),  # Spacer
                    (f"🔧 CONFIG", (255, 255, 100)),
                    (f"Boundary Filter: {'ON' if self.detection_config['filter_outside_bounds'] else 'OFF'}", (255, 255, 100)),
                    (f"Confidence: {self.detection_config['confidence_threshold']:.1f}", (255, 255, 100)),
                    (f"Frame: {self.frame_info['width']}x{self.frame_info['height']}", (255, 255, 100)),
                    (f"Last Update: {self.last_detection_time.strftime('%H:%M:%S') if self.last_detection_time else 'Never'}", (255, 255, 255))
                ])
            else:
                info_lines = [
                    (f"🅿️  IMPROVED ENHANCED PARKING SYSTEM", (255, 255, 255)),
                    (f"Status: Initializing...", (255, 255, 0)),
                    (f"Frame: {self.frame_info['width']}x{self.frame_info['height']}", (255, 255, 100))
                ]
        
        # Draw info lines
        y_offset = 35
        for line_text, color in info_lines:
            cv2.putText(frame, line_text, (20, y_offset), self.font, 0.5, color, 1)
            y_offset += 18
        
        return frame

    def _show_detection_info(self):
        """Show detailed detection information in console"""
        with self.analysis_lock:
            if hasattr(self, 'detection_results'):
                results = self.detection_results
                print("\n" + "="*60)
                print("📊 DETAILED DETECTION ANALYSIS")
                print("="*60)
                print(f"Total Raw Detections: {len(results.get('all_detections', []))}")
                print(f"Valid Detections: {len(results.get('valid_detections', []))}")
                print(f"Final Filtered: {len(results.get('filtered_detections', []))}")
                print(f"Out of Bounds: {results.get('out_of_bounds_count', 0)}")
                print("\nValidation Statistics:")
                for reason, count in results.get('validation_stats', {}).items():
                    print(f"  {reason}: {count}")
                print("\nQuality Metrics:")
                for metric, value in results.get('quality_metrics', {}).items():
                    print(f"  {metric}: {value}")
                print("="*60)

    def _save_enhanced_analysis_report(self):
        """Save enhanced analysis report with quality metrics"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"enhanced_parking_report_{timestamp}.json"
        
        with self.analysis_lock:
            report_data = {
                'timestamp': datetime.now().isoformat(),
                'system_info': {
                    'detection_strategy': self.detection_strategy,
                    'api_configured': self.api_key is not None,
                    'sdk_available': self.use_sdk,
                    'frame_info': self.frame_info,
                    'detection_config': self.detection_config
                },
                'current_analysis': self.analysis_result,
                'detection_results': getattr(self, 'detection_results', {}),
                'statistics': {
                    'total_slots': self.total_slots,
                    'occupied_slots': self.occupied_count,
                    'empty_slots': self.empty_count,
                    'out_of_bounds_count': self.out_of_bounds_count,
                    'occupancy_rate': (self.occupied_count / self.total_slots * 100) if self.total_slots > 0 else 0
                }
            }
        
        try:
            with open(filename, 'w') as f:
                json.dump(report_data, f, indent=2, default=str)
            print(f"📄 Enhanced analysis report saved: {filename}")
        except Exception as e:
            print(f"❌ Error saving report: {e}")

    def _save_screenshot(self, frame):
        """Save screenshot with timestamp"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"parking_screenshot_{timestamp}.jpg"
        
        try:
            cv2.imwrite(filename, frame)
            print(f"📸 Screenshot saved: {filename}")
        except Exception as e:
            print(f"❌ Error saving screenshot: {e}")

    def _cleanup(self):
        """Enhanced cleanup with detailed logging"""
        print("\n🧹 Cleaning up...")
        
        self.is_running = False
        
        if self.cap:
            self.cap.release()
            print("📹 Camera released")
        
        cv2.destroyAllWindows()
        print("🖼️  Windows closed")
        
        # Show final statistics
        print(f"\n📊 Final Statistics:")
        print(f"   Total Slots Detected: {self.total_slots}")
        print(f"   Occupied: {self.occupied_count}")
        print(f"   Available: {self.empty_count}")
        print(f"   Out of Bounds: {self.out_of_bounds_count}")
        print(f"   Occupancy Rate: {(self.occupied_count / self.total_slots * 100) if self.total_slots > 0 else 0:.1f}%")
        print("✅ Cleanup complete")

# Example usage
if __name__ == "__main__":
    print("🅿️" + "="*70)
    print("    IMPROVED ENHANCED PARKING DETECTION SYSTEM")
    print("="*72)
    print("🚀 Initializing improved parking detection with enhanced accuracy...")
    
    # Configuration
    API_KEY = "your_roboflow_api_key_here"  # Replace with your actual API key
    MODEL_ID = "your_model_id_here"  # Replace with your actual model ID
    
    if API_KEY == "your_roboflow_api_key_here" or MODEL_ID == "your_model_id_here":
        print("❌ Please configure your API_KEY and MODEL_ID in the code")
        print("   1. Sign up at https://roboflow.com")
        print("   2. Create or use an existing parking detection model")
        print("   3. Get your API key from your account settings")
        print("   4. Update the API_KEY and MODEL_ID variables above")
        exit(1)
    
    try:
        # Initialize detector
        detector = ImprovedEnhancedParkingDetector(API_KEY, MODEL_ID)
        
        # Configure detection parameters
        detector.update_detection_config(
            confidence_threshold=0.6,
            filter_outside_bounds=True,
            boundary_margin=20,
            min_detection_area=500,
            max_detection_area=100000,
            aspect_ratio_range=(0.2, 5.0),
            validate_aspect_ratio=True,
            validate_area=True
        )
        
        print("✅ Detector initialized successfully")
        print("\n🎯 Enhanced Features Enabled:")
        print("   • Accurate coordinate mapping and boundary validation")
        print("   • Out-of-bounds detection filtering with configurable margins")
        print("   • Area and aspect ratio validation")
        print("   • Non-maximum suppression for overlap removal")
        print("   • Real-time quality metrics and validation statistics")
        print("   • Enhanced visualization with validation indicators")
        print("   • Comprehensive reporting with quality analysis")
        print("\n🎮 Press any key to start detection (or Ctrl+C to cancel)")
        input()
        
        # Start detection with enhanced parameters
        detector.start_detection(
            camera_index=0,  # Use 0 for default camera, or try 1, 2 for other cameras
            confidence_threshold=0.6,
            window_name="Improved Enhanced Parking Detection"
        )
        
    except KeyboardInterrupt:
        print("\n⌨️  Cancelled by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n🔧 Troubleshooting tips:")
        print("   • Check your internet connection")
        print("   • Verify your API key and model ID are correct")
        print("   • Make sure your camera is not being used by another application")
        print("   • Try a different camera index (0, 1, 2...)")
    
    print("\n👋 Thank you for using the Improved Enhanced Parking Detection System!")