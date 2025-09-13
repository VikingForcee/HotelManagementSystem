import cv2
import numpy as np
import os
import json
import pickle
from datetime import datetime
import threading
import time
from collections import defaultdict
import logging
import sys

# Check and install face_recognition with proper error handling
try:
    import face_recognition
except ImportError as e:
    print("Error importing face_recognition:")
    print(str(e))
    print("\nTrying to fix the installation...")
    import subprocess
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "face-recognition-models==0.3.0"])
        import face_recognition
        print("Successfully installed face_recognition_models!")
    except Exception as install_error:
        print(f"Installation failed: {install_error}")
        print("\nPlease run these commands manually:")
        print("pip uninstall face-recognition face-recognition-models -y")
        print("pip install cmake dlib")
        print("pip install face-recognition")
        print("pip install git+https://github.com/ageitgey/face_recognition_models")
        sys.exit(1)

class HotelVisitorTracker:
    def __init__(self):
        # Initialize logging first
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        self.staff_folder = "staff_faces"
        self.visitors_data_file = "visitors_data.pkl"
        self.log_file = "visitor_log.json"
        self.visitors_folder = "visitor_images"
        
        # Detection settings
        self.detection_threshold = 0.6
        self.frames_for_new_person = 15
        self.min_face_size = (50, 50)
        self.recognition_tolerance = 0.5
        
        # Tracking variables
        self.known_staff_encodings = []
        self.known_staff_names = []
        self.known_visitors = {}
        self.visitor_counter = 0
        self.frame_buffer = defaultdict(list)
        self.last_seen = defaultdict(float)
        self.detection_cooldown = 30  # seconds
        
        # Initialize directories and data
        self.setup_directories()
        self.load_staff_faces()
        self.load_visitors_data()
        
    def setup_directories(self):
        """Create necessary directories if they don't exist"""
        directories = [self.staff_folder, self.visitors_folder]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            
    def load_staff_faces(self):
        """Load and encode staff faces from the staff folder"""
        self.logger.info("Loading staff faces...")
        
        if not os.path.exists(self.staff_folder):
            self.logger.warning(f"Staff folder '{self.staff_folder}' not found. Create it and add staff images.")
            return
            
        for filename in os.listdir(self.staff_folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(self.staff_folder, filename)
                try:
                    # Load image
                    image = face_recognition.load_image_file(image_path)
                    # Get face encodings
                    encodings = face_recognition.face_encodings(image)
                    
                    if encodings:
                        # Use first face found
                        self.known_staff_encodings.append(encodings[0])
                        # Use filename (without extension) as name
                        name = os.path.splitext(filename)[0]
                        self.known_staff_names.append(name)
                        self.logger.info(f"Loaded staff face: {name}")
                    else:
                        self.logger.warning(f"No face found in {filename}")
                        
                except Exception as e:
                    self.logger.error(f"Error loading {filename}: {str(e)}")
                    
        self.logger.info(f"Loaded {len(self.known_staff_encodings)} staff faces")
        
    def load_visitors_data(self):
        """Load existing visitors data"""
        if os.path.exists(self.visitors_data_file):
            try:
                with open(self.visitors_data_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_visitors = data.get('visitors', {})
                    self.visitor_counter = data.get('counter', 0)
                self.logger.info(f"Loaded {len(self.known_visitors)} known visitors")
            except Exception as e:
                self.logger.error(f"Error loading visitors data: {str(e)}")
                
    def save_visitors_data(self):
        """Save visitors data to file"""
        try:
            data = {
                'visitors': self.known_visitors,
                'counter': self.visitor_counter
            }
            with open(self.visitors_data_file, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            self.logger.error(f"Error saving visitors data: {str(e)}")
            
    def log_visitor_entry(self, visitor_id, visit_type="new_visit"):
        """Log visitor entry to JSON file"""
        timestamp = datetime.now().isoformat()
        
        log_entry = {
            "visitor_id": visitor_id,
            "timestamp": timestamp,
            "visit_type": visit_type
        }
        
        # Load existing log
        logs = []
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r') as f:
                    logs = json.load(f)
            except:
                logs = []
                
        # Add new entry
        logs.append(log_entry)
        
        # Save updated log
        try:
            with open(self.log_file, 'w') as f:
                json.dump(logs, f, indent=2)
        except Exception as e:
            self.logger.error(f"Error saving log: {str(e)}")
            
    def save_visitor_images(self, visitor_id, frames):
        """Save visitor images for future reference"""
        visitor_dir = os.path.join(self.visitors_folder, f"visitor_{visitor_id}")
        os.makedirs(visitor_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for i, frame in enumerate(frames):
            filename = f"{timestamp}_{i+1}.jpg"
            filepath = os.path.join(visitor_dir, filename)
            cv2.imwrite(filepath, frame)
            
    def is_staff_member(self, face_encoding):
        """Check if the face belongs to a staff member"""
        if not self.known_staff_encodings:
            return False, None
            
        # Compare with known staff
        matches = face_recognition.compare_faces(
            self.known_staff_encodings, 
            face_encoding, 
            tolerance=self.recognition_tolerance
        )
        
        if True in matches:
            match_index = matches.index(True)
            return True, self.known_staff_names[match_index]
            
        return False, None
        
    def find_known_visitor(self, face_encoding):
        """Check if visitor is already known"""
        for visitor_id, visitor_data in self.known_visitors.items():
            stored_encoding = visitor_data['encoding']
            
            # Compare faces
            match = face_recognition.compare_faces(
                [stored_encoding], 
                face_encoding, 
                tolerance=self.recognition_tolerance
            )[0]
            
            if match:
                return visitor_id
                
        return None
        
    def process_new_visitor(self, face_encoding, face_frames):
        """Process a new visitor"""
        self.visitor_counter += 1
        visitor_id = f"V{self.visitor_counter:04d}"
        
        # Store visitor data
        self.known_visitors[visitor_id] = {
            'encoding': face_encoding,
            'first_seen': datetime.now().isoformat(),
            'visit_count': 1
        }
        
        # Save images
        self.save_visitor_images(visitor_id, face_frames)
        
        # Log entry
        self.log_visitor_entry(visitor_id, "new_visit")
        
        # Save data
        self.save_visitors_data()
        
        self.logger.info(f"New visitor registered: {visitor_id}")
        return visitor_id
        
    def process_returning_visitor(self, visitor_id):
        """Process a returning visitor"""
        # Update visit count
        self.known_visitors[visitor_id]['visit_count'] += 1
        self.known_visitors[visitor_id]['last_seen'] = datetime.now().isoformat()
        
        # Log entry
        self.log_visitor_entry(visitor_id, "revisit")
        
        # Save data
        self.save_visitors_data()
        
        self.logger.info(f"Returning visitor: {visitor_id}")
        
    def detect_and_process_faces(self, frame):
        """Detect faces in frame and process them"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Find faces
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        current_time = time.time()
        results = []
        
        for i, (face_encoding, face_location) in enumerate(zip(face_encodings, face_locations)):
            # Extract face region
            top, right, bottom, left = face_location
            face_img = frame[top:bottom, left:right]
            
            # Check minimum face size
            if face_img.shape[0] < self.min_face_size[0] or face_img.shape[1] < self.min_face_size[1]:
                continue
                
            # Check if it's a staff member
            is_staff, staff_name = self.is_staff_member(face_encoding)
            
            if is_staff:
                results.append({
                    'type': 'staff',
                    'name': staff_name,
                    'location': face_location
                })
                continue
                
            # Check if it's a known visitor
            visitor_id = self.find_known_visitor(face_encoding)
            
            if visitor_id:
                # Check cooldown period
                if current_time - self.last_seen[visitor_id] > self.detection_cooldown:
                    self.process_returning_visitor(visitor_id)
                    self.last_seen[visitor_id] = current_time
                    
                results.append({
                    'type': 'known_visitor',
                    'visitor_id': visitor_id,
                    'location': face_location
                })
            else:
                # New person detected
                face_key = f"unknown_{i}"
                self.frame_buffer[face_key].append(face_img.copy())
                
                # If we have enough frames, process as new visitor
                if len(self.frame_buffer[face_key]) >= self.frames_for_new_person:
                    visitor_id = self.process_new_visitor(
                        face_encoding, 
                        self.frame_buffer[face_key]
                    )
                    self.last_seen[visitor_id] = current_time
                    
                    # Clear buffer
                    del self.frame_buffer[face_key]
                    
                    results.append({
                        'type': 'new_visitor',
                        'visitor_id': visitor_id,
                        'location': face_location
                    })
                else:
                    results.append({
                        'type': 'processing',
                        'frames_collected': len(self.frame_buffer[face_key]),
                        'location': face_location
                    })
                    
        # Clean old frame buffers
        self.cleanup_frame_buffers()
        
        return results
        
    def cleanup_frame_buffers(self):
        """Clean up old frame buffers"""
        keys_to_delete = []
        for key, frames in self.frame_buffer.items():
            if len(frames) > self.frames_for_new_person * 2:  # Prevent memory issues
                keys_to_delete.append(key)
                
        for key in keys_to_delete:
            del self.frame_buffer[key]
            
    def draw_results(self, frame, results):
        """Draw detection results on frame"""
        for result in results:
            top, right, bottom, left = result['location']
            
            if result['type'] == 'staff':
                # Green box for staff
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, f"Staff: {result['name']}", 
                           (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                           
            elif result['type'] == 'known_visitor':
                # Blue box for known visitors
                cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2)
                visitor_data = self.known_visitors[result['visitor_id']]
                cv2.putText(frame, f"{result['visitor_id']} (Visit #{visitor_data['visit_count']})", 
                           (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                           
            elif result['type'] == 'new_visitor':
                # Red box for new visitors
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                cv2.putText(frame, f"NEW: {result['visitor_id']}", 
                           (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                           
            elif result['type'] == 'processing':
                # Yellow box for processing
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 255), 2)
                cv2.putText(frame, f"Processing... ({result['frames_collected']}/{self.frames_for_new_person})", 
                           (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                           
        return frame
        
    def run(self):
        """Main execution loop"""
        self.logger.info("Starting Hotel Visitor Tracking System...")
        self.logger.info("Controls: Press 'q' to quit, 's' to show statistics")

        # Try to initialize phone camera (DroidCam or USB webcam)
        camera_found = False
        cap = None

        # Use the full DroidCam video stream URL endpoint with /video
        droidcam_url = "http://192.168.29.6:4747/video"  # Replace with actual DroidCam URL
        camera_index = 2
        self.logger.info(f"Trying to connect to phone camera via DroidCam at {droidcam_url}...")
        try:
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                self.logger.warning("Failed to open DroidCam URL with FFMPEG, trying without backend...")
                cap.release()
                cap = cv2.VideoCapture(droidcam_url)  # Try without specifying backend
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    camera_found = True
                    self.logger.info("✓ Phone camera found via DroidCam URL")
                else:
                    self.logger.warning("Failed to read frame from DroidCam URL")
            else:
                self.logger.warning("Failed to open DroidCam URL")
        except Exception as e:
            self.logger.warning(f"DroidCam connection error: {str(e)}")

        # If DroidCam URL fails, try USB webcam indices (0, 1, 2)
        if not camera_found:
            self.logger.info("Trying USB webcam indices...")
            for i in range(3):  # Try cameras 0, 1, 2
                try:
                    temp_cap = cv2.VideoCapture(i)
                    if temp_cap.isOpened():
                        ret, frame = temp_cap.read()
                        if ret:
                            camera_found = True
                            cap = temp_cap  # Assign only when successful
                            self.logger.info(f"✓ Camera found at index {i} (possible USB camera)")
                            break
                    temp_cap.release()
                except Exception as e:
                    self.logger.warning(f"Error trying camera index {i}: {str(e)}")

        if not camera_found:
            self.logger.error("✗ No working camera found!")
            self.logger.error("Please check:")
            self.logger.error("1. DroidCam app is running on your phone and connected via USB or WiFi")
            self.logger.error("2. DroidCam client is installed and running on your laptop")
            self.logger.error("3. Correct DroidCam URL is specified (check phone app)")
            self.logger.error("4. USB debugging is enabled on your phone if using USB")
            self.logger.error("5. ffmpeg is installed for better stream handling")
            self.logger.error("6. No other applications are using the camera")
            return

        # Configure camera properties
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception as e:
            self.logger.warning(f"Error setting camera properties: {str(e)}")

        self.logger.info("System ready! Using phone camera as input.")

        try:
            frame_count = 0
            while True:
                try:
                    ret, frame = cap.read()
                except Exception as e:
                    self.logger.error(f"Camera read error: {str(e)}")
                    break

                if not ret:
                    self.logger.error("Failed to read from camera")
                    break

                frame_count += 1

                # Process every 3rd frame for better performance
                if frame_count % 3 == 0:
                    results = self.detect_and_process_faces(frame)
                else:
                    results = []

                # Draw results
                frame = self.draw_results(frame, results)

                # Add info text
                info_text = f"Staff: {len(self.known_staff_encodings)} | Visitors: {len(self.known_visitors)}"
                cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Add instructions
                cv2.putText(frame, "Press 'q' to quit, 's' for stats", (10, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Display frame
                cv2.imshow('Hotel Visitor Tracking System', frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.show_statistics()
                elif key == 27:  # ESC key
                    break

        except KeyboardInterrupt:
            self.logger.info("System interrupted by user")
        except Exception as e:
            self.logger.error(f"Unexpected error: {str(e)}")
        finally:
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            self.logger.info("System stopped successfully")
            print("\nThank you for using Hotel Visitor Tracking System!")

            
    def show_statistics(self):
        """Show current statistics"""
        print("\n" + "="*50)
        print("HOTEL VISITOR TRACKING STATISTICS")
        print("="*50)
        print(f"Staff members loaded: {len(self.known_staff_encodings)}")
        print(f"Total unique visitors: {len(self.known_visitors)}")
        
        if self.known_visitors:
            total_visits = sum(v['visit_count'] for v in self.known_visitors.values())
            print(f"Total visits recorded: {total_visits}")
            
            print("\nTop visitors:")
            sorted_visitors = sorted(
                self.known_visitors.items(), 
                key=lambda x: x[1]['visit_count'], 
                reverse=True
            )
            
            for i, (visitor_id, data) in enumerate(sorted_visitors[:5]):
                print(f"  {i+1}. {visitor_id}: {data['visit_count']} visits")
                
        print("="*50 + "\n")

def main():
    """Main function"""
    print("Hotel Visitor Tracking System")
    print("============================")
    print("Setup Instructions:")
    print("1. Create a 'staff_faces' folder and add staff photos (jpg/png)")
    print("2. Name staff photos with their names (e.g., 'john_smith.jpg')")
    print("3. Run the system and position camera at hotel entrance")
    print("4. Press 'q' to quit, 's' for statistics")
    print("\nStarting system in 3 seconds...")
    
    time.sleep(3)
    
    # Initialize and run tracker
    tracker = HotelVisitorTracker()
    tracker.run()

if __name__ == "__main__":
    main()