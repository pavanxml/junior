import cv2
import pytesseract
import pyttsx3
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import threading
import time
import numpy as np
import queue
import os

# Set path to tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class TextReaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Text Reader")
        self.root.geometry("1200x850")
        
        # Initialize engine
        self.engine = None
        self.init_tts_engine()
        self.cap = None
        self.is_camera_on = False
        self.current_frame = None
        self.freeze_frame = False
        self.frozen_frame = None
        self.last_scan_time = 0
        self.scan_cooldown = 1  # Reduced cooldown for better responsiveness
        self.photo_image = None  # To prevent garbage collection
        self.speech_queue = queue.Queue()
        self.speaking = False
        self.debug_mode = False
        self.auto_scan_enabled = False
        self.last_text = ""  # Store last detected text to avoid repetition
        self.confidence_threshold = 30  # Minimum confidence for text detection
        
        # Configure styles
        self.configure_styles()
        
        # Create GUI
        self.create_widgets()
        
        # Start speech handler
        self.check_speech_queue()
        
    def init_tts_engine(self):
        try:
            self.engine = pyttsx3.init()
            # Set default voice properties
            voices = self.engine.getProperty('voices')
            if voices:
                self.engine.setProperty('voice', voices[0].id)  # First available voice
            self.engine.setProperty('rate', 150)  # Normal speech speed
        except Exception as e:
            messagebox.showerror("TTS Error", f"Could not initialize speech engine: {str(e)}")
            self.engine = None
        
    def configure_styles(self):
        style = ttk.Style()
        style.configure('TFrame', background='#f0f0f0')
        style.configure('TLabel', background='#f0f0f0')
        style.configure('TButton', font=('Arial', 10), padding=5)
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'))
        style.configure('Status.TLabel', font=('Arial', 9), background='#e0e0e0')
        
    def create_widgets(self):
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel (camera/image)
        left_frame = ttk.Frame(main_frame, width=650)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Camera/Image display
        self.display_frame = ttk.LabelFrame(left_frame, text="Camera/Image View")
        self.display_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.video_label = ttk.Label(self.display_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Controls frame
        controls_frame = ttk.Frame(left_frame)
        controls_frame.pack(fill=tk.X, pady=5)
        
        # First row of controls
        controls_row1 = ttk.Frame(controls_frame)
        controls_row1.pack(fill=tk.X, pady=2)
        
        self.camera_btn = ttk.Button(controls_row1, text="Start Camera", command=self.toggle_camera)
        self.camera_btn.pack(side=tk.LEFT, padx=5)
        
        self.freeze_btn = ttk.Button(controls_row1, text="Freeze Frame", command=self.toggle_freeze_frame, state=tk.DISABLED)
        self.freeze_btn.pack(side=tk.LEFT, padx=5)
        
        self.upload_btn = ttk.Button(controls_row1, text="Upload Image", command=self.upload_image)
        self.upload_btn.pack(side=tk.LEFT, padx=5)
        
        self.scan_btn = ttk.Button(controls_row1, text="Scan Now", command=self.scan_text, state=tk.DISABLED)
        self.scan_btn.pack(side=tk.LEFT, padx=5)
        
        # Second row of controls
        controls_row2 = ttk.Frame(controls_frame)
        controls_row2.pack(fill=tk.X, pady=2)
        
        self.auto_scan_var = tk.IntVar(value=0)
        self.auto_scan_check = ttk.Checkbutton(controls_row2, text="Auto Scan", 
                                               variable=self.auto_scan_var, 
                                               command=self.toggle_auto_scan)
        self.auto_scan_check.pack(side=tk.LEFT, padx=5)
        
        self.speak_btn = ttk.Button(controls_row2, text="Speak Text", command=self.queue_speech, state=tk.DISABLED)
        self.speak_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_btn = ttk.Button(controls_row2, text="Save Image", command=self.save_image, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=5)
        
        self.clear_btn = ttk.Button(controls_row2, text="Clear Text", command=self.clear_text)
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Right panel (text display)
        right_frame = ttk.Frame(main_frame, width=450)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Text display
        self.text_frame = ttk.LabelFrame(right_frame, text="Detected Text")
        self.text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.text_display = tk.Text(self.text_frame, wrap=tk.WORD, font=('Arial', 12))
        self.text_display.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.text_display.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.text_display.yview)
        
        # Confidence display
        conf_frame = ttk.Frame(right_frame)
        conf_frame.pack(fill=tk.X, pady=(5, 10))
        
        self.confidence_var = tk.StringVar()
        self.confidence_var.set("Confidence: --")
        ttk.Label(conf_frame, textvariable=self.confidence_var).pack(anchor=tk.W)
        
        # Text processing options
        options_frame = ttk.LabelFrame(right_frame, text="Processing Options")
        options_frame.pack(fill=tk.X, pady=(5, 10))
        
        self.preprocess_var = tk.IntVar(value=1)
        ttk.Checkbutton(options_frame, text="Enhanced Processing", variable=self.preprocess_var).pack(anchor=tk.W, padx=5)
        
        self.debug_var = tk.IntVar(value=0)
        ttk.Checkbutton(options_frame, text="Debug Mode", variable=self.debug_var).pack(anchor=tk.W, padx=5)
        
        # OCR Language selection
        lang_frame = ttk.Frame(options_frame)
        lang_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(lang_frame, text="Language:").pack(side=tk.LEFT)
        
        self.language_var = tk.StringVar(value="eng")
        lang_combo = ttk.Combobox(lang_frame, textvariable=self.language_var, 
                                 values=["eng", "eng+fra", "eng+spa", "eng+deu"], 
                                 state="readonly", width=15)
        lang_combo.pack(side=tk.LEFT, padx=(5, 0))
        
        # Confidence threshold
        threshold_frame = ttk.Frame(options_frame)
        threshold_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(threshold_frame, text="Min Confidence:").pack(side=tk.LEFT)
        
        self.conf_threshold_var = tk.IntVar(value=30)
        conf_scale = ttk.Scale(threshold_frame, from_=0, to=100, variable=self.conf_threshold_var,
                              orient=tk.HORIZONTAL, length=150)
        conf_scale.pack(side=tk.LEFT, padx=(5, 0))
        
        # Voice options
        voice_frame = ttk.LabelFrame(right_frame, text="Voice Options")
        voice_frame.pack(fill=tk.X, pady=(5, 0))
        
        speed_frame = ttk.Frame(voice_frame)
        speed_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(speed_frame, text="Speech Speed:").pack(side=tk.LEFT)
        
        self.voice_speed = tk.IntVar(value=150)
        speed_scale = ttk.Scale(speed_frame, from_=100, to=250, variable=self.voice_speed, 
                               command=lambda s: self.set_voice_speed(), 
                               orient=tk.HORIZONTAL, length=150)
        speed_scale.pack(side=tk.LEFT, padx=(5, 0))
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        self.status_bar = ttk.Label(self.root, textvariable=self.status_var, style='Status.TLabel')
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        
    def toggle_auto_scan(self):
        self.auto_scan_enabled = self.auto_scan_var.get()
        if self.auto_scan_enabled:
            self.status_var.set("Auto scan enabled")
        else:
            self.status_var.set("Auto scan disabled")
        
    def toggle_camera(self):
        if self.is_camera_on:
            self.stop_camera()
        else:
            self.start_camera()
    
    def start_camera(self):
        # Try different camera backends for better compatibility
        for backend in [cv2.CAP_DSHOW, cv2.CAP_V4L2, cv2.CAP_ANY]:
            try:
                self.cap = cv2.VideoCapture(0, backend)
                if self.cap.isOpened():
                    break
                self.cap.release()
            except:
                continue
        
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open camera")
            return
            
        # Set camera properties for better quality
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        
        self.camera_btn.config(text="Stop Camera")
        self.freeze_btn.config(state=tk.NORMAL)
        self.scan_btn.config(state=tk.NORMAL)
        self.save_btn.config(state=tk.NORMAL)
        self.is_camera_on = True
        self.status_var.set("Camera started - Position text clearly in view")
        
        # Start video feed
        self.update_video_feed()
    
    def stop_camera(self):
        if self.cap:
            self.cap.release()
        self.camera_btn.config(text="Start Camera")
        self.freeze_btn.config(state=tk.DISABLED)
        self.scan_btn.config(state=tk.DISABLED)
        self.save_btn.config(state=tk.DISABLED)
        self.is_camera_on = False
        self.freeze_frame = False
        self.frozen_frame = None
        self.auto_scan_enabled = False
        self.auto_scan_var.set(0)
        self.video_label.config(image='')
        self.status_var.set("Camera stopped")
    
    def toggle_freeze_frame(self):
        self.freeze_frame = not self.freeze_frame
        if self.freeze_frame and self.current_frame is not None:
            self.frozen_frame = self.current_frame.copy()
            self.freeze_btn.config(text="Unfreeze")
            self.status_var.set("Frame frozen - ready for scanning")
            
            # Display the frozen frame
            cv2image = cv2.cvtColor(self.frozen_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            img.thumbnail((650, 550))
            self.photo_image = ImageTk.PhotoImage(image=img)
            self.video_label.config(image=self.photo_image)
        else:
            self.freeze_btn.config(text="Freeze Frame")
            self.status_var.set("Live camera feed")
    
    def get_frame_for_processing(self):
        if self.freeze_frame and self.frozen_frame is not None:
            return self.frozen_frame
        return self.current_frame
    
    def update_video_feed(self):
        if not self.is_camera_on:
            return
            
        if not self.freeze_frame:  # Only update if not frozen
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame
                
                # Auto scan if enabled and enough time has passed
                if (self.auto_scan_enabled and 
                    time.time() - self.last_scan_time > self.scan_cooldown):
                    self.auto_scan_frame()
                
                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                
                # Resize image to fit the display
                img.thumbnail((650, 550))
                self.photo_image = ImageTk.PhotoImage(image=img)
                
                self.video_label.config(image=self.photo_image)
                self.video_label.image = self.photo_image  # Keep reference
            
        # Schedule next update
        self.root.after(30, self.update_video_feed)
    
    def auto_scan_frame(self):
        """Automatically scan current frame if conditions are met"""
        if not self.speaking:  # Don't scan while speaking
            threading.Thread(target=self.process_scan, args=(True,), daemon=True).start()
    
    def upload_image(self):
        if self.is_camera_on:
            self.stop_camera()
            
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")])
        
        if file_path:
            try:
                # Read image using OpenCV
                img = cv2.imread(file_path)
                if img is None:
                    raise ValueError("Could not read image")
                    
                self.current_frame = img
                self.frozen_frame = img.copy()
                
                # Display image
                cv2image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(cv2image)
                pil_img.thumbnail((650, 550))
                self.photo_image = ImageTk.PhotoImage(image=pil_img)
                
                self.video_label.config(image=self.photo_image)
                self.video_label.image = self.photo_image
                
                self.scan_btn.config(state=tk.NORMAL)
                self.save_btn.config(state=tk.NORMAL)
                self.status_var.set(f"Image loaded: {os.path.basename(file_path)}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def scan_text(self):
        current_time = time.time()
        if current_time - self.last_scan_time < self.scan_cooldown:
            remaining = round(self.scan_cooldown - (current_time - self.last_scan_time), 1)
            self.status_var.set(f"Please wait {remaining}s before scanning again")
            return
            
        frame = self.get_frame_for_processing()
        if frame is not None:
            self.last_scan_time = current_time
            self.status_var.set("Scanning text...")
            
            # Only show processing message for manual scans
            if not self.auto_scan_enabled:
                self.text_display.delete(1.0, tk.END)
                self.text_display.insert(tk.END, "Processing...")
            
            # Disable scan button during processing
            self.scan_btn.config(state=tk.DISABLED)
            
            # Process in a separate thread
            threading.Thread(target=self.process_scan, daemon=True).start()
    
    def process_scan(self, is_auto_scan=False):
        try:
            # Get the frame to process
            frame = self.get_frame_for_processing()
            if frame is None:
                return
            
            # Preprocess image with improved method
            processed_img = self.preprocess_image_enhanced(frame)
            
            if self.debug_var.get():
                cv2.imwrite("debug_preprocessed.jpg", processed_img)
                print("Saved preprocessed image for debugging")
            
            # Perform OCR with enhanced configuration
            custom_config = self.get_ocr_config()
            
            # Get text with confidence scores
            try:
                data = pytesseract.image_to_data(processed_img, config=custom_config, output_type=pytesseract.Output.DICT)
                text_parts = []
                confidences = []
                
                for i, conf in enumerate(data['conf']):
                    if int(conf) > self.conf_threshold_var.get():
                        word = data['text'][i].strip()
                        if word:
                            text_parts.append(word)
                            confidences.append(int(conf))
                
                text = ' '.join(text_parts)
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                
            except Exception:
                # Fallback to simple OCR
                text = pytesseract.image_to_string(processed_img, config=custom_config)
                avg_confidence = 0
            
            # Clean up text
            text = self.clean_text(text)
            
            # For auto scan, only update if text is significantly different
            if is_auto_scan:
                if self.is_text_similar(text, self.last_text):
                    return
                self.last_text = text
            
            # Update GUI in main thread
            self.root.after(0, self.update_scan_results, text, avg_confidence, is_auto_scan)
            
        except Exception as e:
            error_msg = f"Scan error: {str(e)}"
            self.root.after(0, lambda: self.status_var.set(error_msg))
            if not is_auto_scan:
                self.root.after(0, lambda: self.text_display.delete(1.0, tk.END))
                self.root.after(0, lambda: self.text_display.insert(tk.END, f"Error: {str(e)}"))
        finally:
            self.root.after(0, lambda: self.scan_btn.config(state=tk.NORMAL))
    
    def preprocess_image_enhanced(self, img):
        """Enhanced preprocessing for better OCR results"""
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if self.preprocess_var.get():
            # Resize if image is too small
            height, width = gray.shape
            if height < 800 or width < 800:
                scale = max(800/height, 800/width)
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            
            # Advanced denoising
            gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
            
            # Contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray = clahe.apply(gray)
            
            # Sharpening
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            gray = cv2.filter2D(gray, -1, kernel)
            
            # Adaptive thresholding
            gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
            
            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
            gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        
        return gray
    
    def get_ocr_config(self):
        """Get OCR configuration based on current settings"""
        lang = self.language_var.get()
        config = f'--oem 3 --psm 6 -l {lang} -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,!?:;()[]"\'-+= '
        return config
    
    def clean_text(self, text):
        """Clean and format detected text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove very short "words" that are likely noise
        words = text.split()
        cleaned_words = [word for word in words if len(word) > 1 or word.isalnum()]
        
        return ' '.join(cleaned_words)
    
    def is_text_similar(self, text1, text2, threshold=0.8):
        """Check if two texts are similar enough to avoid repetition"""
        if not text1 or not text2:
            return False
        
        # Simple similarity check based on common words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return False
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        similarity = len(intersection) / len(union)
        return similarity > threshold
    
    def update_scan_results(self, text, confidence, is_auto_scan):
        """Update GUI with scan results"""
        if not is_auto_scan:
            self.text_display.delete(1.0, tk.END)
        
        if text.strip():
            if not is_auto_scan:
                self.text_display.insert(tk.END, text)
            else:
                # For auto scan, append new text
                current_text = self.text_display.get(1.0, tk.END).strip()
                if current_text:
                    self.text_display.insert(tk.END, "\n\n" + text)
                else:
                    self.text_display.insert(tk.END, text)
                
                # Auto-scroll to bottom
                self.text_display.see(tk.END)
            
            self.speak_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Text detected successfully")
        else:
            if not is_auto_scan:
                self.text_display.insert(tk.END, "No text detected")
                self.speak_btn.config(state=tk.DISABLED)
                self.status_var.set("No text found")
        
        # Update confidence display
        if confidence > 0:
            self.confidence_var.set(f"Confidence: {confidence:.0f}%")
        else:
            self.confidence_var.set("Confidence: --")
    
    def clear_text(self):
        """Clear the text display"""
        self.text_display.delete(1.0, tk.END)
        self.last_text = ""
        self.speak_btn.config(state=tk.DISABLED)
        self.confidence_var.set("Confidence: --")
        self.status_var.set("Text cleared")
    
    def queue_speech(self):
        text = self.text_display.get(1.0, tk.END).strip()
        if text and self.engine:
            self.speech_queue.put(text)
            self.status_var.set("Text added to speech queue")
    
    def check_speech_queue(self):
        try:
            if not self.speaking and not self.speech_queue.empty():
                text = self.speech_queue.get_nowait()
                self.speak_text(text)
        except queue.Empty:
            pass
        
        self.root.after(100, self.check_speech_queue)
    
    def speak_text(self, text):
        if not self.engine:
            messagebox.showerror("Error", "Speech engine not available")
            return
            
        def _speak():
            try:
                self.speaking = True
                self.root.after(0, lambda: self.status_var.set("Speaking..."))
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Speech Error", str(e)))
            finally:
                self.speaking = False
                self.root.after(0, lambda: self.status_var.set("Ready"))
        
        threading.Thread(target=_speak, daemon=True).start()
    
    def set_voice_speed(self):
        if self.engine:
            self.engine.setProperty('rate', self.voice_speed.get())
    
    def save_image(self):
        frame = self.get_frame_for_processing()
        if frame is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
                title="Save Image As")
            
            if file_path:
                try:
                    cv2.imwrite(file_path, frame)
                    self.status_var.set(f"Image saved: {os.path.basename(file_path)}")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to save image: {str(e)}")
    
    def on_closing(self):
        if self.cap:
            self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    try:
        app = TextReaderApp(root)
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("Fatal Error", f"Application crashed: {str(e)}")