from __future__ import annotations

from collections import deque
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from model_utils import (
    best_prediction,
    display_name,
    load_inference_bundle,
    preprocess_bgr_frame,
    preprocess_pil_image,
    sorting_tip,
    top_predictions,
)

WINDOW_SIZE = (1180, 760)
PREVIEW_SIZE = (460, 460)
LOW_CONFIDENCE_THRESHOLD = 0.55


class GarbageClassifierApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Garbage Classification and Sorting")
        self.root.geometry(f"{WINDOW_SIZE[0]}x{WINDOW_SIZE[1]}")
        self.root.minsize(1080, 700)
        self.root.configure(bg="#F4F7FB")

        self.style = ttk.Style()
        self._configure_styles()

        self.model, self.class_names = self._load_model()
        self.preview_photo = None

        self.result_var = tk.StringVar(value="Waiting for image or camera input")
        self.confidence_var = tk.StringVar(value="Confidence: --")
        self.top3_var = tk.StringVar(value="Top predictions will appear here")
        self.tip_var = tk.StringVar(value="Sorting suggestion will appear here")
        self.status_var = tk.StringVar(value="Model loaded successfully. Ready for inference.")

        self._build_layout()

    def _configure_styles(self) -> None:
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self.style.configure("App.TFrame", background="#F4F7FB")
        self.style.configure("Card.TFrame", background="white")
        self.style.configure("Title.TLabel", background="#F4F7FB", foreground="#0F172A", font=("Segoe UI", 22, "bold"))
        self.style.configure("Subtitle.TLabel", background="#F4F7FB", foreground="#475569", font=("Segoe UI", 11))
        self.style.configure("Section.TLabel", background="white", foreground="#0F172A", font=("Segoe UI", 14, "bold"))
        self.style.configure("Body.TLabel", background="white", foreground="#334155", font=("Segoe UI", 11))
        self.style.configure("Primary.TButton", font=("Segoe UI", 11, "bold"), padding=10)
        self.style.configure("Secondary.TButton", font=("Segoe UI", 11), padding=10)

    def _load_model(self):
        try:
            return load_inference_bundle()
        except Exception as exc:
            messagebox.showerror(
                "Model Load Error",
                "The model artifacts could not be loaded.\n\n"
                f"Details: {exc}\n\n"
                "Please make sure class_names.json and the weights file are inside the artifacts folder.",
            )
            raise

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=24, style="App.TFrame")
        container.pack(fill="both", expand=True)

        ttk.Label(container, text="AI Garbage Classification and Sorting", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            container,
            text="EfficientNetB0-based image classification with real-time camera support and disposal guidance.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(4, 18))

        content = ttk.Frame(container, style="App.TFrame")
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        left_card = ttk.Frame(content, padding=20, style="Card.TFrame")
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        right_card = ttk.Frame(content, padding=20, style="Card.TFrame")
        right_card.grid(row=0, column=1, sticky="nsew", padx=(12, 0))

        left_card.columnconfigure(0, weight=1)
        left_card.rowconfigure(3, weight=1)

        ttk.Label(left_card, text="Input Preview", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            left_card,
            text="Upload a clear image or use your webcam for live classification.",
            style="Body.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 14))

        button_row = ttk.Frame(left_card, style="Card.TFrame")
        button_row.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        button_row.columnconfigure((0, 1, 2), weight=1)

        ttk.Button(button_row, text="Upload Image", command=self.open_image, style="Primary.TButton").grid(row=0, column=0, padx=(0, 8), sticky="ew")
        ttk.Button(button_row, text="Start Camera", command=self.start_camera, style="Primary.TButton").grid(row=0, column=1, padx=8, sticky="ew")
        ttk.Button(button_row, text="About", command=self.show_about, style="Secondary.TButton").grid(row=0, column=2, padx=(8, 0), sticky="ew")

        preview_frame = tk.Frame(left_card, bg="#E2E8F0", highlightthickness=0)
        preview_frame.grid(row=3, column=0, sticky="nsew")

        self.preview_panel = tk.Label(
            preview_frame,
            text="No image selected",
            bg="#E2E8F0",
            fg="#475569",
            width=PREVIEW_SIZE[0] // 10,
            height=PREVIEW_SIZE[1] // 20,
            relief="flat",
            font=("Segoe UI", 12),
        )
        self.preview_panel.pack(fill="both", expand=True)

        ttk.Label(right_card, text="Prediction Summary", style="Section.TLabel").pack(anchor="w")
        ttk.Label(right_card, textvariable=self.result_var, background="white", foreground="#0F172A", font=("Segoe UI", 20, "bold"), wraplength=420, justify="left").pack(anchor="w", pady=(16, 8))
        ttk.Label(right_card, textvariable=self.confidence_var, background="white", foreground="#1D4ED8", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 14))

        ttk.Separator(right_card, orient="horizontal").pack(fill="x", pady=6)
        ttk.Label(right_card, text="Top-3 Predictions", style="Section.TLabel").pack(anchor="w", pady=(14, 6))
        ttk.Label(right_card, textvariable=self.top3_var, background="white", foreground="#334155", font=("Consolas", 12), justify="left").pack(anchor="w")

        ttk.Separator(right_card, orient="horizontal").pack(fill="x", pady=16)
        ttk.Label(right_card, text="Suggested Sorting Action", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Label(right_card, textvariable=self.tip_var, background="white", foreground="#166534", font=("Segoe UI", 12), wraplength=420, justify="left").pack(anchor="w")

        status_bar = ttk.Label(
            container,
            textvariable=self.status_var,
            style="Subtitle.TLabel",
            anchor="w",
            relief="flat",
        )
        status_bar.pack(fill="x", pady=(16, 0))

    def set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.root.update_idletasks()

    def _set_preview_image(self, pil_image: Image.Image) -> None:
        canvas = Image.new("RGB", PREVIEW_SIZE, "#E2E8F0")
        preview = pil_image.copy()
        if preview.width == 0 or preview.height == 0:
            raise ValueError("The selected image has an invalid size.")

        # Scale the image to fill as much of the preview area as possible,
        # including small images that `thumbnail()` would leave tiny.
        scale = min(PREVIEW_SIZE[0] / preview.width, PREVIEW_SIZE[1] / preview.height)
        resized_size = (
            max(1, int(round(preview.width * scale))),
            max(1, int(round(preview.height * scale))),
        )
        preview = preview.resize(resized_size, Image.Resampling.LANCZOS)
        offset_x = (PREVIEW_SIZE[0] - preview.width) // 2
        offset_y = (PREVIEW_SIZE[1] - preview.height) // 2
        canvas.paste(preview, (offset_x, offset_y))

        self.preview_photo = ImageTk.PhotoImage(canvas)
        self.preview_panel.config(image=self.preview_photo, text="")
        self.preview_panel.image = self.preview_photo

    def _update_prediction_ui(self, predictions: np.ndarray) -> None:
        label, score = best_prediction(predictions, self.class_names)
        top3 = top_predictions(predictions, self.class_names, k=3)

        self.result_var.set(display_name(label))
        self.confidence_var.set(f"Confidence: {score * 100:.2f}%")
        self.top3_var.set(
            "\n".join(
                f"{index}. {display_name(class_name):<18} {probability * 100:6.2f}%"
                for index, (class_name, probability) in enumerate(top3, start=1)
            )
        )
        self.tip_var.set(sorting_tip(label))

        if score < LOW_CONFIDENCE_THRESHOLD:
            self.set_status("Low confidence result. Try a closer image with one centered object and a clean background.")
        else:
            self.set_status(f"Prediction complete: {display_name(label)} at {score * 100:.2f}% confidence.")

    def open_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not file_path:
            return

        try:
            image = Image.open(file_path).convert("RGB")
            self._set_preview_image(image)
            input_batch = preprocess_pil_image(image)
            predictions = self.model.predict(input_batch, verbose=0)[0]
            self._update_prediction_ui(predictions)
        except Exception as exc:
            messagebox.showerror("Inference Error", f"The selected image could not be processed.\n\nDetails: {exc}")
            self.set_status("Image processing failed. Please try another file.")

    def _open_camera_capture(self):
        if sys.platform.startswith("win"):
            return cv2.VideoCapture(0, cv2.CAP_DSHOW)
        return cv2.VideoCapture(0)

    def start_camera(self) -> None:
        capture = self._open_camera_capture()
        if not capture.isOpened():
            messagebox.showerror("Camera Error", "Unable to access the webcam. Please check your camera permissions and try again.")
            self.set_status("Camera could not be opened.")
            return

        prediction_buffer = deque(maxlen=8)
        self.set_status("Camera started. Press Q or ESC in the camera window to stop.")

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    messagebox.showwarning("Camera Warning", "A video frame could not be captured. The camera session will stop.")
                    break

                input_batch = preprocess_bgr_frame(frame)
                raw_predictions = self.model.predict(input_batch, verbose=0)[0]
                prediction_buffer.append(raw_predictions)

                smoothed_predictions = np.mean(prediction_buffer, axis=0)
                label, score = best_prediction(smoothed_predictions, self.class_names)
                tip = sorting_tip(label)
                overlay_color = (0, 200, 90) if score >= 0.70 else (0, 165, 255)

                cv2.rectangle(frame, (10, 10), (min(frame.shape[1] - 10, 980), 95), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"{display_name(label)} | {score * 100:.1f}%",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    overlay_color,
                    2,
                )
                cv2.putText(
                    frame,
                    tip,
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Garbage Classifier - Press Q or ESC to exit", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()

        if prediction_buffer:
            self._update_prediction_ui(np.mean(prediction_buffer, axis=0))
        else:
            self.set_status("Camera stopped before a prediction could be made.")

    def show_about(self) -> None:
        messagebox.showinfo(
            "About This Project",
            "Garbage Classification and Sorting\n\n"
            "Model: EfficientNetB0 + custom dense classification head\n"
            "Input size: 224 x 224 RGB\n"
            "Classes: battery, biological, glass, cardboard, clothes, metal, paper, plastic, shoes, trash\n\n"
            "This application is designed for academic demonstration and supports image upload plus real-time camera inference.",
        )



def main() -> None:
    root = tk.Tk()
    try:
        GarbageClassifierApp(root)
    except Exception:
        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()
