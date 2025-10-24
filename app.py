import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from utils import predict_digits  # You'll create this file next

# Upload function
def upload_image():
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
    )
    if file_path:
        img = Image.open(file_path)
        img.thumbnail((300, 300))  # Resize for display
        img_tk = ImageTk.PhotoImage(img)
        panel.configure(image=img_tk)
        panel.image = img_tk
        panel.file_path = file_path
        result_label.config(text="Prediction: (click Predict)")


# Predict function
def predict():
    if hasattr(panel, 'file_path'):
        result = predict_digits(panel.file_path)
        result_label.config(text=f"Prediction: {result}")
    else:
        result_label.config(text="Please upload an image first!")

# UI setup
root = tk.Tk()
root.title("Handwritten Digit Recognition")

upload_btn = tk.Button(root, text="Upload Image", command=upload_image)
upload_btn.pack(pady=10)

predict_btn = tk.Button(root, text="Predict", command=predict)
predict_btn.pack(pady=5)

panel = tk.Label(root)
panel.pack(pady=10)

result_label = tk.Label(root, text="Prediction: ", font=("Arial", 16))
result_label.pack(pady=10)

root.mainloop()