import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import albumentations as A
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from fpdf import FPDF
from io import BytesIO

# --- CONFIGURATION ---
MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"
CONFIDENCE_THRESHOLD = 0.50  # 9% threshold to ensure testing runs
REPORT_FILENAME = "Deepfake_Security_Audit.pdf"

# --- PART 1: REPORT GENERATOR ---
class AuditReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Deepfake Adversarial Security Audit', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf_report(results, output_path):
    pdf = AuditReport()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # 1. Summary Statistics
    total_tests = len(results)
    failures = sum(1 for r in results if r['status'] == 'FAILED')
    passed = total_tests - failures
    score = (passed / total_tests) * 100 if total_tests > 0 else 0

    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, f"Total Tests Executed: {total_tests}", ln=True)
    pdf.cell(0, 10, f"Vulnerabilities Found: {failures}", ln=True)
    
    # Color code the score
    pdf.set_font("Arial", 'B', 14)
    status_color = (0, 128, 0) if score > 80 else (255, 0, 0) # Green if good, Red if bad
    pdf.set_text_color(*status_color)
    pdf.cell(0, 10, f"Robustness Score: {score:.1f}%", ln=True)
    pdf.set_text_color(0, 0, 0) # Reset to black
    pdf.ln(10)

    # 2. Visualization (Bar Chart)
    # Group failures by transformation type
    fail_counts = {}
    for r in results:
        t_name = r['transform']
        if t_name not in fail_counts:
            fail_counts[t_name] = 0
        if r['status'] == 'FAILED':
            fail_counts[t_name] += 1
            
    # Generate Plot
    plt.figure(figsize=(6, 4))
    plt.bar(fail_counts.keys(), fail_counts.values(), color=['red' if v > 0 else 'green' for v in fail_counts.values()])
    plt.title("Vulnerabilities by Attack Vector")
    plt.ylabel("Number of Failures")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    
    # Save plot to memory buffer
    img_buffer = BytesIO()
    plt.savefig(img_buffer, format='png', dpi=100)
    img_buffer.seek(0)
    
    # Embed in PDF
    pdf.image(img_buffer, x=10, w=190)
    pdf.ln(10)

    # 3. Detailed Logs
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Detailed Attack Logs:", ln=True)
    pdf.set_font("Courier", size=10)
    
    for r in results:
        status_mark = "[FAIL]" if r['status'] == "FAILED" else "[PASS]"
        if r['status'] == "FAILED":
            pdf.set_text_color(255, 0, 0)
        else:
            pdf.set_text_color(0, 100, 0)
            
        log_line = f"{status_mark} {r['image']} | Attack: {r['transform']} | Output: {r['final_pred']} ({r['final_conf']:.1%})"
        pdf.cell(0, 8, log_line, ln=True)

    pdf.output(output_path)
    print(f"\n[REPORT] PDF Report generated successfully: {output_path}")

# --- PART 2: CORE TESTING ENGINE ---

def get_prediction(model, processor, image_array):
    if isinstance(image_array, np.ndarray):
        image = Image.fromarray(image_array)
    else:
        image = image_array
        
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        
    predicted_class_id = logits.argmax(-1).item()
    confidence = probabilities[0][predicted_class_id].item()
    label = model.config.id2label[predicted_class_id]
    return label, confidence

# --- TRANSFORMATIONS (Metamorphic Relations) ---
def define_transformations():
    return {
        "Compression": A.Compose([A.ImageCompression(quality_range=(40, 50), p=1.0)]),
        "Noise": A.Compose([A.GaussNoise(std_range=(0.05, 0.2), p=1.0)]),
        "Blur": A.Compose([A.GaussianBlur(blur_limit=(3, 7), p=1.0)]),
        "Geometry": A.Compose([A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), p=1.0)]),
        "Occlusion": A.Compose([
            A.CoarseDropout(num_holes_range=(1, 2), hole_height_range=(0.1, 0.2), hole_width_range=(0.1, 0.2), p=1.0)
        ])
    }

# --- MAIN EXECUTION ---
def main():
    print("--- DEEPFAKE SECURITY AUDIT STARTED ---")
    
    # 1. Setup
    if not os.path.exists("test_images"):
        print("[ERROR] No 'test_images' folder found.")
        sys.exit()
        
    valid_images = [f for f in os.listdir("test_images") if f.lower().endswith(('.jpg', '.png'))]
    if not valid_images:
        print("[ERROR] No images found in 'test_images'.")
        sys.exit()

    # 2. Load Model
    print(f"Loading Model: {MODEL_NAME}...")
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
        model.eval()
    except Exception as e:
        print(f"[CRITICAL] Model load failed: {e}")
        sys.exit()

    # 3. Run Tests
    transformations = define_transformations()
    test_results = []

    for img_file in valid_images:
        path = os.path.join("test_images", img_file)
        print(f"\nScanning: {img_file}...")
        
        try:
            source_img = Image.open(path).convert("RGB")
            source_np = np.array(source_img)
            
            # Baseline Check
            base_lbl, base_conf = get_prediction(model, processor, source_img)
            
            if base_conf < CONFIDENCE_THRESHOLD:
                print(f"  -> Skipped (Low Confidence: {base_conf:.2%})")
                continue
                
            print(f"  -> Baseline: {base_lbl} ({base_conf:.2%})")

            # Apply Attacks
            for name, transform in transformations.items():
                try:
                    aug = transform(image=source_np)["image"]
                    new_lbl, new_conf = get_prediction(model, processor, aug)
                    
                    status = "PASSED" if new_lbl == base_lbl else "FAILED"
                    
                    # Log result
                    test_results.append({
                        "image": img_file,
                        "transform": name,
                        "status": status,
                        "final_pred": new_lbl,
                        "final_conf": new_conf
                    })
                    
                    mark = "✓" if status == "PASSED" else "!"
                    print(f"    [{mark}] {name}: {status} -> {new_lbl}")

                except Exception as e:
                    print(f"    [ERR] {name}: {e}")

        except Exception as e:
            print(f"  -> Error processing file: {e}")

    # 4. Generate Report
    if test_results:
        generate_pdf_report(test_results, REPORT_FILENAME)
    else:
        print("\n[WARN] No tests completed (maybe all images had low confidence?)")

if __name__ == "__main__":
    main()