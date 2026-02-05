"""
Generate PDF Report for Assignment 3
Converts the training results into a professional PDF document
"""

from fpdf import FPDF
import os

class PDFReport(FPDF):
    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=15)

    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'Assignment 3: Object Detection and Recognition Using Neural Networks', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.set_fill_color(70, 130, 180)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10, title, 0, 1, 'L', True)
        self.set_text_color(0, 0, 0)
        self.ln(4)

    def section_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_text_color(70, 130, 180)
        self.cell(0, 8, title, 0, 1, 'L')
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def body_text(self, text):
        self.set_font('Arial', '', 10)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def add_table(self, headers, data, col_widths=None):
        self.set_font('Arial', 'B', 9)
        self.set_fill_color(70, 130, 180)
        self.set_text_color(255, 255, 255)

        if col_widths is None:
            col_widths = [190 // len(headers)] * len(headers)

        for i, header in enumerate(headers):
            self.cell(col_widths[i], 8, header, 1, 0, 'C', True)
        self.ln()

        self.set_font('Arial', '', 9)
        self.set_text_color(0, 0, 0)
        fill = False
        for row in data:
            self.set_fill_color(240, 240, 240) if fill else self.set_fill_color(255, 255, 255)
            for i, item in enumerate(row):
                self.cell(col_widths[i], 7, str(item), 1, 0, 'C', fill)
            self.ln()
            fill = not fill
        self.ln(4)

    def add_image_safe(self, image_path, w=170):
        if os.path.exists(image_path):
            try:
                self.image(image_path, x=20, w=w)
                self.ln(5)
            except Exception as e:
                self.body_text(f"[Image: {os.path.basename(image_path)}]")
        else:
            self.body_text(f"[Image not found: {os.path.basename(image_path)}]")


def generate_report():
    pdf = PDFReport()

    # Title Page
    pdf.add_page()
    pdf.set_font('Arial', 'B', 24)
    pdf.ln(40)
    pdf.cell(0, 15, 'Assignment 3', 0, 1, 'C')
    pdf.set_font('Arial', 'B', 18)
    pdf.cell(0, 12, 'Object Detection and Recognition', 0, 1, 'C')
    pdf.cell(0, 12, 'Using Neural Networks', 0, 1, 'C')
    pdf.ln(20)
    pdf.set_font('Arial', '', 14)
    pdf.cell(0, 10, 'Course: Advanced Machine Learning', 0, 1, 'C')
    pdf.cell(0, 10, 'Date: February 2026', 0, 1, 'C')
    pdf.cell(0, 10, 'Total Points: 80', 0, 1, 'C')
    pdf.ln(20)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Comparing ResNet50 vs MobileNetV2', 0, 1, 'C')
    pdf.cell(0, 10, 'on Medical Chest X-Ray Classification', 0, 1, 'C')
    pdf.ln(10)
    pdf.set_font('Arial', '', 10)
    pdf.set_text_color(0, 0, 255)
    pdf.cell(0, 8, 'Source Code: https://github.com/JaboDabo/X-ray-Lung-desease-recognition', 0, 1, 'C')
    pdf.set_text_color(0, 0, 0)

    # Executive Summary
    pdf.add_page()
    pdf.chapter_title('Executive Summary')
    pdf.body_text(
        "This report presents a comprehensive comparison of two Convolutional Neural Network (CNN) "
        "architectures - ResNet50 and MobileNetV2 - for medical chest X-ray classification. Both models "
        "were trained on a dataset of 6,743 chest X-ray images across 9 disease categories.\n\n"
        "Key Results:\n"
        "- ResNet50 achieved 85.04% test accuracy with 92.20% mAP\n"
        "- MobileNetV2 achieved 84.74% test accuracy with 91.83% mAP\n"
        "- MobileNetV2 is 8.5x smaller than ResNet50 while maintaining competitive performance"
    )

    # Dataset Description
    pdf.chapter_title('1. Dataset Description')
    pdf.section_title('1.1 Dataset Overview')
    pdf.body_text(
        "Source: Kaggle - X-Ray Lung Diseases Images (9 Classes)\n"
        "URL: https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes"
    )
    pdf.ln(2)
    pdf.add_table(
        ['Property', 'Value'],
        [
            ['Dataset', 'Medical Chest X-Ray Images'],
            ['Total Images', '6,743'],
            ['Number of Classes', '9'],
            ['Image Format', 'JPEG/JPG'],
            ['Input Size', '224 x 224 pixels']
        ],
        [95, 95]
    )

    pdf.section_title('1.2 Class Distribution')
    pdf.add_table(
        ['Class', 'Condition', 'Training Samples'],
        [
            ['0', 'Normal', '938'],
            ['1', 'Pneumonia', '742'],
            ['2', 'Greater Density', '474'],
            ['3', 'Lower Density', '440'],
            ['4', 'Obstructive Disease', '450'],
            ['5', 'Degenerative Disease', '416'],
            ['6', 'Encapsulated Lesions', '461'],
            ['7', 'Mediastinal Changes', '417'],
            ['8', 'Chest Changes', '381']
        ],
        [25, 100, 65]
    )

    pdf.section_title('1.3 Dataset Split (Stratified)')
    pdf.add_table(
        ['Split', 'Samples', 'Percentage'],
        [
            ['Training', '4,719', '70.0%'],
            ['Validation', '1,349', '20.0%'],
            ['Test', '675', '10.0%'],
            ['Total', '6,743', '100%']
        ],
        [63, 63, 64]
    )

    # Methodology
    pdf.add_page()
    pdf.chapter_title('2. Methodology')

    pdf.section_title('2.1 Data Preprocessing')
    pdf.body_text(
        "- Image Resizing: All images resized to 224x224 pixels\n"
        "- Normalization: ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]\n"
        "- Data Augmentation (Training only):\n"
        "  * Random horizontal flip\n"
        "  * Random rotation (+/-10 degrees)\n"
        "  * Color jitter (brightness, contrast +/-20%)"
    )

    pdf.section_title('2.2 Class Imbalance Handling')
    pdf.body_text("Weighted cross-entropy loss was applied to handle imbalanced class distribution:")
    pdf.add_table(
        ['Class', 'Weight'],
        [
            ['Normal', '0.559'],
            ['Pneumonia', '0.707'],
            ['Greater Density', '1.106'],
            ['Lower Density', '1.192'],
            ['Obstructive Disease', '1.165'],
            ['Degenerative Disease', '1.260'],
            ['Encapsulated Lesions', '1.137'],
            ['Mediastinal Changes', '1.257'],
            ['Chest Changes', '1.376']
        ],
        [95, 95]
    )

    pdf.section_title('2.3 Model Architectures')
    pdf.body_text(
        "ResNet50:\n"
        "- 50-layer deep residual network with skip connections\n"
        "- Pre-trained on ImageNet (transfer learning)\n"
        "- Custom classifier with dropout regularization\n"
        "- Total Parameters: 24,562,761\n"
        "- Trainable Parameters: 1,054,729\n\n"
        "MobileNetV2:\n"
        "- Lightweight CNN with depthwise separable convolutions\n"
        "- Pre-trained on ImageNet (transfer learning)\n"
        "- Custom classifier with dropout regularization\n"
        "- Total Parameters: 2,885,385\n"
        "- Trainable Parameters: 661,513"
    )

    pdf.section_title('2.4 Training Configuration')
    pdf.add_table(
        ['Hyperparameter', 'Value'],
        [
            ['Epochs', '15'],
            ['Batch Size', '32'],
            ['Learning Rate', '0.001'],
            ['Optimizer', 'Adam'],
            ['LR Scheduler', 'ReduceLROnPlateau'],
            ['Loss Function', 'Weighted CrossEntropyLoss']
        ],
        [95, 95]
    )

    # Results
    pdf.add_page()
    pdf.chapter_title('3. Experimental Results')

    pdf.section_title('3.1 ResNet50 Training Progress')
    pdf.add_table(
        ['Epoch', 'Train Loss', 'Train Acc', 'Val Loss', 'Val Acc'],
        [
            ['1', '1.4138', '53.27%', '1.0405', '67.46%'],
            ['2', '1.0915', '63.57%', '0.9314', '69.83%'],
            ['3', '1.0365', '65.06%', '0.8569', '73.09%'],
            ['4', '0.9621', '68.15%', '0.8066', '74.43%'],
            ['5', '0.9308', '68.53%', '0.7899', '75.39%'],
            ['6', '0.8794', '69.93%', '0.7435', '76.43%'],
            ['7', '0.8519', '71.46%', '0.6952', '77.39%'],
            ['8', '0.8173', '72.07%', '0.7349', '75.83%'],
            ['9', '0.8071', '72.26%', '0.6512', '79.02%'],
            ['10', '0.8071', '71.96%', '0.6240', '79.91%'],
            ['11', '0.7878', '72.81%', '0.7024', '77.91%'],
            ['12', '0.7361', '74.95%', '0.6024', '79.84%'],
            ['13*', '0.7478', '73.91%', '0.5635', '82.43%'],
            ['14', '0.7527', '74.02%', '0.6687', '78.35%'],
            ['15', '0.7265', '75.16%', '0.6256', '79.47%']
        ],
        [25, 40, 42, 40, 43]
    )
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, '* Best model saved at epoch 13 with 82.43% validation accuracy', 0, 1)
    pdf.ln(3)

    pdf.section_title('3.2 MobileNetV2 Training Progress')
    pdf.add_table(
        ['Epoch', 'Train Loss', 'Train Acc', 'Val Loss', 'Val Acc'],
        [
            ['1', '1.4484', '53.00%', '1.1366', '64.05%'],
            ['2', '1.1715', '60.63%', '0.9663', '70.42%'],
            ['3', '1.1100', '62.96%', '0.8793', '71.02%'],
            ['4', '1.0603', '65.12%', '0.7974', '75.24%'],
            ['5', '0.9961', '67.60%', '0.8585', '71.76%'],
            ['6', '0.9647', '66.65%', '0.7946', '75.39%'],
            ['7', '0.9106', '69.74%', '0.7047', '76.43%'],
            ['8', '0.8924', '69.65%', '0.7174', '76.95%'],
            ['9', '0.8724', '70.40%', '0.7185', '76.65%'],
            ['10', '0.8555', '71.10%', '0.6282', '81.25%'],
            ['11', '0.8297', '71.24%', '0.6782', '77.46%'],
            ['12', '0.8226', '72.18%', '0.6360', '78.65%'],
            ['13', '0.8259', '71.92%', '0.5861', '80.87%'],
            ['14*', '0.7858', '72.52%', '0.5705', '81.84%'],
            ['15', '0.8061', '72.62%', '0.6335', '79.39%']
        ],
        [25, 40, 42, 40, 43]
    )
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, '* Best model saved at epoch 14 with 81.84% validation accuracy', 0, 1)

    # Test Results
    pdf.add_page()
    pdf.section_title('3.3 Test Set Evaluation')
    pdf.body_text('Final performance metrics on the held-out test set (675 images):')
    pdf.add_table(
        ['Metric', 'ResNet50', 'MobileNetV2', 'Difference'],
        [
            ['Accuracy', '85.04%', '84.74%', '+0.30%'],
            ['Precision', '86.05%', '86.44%', '-0.39%'],
            ['Recall', '85.04%', '84.74%', '+0.30%'],
            ['F1-Score', '85.17%', '84.60%', '+0.57%'],
            ['mAP', '92.20%', '91.83%', '+0.37%']
        ],
        [47, 48, 48, 47]
    )

    pdf.section_title('3.4 Model Efficiency Comparison')
    pdf.add_table(
        ['Property', 'ResNet50', 'MobileNetV2', 'Ratio'],
        [
            ['Total Parameters', '24,562,761', '2,885,385', '8.5x'],
            ['Trainable Params', '1,054,729', '661,513', '1.6x'],
            ['Best Val Acc', '82.43%', '81.84%', '-'],
            ['Test Accuracy', '85.04%', '84.74%', '-']
        ],
        [47, 48, 48, 47]
    )

    # Visualizations
    pdf.add_page()
    pdf.chapter_title('4. Visualizations')

    pdf.section_title('4.1 Training History')
    pdf.add_image_safe('training_history.png', 170)
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, 'Figure 1: Training and validation loss/accuracy curves over 15 epochs', 0, 1, 'C')

    pdf.ln(5)
    pdf.section_title('4.2 Model Comparison')
    pdf.add_image_safe('model_comparison.png', 170)
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, 'Figure 2: Side-by-side comparison of metrics between ResNet50 and MobileNetV2', 0, 1, 'C')

    pdf.add_page()
    pdf.section_title('4.3 Confusion Matrices')
    pdf.add_image_safe('confusion_matrices.png', 180)
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, 'Figure 3: Confusion matrices showing per-class prediction performance', 0, 1, 'C')

    pdf.add_page()
    pdf.section_title('4.4 Sample Predictions - ResNet50')
    pdf.add_image_safe('resnet50_predictions.png', 170)
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, 'Figure 4: ResNet50 predictions with true labels and confidence scores', 0, 1, 'C')

    pdf.add_page()
    pdf.section_title('4.5 Sample Predictions - MobileNetV2')
    pdf.add_image_safe('mobilenetv2_predictions.png', 170)
    pdf.set_font('Arial', 'I', 9)
    pdf.cell(0, 5, 'Figure 5: MobileNetV2 predictions with true labels and confidence scores', 0, 1, 'C')

    # Analysis
    pdf.add_page()
    pdf.chapter_title('5. Analysis and Discussion')

    pdf.section_title('5.1 Performance Analysis')
    pdf.body_text(
        "ResNet50:\n"
        "- Achieved highest test accuracy of 85.04%\n"
        "- Best mAP score of 92.20%, indicating strong ranking of predictions\n"
        "- Deeper architecture with residual connections enables better feature extraction\n"
        "- More suitable for high-accuracy requirements in clinical settings\n\n"
        "MobileNetV2:\n"
        "- Achieved competitive test accuracy of 84.74% (only 0.30% lower)\n"
        "- 8.5x smaller model size (2.9M vs 24.6M parameters)\n"
        "- Depthwise separable convolutions provide efficiency without significant accuracy loss\n"
        "- Better suited for deployment on mobile/edge devices"
    )

    pdf.section_title('5.2 Training Observations')
    pdf.body_text(
        "1. Convergence: Both models showed steady improvement over 15 epochs\n"
        "2. Best Epoch: ResNet50 peaked at epoch 13, MobileNetV2 at epoch 14\n"
        "3. Class Weighting: Effectively handled imbalanced dataset distribution\n"
        "4. Transfer Learning: Pre-trained ImageNet weights significantly accelerated training\n"
        "5. No Overfitting: Validation accuracy remained stable, indicating good generalization"
    )

    pdf.section_title('5.3 Trade-offs')
    pdf.add_table(
        ['Consideration', 'ResNet50', 'MobileNetV2'],
        [
            ['Accuracy', 'Slightly higher', 'Competitive'],
            ['Model Size', '24.6M params', '2.9M params'],
            ['Inference Speed', 'Slower', 'Faster'],
            ['Memory Usage', 'Higher', 'Lower'],
            ['Best For', 'Server/Cloud', 'Mobile/Edge']
        ],
        [63, 63, 64]
    )

    # Conclusion
    pdf.add_page()
    pdf.chapter_title('6. Conclusion')

    pdf.section_title('6.1 Key Findings')
    pdf.body_text(
        "1. Both CNN architectures successfully classify chest X-ray images with >84% accuracy "
        "across 9 disease categories.\n\n"
        "2. ResNet50 provides marginally better accuracy (85.04% vs 84.74%) due to its deeper "
        "architecture and residual connections.\n\n"
        "3. MobileNetV2 offers excellent efficiency with 8.5x fewer parameters while maintaining "
        "competitive performance.\n\n"
        "4. Transfer learning from ImageNet proved effective for medical imaging, achieving strong "
        "results with only 15 epochs of training.\n\n"
        "5. Weighted loss function successfully addressed class imbalance in the dataset."
    )

    pdf.section_title('6.2 Recommendations')
    pdf.add_table(
        ['Use Case', 'Model', 'Reason'],
        [
            ['Hospital diagnostics', 'ResNet50', 'Maximum accuracy'],
            ['Mobile health apps', 'MobileNetV2', 'Small size, fast'],
            ['Telemedicine', 'MobileNetV2', 'Limited hardware'],
            ['Research baseline', 'ResNet50', 'Standard benchmark']
        ],
        [60, 50, 80]
    )

    pdf.section_title('6.3 Future Work')
    pdf.body_text(
        "1. Architecture Exploration: Test EfficientNet, Vision Transformers (ViT)\n"
        "2. Ensemble Methods: Combine both models for improved robustness\n"
        "3. Explainability: Add Grad-CAM visualizations for clinical interpretability\n"
        "4. Data Augmentation: Explore advanced techniques (MixUp, CutOut)\n"
        "5. External Validation: Test on independent chest X-ray datasets"
    )

    pdf.ln(10)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Assignment Completed Successfully', 0, 1, 'C')
    pdf.set_font('Arial', 'I', 10)
    pdf.cell(0, 8, 'Report generated: February 2026', 0, 1, 'C')

    # Save PDF
    output_path = 'Assignment_3_Report.pdf'
    pdf.output(output_path)
    print(f"PDF report saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    # Install fpdf if needed
    try:
        from fpdf import FPDF
    except ImportError:
        import subprocess
        subprocess.run(['pip', 'install', 'fpdf'], check=True)
        from fpdf import FPDF

    generate_report()
