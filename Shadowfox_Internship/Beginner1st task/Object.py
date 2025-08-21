# The task at hand is to develop a practical solution for image
# tagging by training a straightforward model. This model should
# exhibit proficiency in categorizing images into elementary classes
# like cat,dog,car etc., employing prominent libraries such as
# TensorFlow or PyTorch. The overarching objective is to harness the
# power of machine learning to create an effective and accessible
# image classification system with real-world applicability across
# various domains and use cases.
import torch                           
from PIL import Image, ImageDraw       
import torchvision.transforms.functional as TF   
import torchvision.models as models    
from torchvision.models import MobileNet_V3_Large_Weights   
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights  
import gradio as gr                    


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
detector = fasterrcnn_resnet50_fpn(weights=weights)
detector.eval().to(device)

COCO_PERSON_CLASS_ID = 1
PERSON_SCORE_THRESH = 0.6

mobilenet_weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1
classification_model = models.mobilenet_v3_large(weights=mobilenet_weights).to(device)
classification_model.eval()

preprocess = mobilenet_weights.transforms()

def detect_person_and_boxes(img):
    img_tensor = TF.to_tensor(img).to(device)
    with torch.no_grad():
        outputs = detector([img_tensor])
    labels = outputs[0]["labels"].cpu()
    scores = outputs[0]["scores"].cpu()
    boxes = outputs[0]["boxes"].cpu()
    person_boxes = []
    for lbl, s, box in zip(labels, scores, boxes):
        if int(lbl.item()) == COCO_PERSON_CLASS_ID and s.item() >= PERSON_SCORE_THRESH:
            person_boxes.append(box)
    return len(person_boxes), person_boxes

def classify_with_mobilenet(img):
    img_t = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = classification_model(img_t)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        top_prob, top_catid = torch.topk(probabilities, 1)  # Only top 1 prediction
    label = mobilenet_weights.meta["categories"][top_catid[0]]
    return label  # Return label without percentage

def draw_boxes(image, boxes):
    draw = ImageDraw.Draw(image)
    for box in boxes:
        xmin, ymin, xmax, ymax = box
        draw.rectangle([xmin, ymin, xmax, ymax], outline="#FF3399", width=3)
    return image

def classify(image_file):
    if image_file is None:
        return None, "Please upload an image."
    image = image_file.convert("RGB")
    try:
        person_count, boxes = detect_person_and_boxes(image)
    except Exception as e:
        return image, f"Person detection failed: {e}"
    if person_count == 0:
        try:
            label = classify_with_mobilenet(image)
        except Exception as e:
            label = f"MobileNet classification failed: {e}"
        return image, label
    image_with_boxes = image.copy()
    image_with_boxes = draw_boxes(image_with_boxes, boxes)
    return image_with_boxes, f"{person_count} human"

CSS_CODE = """
body {
    margin: 0; padding: 0;
    min-height: 100vh;
    background: linear-gradient(120deg, #f3e9ff 0%, #fafafa 100%);
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

/* Fixed and centered title at top with no background color change */
#title-wrapper {
    width: 100vw;
    display: flex;
    justify-content: center;
    align-items: center;
    position: fixed;
    left: 0;
    top: 0;
    z-index: 10;
    padding: 30px 0 20px 0;
    box-shadow: 0 2px 10px #6a0dad2c;
}
#title-wrapper h2 {
    color: #6a0dad;
    font-weight: 800;
    font-size: 38px;
    text-align: center;
    letter-spacing: 1px;
    width: 100%;
    margin: 0;
}
.gradio-container {
    margin-top: 90px !important; /* space below fixed title */
}
.main-row {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 55px;
    max-width: 1400px;
    width: 96%;
    margin-left: auto;
    margin-right: auto;
    justify-content: center;
    align-items: flex-start;
    margin-bottom: 60px;
    margin-top: 110px !important;
}
.upload-column, .output-column {
    background: #ffffffee;
    border-radius: 16px;
    box-shadow: 0 6px 28px rgba(106, 13, 173, 0.06);
    padding: 28px 28px 22px 28px;
    margin-bottom: 18px;
}
.upload-column {
    flex: 0 0 590px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    gap: 16px;
}
.output-column {
    flex: 1;
    max-width: 712px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    gap: 32px; /* Increased gap to prevent overlap */
}
.button-row {
    display: flex;
    gap: 16px;
    margin-top: 14px;
}

/* Light blue gradient submit button with robust selectors */
#submit-btn button, #submit-btn .gr-button {
    min-width: 120px;
    padding: 12px 26px;
    border-radius: 12px;
    border: none;
    font-weight: 700;
    font-size: 18px;
    cursor: pointer;
    color: white !important;
    background: linear-gradient(90deg, #43c6f4 0%, #8fd3f4 100%) !important;
    box-shadow: 0 6px 15px rgba(67, 198, 244, 0.26) !important;
    transition: background 0.3s ease, transform 0.2s ease;
}
#submit-btn button:hover, #submit-btn .gr-button:hover {
    background: linear-gradient(90deg, #1e90ff 0%, #43c6f4 90%) !important;
    transform: scale(1.05);
    box-shadow: 0 8px 24px rgba(30, 144, 255, 0.33) !important;
}

/* Clear button neutral style */
#clear-btn button {
    min-width: 120px;
    padding: 12px 26px;
    border-radius: 12px;
    border: none;
    font-weight: 700;
    font-size: 18px;
    cursor: pointer;
    color: #555;
    background: #f5f5f5;
    box-shadow: 0 3px 10px #f3e9ffb3;
    transition: background 0.3s, transform 0.2s;
}
#clear-btn button:hover {
    background: #e0e9f4;
    color: #333;
    transform: scale(1.04);
}

.gr-image {
    border-radius: 18px;
    box-shadow: 0 8px 28px rgba(106, 13, 173, 0.11), 0 1.5px 7px rgba(23,186,231,0.09);
    transition: box-shadow 0.4s;
}
.gr-image:hover {
    box-shadow: 0 18px 48px #17bae768, 0 8px 32px #6a0dad60;
}
.gr-textbox textarea {
    border-radius: 10px;
    border: 1.8px solid #6a0dad;
    font-weight: 600;
    font-size: 17px;
    color: #4a148c;
    transition: border-color 0.3s;
    padding: 9px 10px;
    background: #f7f3ff;
}
.gr-textbox textarea:focus {
    border-color: #43c6f4;
    outline: none;
    box-shadow: 0 0 8px #43c6f480;
}
"""

with gr.Blocks(theme="soft", css=CSS_CODE) as demo:
    with gr.Row(elem_id="title-wrapper"):
        gr.HTML("<h2>Image Tagging with Human Detection Model</h2>")
    with gr.Row(elem_classes=["main-row"]):
        with gr.Column(elem_classes=["upload-column"]):
            img_input = gr.Image(type="pil", label="Upload an image", interactive=True)
            with gr.Row(elem_classes=["button-row"]):
                submit_btn = gr.Button("Submit", elem_id="submit-btn")
                clear_btn = gr.Button("Clear", elem_id="clear-btn")
        with gr.Column(elem_classes=["output-column"]):
            output_img = gr.Image(type="pil", label="Processed Image")
            output_label = gr.Textbox(label="Predict", interactive=False)

    submit_btn.click(fn=classify, inputs=img_input, outputs=[output_img, output_label])
    clear_btn.click(fn=lambda: (None, None), inputs=[], outputs=[img_input, output_img])

if __name__ == "__main__":
    demo.launch()

    # python -m venv image_env
    #  image_env\Scripts\activate
    # pip install torch torchvision gradio numpy<2
    # python "Beginner1st task\Object.py"
#  & 'c:\Users\prathamesh\AppData\Local\Programs\Python\Python312\python.exe'