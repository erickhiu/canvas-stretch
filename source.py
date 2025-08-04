import os
import rembg
import numpy as np
from gradio_client import Client, handle_file
from PIL import Image
from google.colab import files
from transformers import pipeline
from PIL import ImageDraw

def generate_prompt(image_path, user_caption=None):
  """ Generate a prompt from user input or captioning using GPT2 """

  if user_caption:
    return user_caption

  image_to_text = pipeline("image-to-text", model="nlpconnect/vit-gpt2-image-captioning")
  result = image_to_text(image_path)
  
  return result[0]['generated_text']

def get_main_object_bbox(img: Image.Image, 
                         alpha_thresh: int = 10):
  
    """Extract the bounding box of the main object in an image by removing the background."""

    # Remove background
    img_rgba = rembg.remove(img).convert("RGBA")

    # Extract alpha and find non-transparent pixels
    alpha = np.array(img_rgba)[..., 3]
    ys, xs = np.where(alpha > alpha_thresh)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("No object detected.")

    # Bounding box
    left, top, right, bottom = xs.min(), ys.min(), xs.max(), ys.max()
    bbox = (left, top, right, bottom)

    # To preview main object area
    preview_img = img.copy()
    draw = ImageDraw.Draw(preview_img)
    draw.rectangle(bbox, outline="red", width=5)

    return bbox, preview_img

def infer_alignment(
    img:Image.Image,
    bbox,
    canvas_width: int,
    canvas_height: int,
    target_x_pos: str,  # 'Left', 'Middle', 'Right'
    target_y_pos: str,  # 'Top', 'Middle', 'Bottom'
) -> str:

    """
    Infer whether the image should be realigned to better center the main object
    according to the target horizontal and vertical position.
    """

    left, top, right, bottom = bbox
    cx = (left + right) / 2
    cy = (top + bottom) / 2
    img_width, img_height = img.size

    x_frac = cx / img_width # 0 = far left, 1 = far right
    y_frac = cy / img_height # 0 = top, 1 = bottom
  
    target_x_frac = {
        "Left": 0.2,
        "Middle": 0.5,
        "Right": 0.8
    }[target_x_pos]

    target_y_frac = {
        "Top": 0.2,
        "Middle": 0.5,
        "Bottom": 0.8
    }[target_y_pos]

    dx = target_x_frac - x_frac
    dy = target_y_frac - y_frac

    h_align = "Middle"
    v_align = "Middle"

    # If object is too far from target by more than threshold (say 0.1)
    if abs(dx) > 0.1:
        h_align = "Left" if dx < 0 else "Right"

    if abs(dy) > 0.1:
        v_align = "Top" if dy < 0 else "Bottom"

    # Prioritize whichever misalignment is bigger
    if abs(dx) > abs(dy):
        return h_align
    else:
        return v_align

def outpaint(image_path, 
             canvas_width, # Min: 720; max: 1536
             canvas_height, # Min: 720; max: 1536
             prompt,
             alignment,
             steps=8,
             seed=42):
  
  """Run the outpainting pipeline via API call"""

  client = Client("fffiloni/diffusers-image-outpaint")
  result = client.predict(
      image=handle_file(image_path),
      width=canvas_width,
      height=canvas_height,
      overlap_percentage=10,
      num_inference_steps=steps,
      resize_option="Full",
      custom_resize_percentage=50,
      prompt_input=prompt,
      alignment=alignment,
      overlap_left=True,
      overlap_right=True,
      overlap_top=True,
      overlap_bottom=True,
      api_name="/infer"
  )

  return result[1]