import torch
import pydiffvg
from PIL import Image
import os
import numpy as np
from svgpathtools import CubicBezier
from svgpathtools import svg2paths2
from io import StringIO
import tempfile
import torch.nn.functional as F
import io
from torchvision.transforms.functional import normalize
import re
import matplotlib.pyplot as plt

def denormalize_points(points, scaling_factor, canvas_width):
    points = points.clone()
    points = points / scaling_factor
    points = (points + 1) / 2
    points = points * canvas_width
    return points

def load_compressed_npz(file_path, svg_keys=[], features_key="CLIPMiddle_layer4_features"):
    """Load compressed .npz file and reconstruct the original objects."""
    data = np.load(file_path, allow_pickle=True)

    # Reconstruct the image from bytes
    img_bytes = data["image"].tobytes()
    image = Image.open(io.BytesIO(img_bytes))

    result = {"image": image}

    if "mask" in data:
        result["mask"] = torch.from_numpy(data["mask"]).float()

    if "attn_map" in data:
        result["attn_map"] = torch.from_numpy(data["attn_map"])

    if features_key in data:
        result[features_key] = torch.from_numpy(data[features_key])

    for key in svg_keys:
        if key in data:
            result[key] = data[key].item()

    return result

def load_entry(file_path, svg_keys=[], features_key="CLIPMiddle_layer4_features"):
    """
    Load a .npy or .npz file into a Python dict.
    """
    ext = os.path.splitext(os.path.basename(file_path))[-1]
    if ext == ".npy":
        return np.load(file_path, allow_pickle=True).item()
    elif ext == ".npz":
        return load_compressed_npz(file_path, svg_keys, features_key)
    else:
        raise ValueError(f"Unsupported file type: {file_path}. Only '.npy' and '.npz' are allowed.")
  

def generate_svg_content(canvas_width, canvas_height, shapes, shape_groups):
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".svg") as temp_file:
        temp_filename = temp_file.name
    
    # Save the SVG to the temporary file
    pydiffvg.save_svg(temp_filename, canvas_width, canvas_height, shapes, shape_groups)
    
    # Read the SVG content from the temporary file
    with open(temp_filename, "r") as file:
        svg_content = file.read()
    
    # Clean up the temporary file
    os.remove(temp_filename)
    
    return svg_content

def render_paths(control_points, canvas_width, canvas_height, save_svg=False, return_svg_content=False, output_dir="", name=""):
    shapes = []
    shape_groups = []
    num_paths = control_points.shape[0]  # control_points is [num_paths, 4, 2]
    
    for i in range(num_paths):
        path_points = control_points[i] # shape [4, 2]
        path = pydiffvg.Path(num_control_points=torch.tensor([2]),
                        points=path_points,
                        stroke_width=torch.tensor(1.0),
                        is_closed=False)
        shapes.append(path)
        shape_group = pydiffvg.ShapeGroup(shape_ids=torch.tensor([len(shapes) - 1]),
                                        fill_color=None,
                                        stroke_color=torch.tensor([0.0, 0.0, 0.0, 1.0]))
        shape_groups.append(shape_group)

    scene_args = pydiffvg.RenderFunction.serialize_scene(canvas_width, canvas_height, shapes, shape_groups)
    render = pydiffvg.RenderFunction.apply
    img = render(canvas_width, canvas_height, 2, 2, 0, None, *scene_args)

    svg_content= None 
    if return_svg_content:
        svg_content = generate_svg_content(canvas_width, canvas_height, shapes, shape_groups)

    if save_svg:
        pydiffvg.save_svg('{}/{}.svg'.format(output_dir, name), canvas_width, canvas_height, shapes, shape_groups)
    
    return img ,svg_content

def rander_image_from_points(control_points_batch, canvas_width, canvas_height, return_svg_content=False):
    #control_points_batch shape (bs, num_paths, 4,2 )
    # Render the images from the control points in parallel using map
    device = control_points_batch.device
    bs = control_points_batch.shape[0]


    results = list(map(lambda args: render_paths(*args, return_svg_content=return_svg_content), 
                   zip(control_points_batch, 
                       [canvas_width] * bs, 
                       [canvas_height] * bs)))

    # Separate the results into two lists: images and svg_content_list
    images, svg_content_list = zip(*results)

    # Convert the tuples to lists if needed
    images = list(images)
    svg_content_list = list(svg_content_list)

    
    # Stack the rendered images and move to device
    rendered_images = torch.stack(images).to(device)
    
    # batch processing to the images
    opacity = rendered_images[:, :, :, 3:4]
    rendered_images_final = opacity * rendered_images[:, :, :, :3] + torch.ones(rendered_images.shape[0], rendered_images.shape[1], rendered_images.shape[2], 3, device=device) * (1 - opacity)
    rendered_images_final = rendered_images_final[:, :, :, :3]
    return rendered_images_final, svg_content_list

def render_image_from_norm_points(points, scaling_factor, canvas_size= 224): 
    #return list of rendered images in the length of the batch
    #convert the normalized points back to the original range 
    points = points / scaling_factor
    points = (points + 1) / 2
    points = points * canvas_size
    # Create rander image from control_points (sample)
    net_rendered_image, _ = rander_image_from_points(points,canvas_size, canvas_size)
    output_sketch_lst= [convert_image_to_pil(img) for img in net_rendered_image]
    return output_sketch_lst

def convert_image_to_pil(img):
    sketch=img.cpu().detach().numpy()
    sketch = Image.fromarray((sketch * 255).astype('uint8'), 'RGB')
    return sketch

def create_masked_image(image, mask):
    # Convert the image to a numpy array and normalize
    im_np = np.array(image)
    im_np = im_np / im_np.max()

     # Apply mask to the image
    im_np = np.expand_dims(mask, axis=-1) * im_np
    im_np[mask < mask.mean()] = 1

    # Convert back to an image
    im_final = (im_np / im_np.max() * 255).astype(np.uint8)
    masked_im = Image.fromarray(im_final)
    return masked_im 

def get_mask(im: Image, device, model):
    # preprocess image
    orig_im = np.array(im)
    # orig_im_size = orig_im.shape[0:2]
    im_tensor = torch.tensor(orig_im, dtype=torch.float32).permute(2,0,1)
    im_tensor = F.interpolate(torch.unsqueeze(im_tensor,0), size=(1024,1024), mode='bilinear')
    image = torch.divide(im_tensor, 255.0)
    image_pre = normalize(image,[0.5,0.5,0.5],[1.0,1.0,1.0]).to(device)
    with torch.no_grad():
        result=model(image_pre)[0][0]
        result = result.squeeze().cpu()
    # postprocess image
    result = (result - torch.min(result)) / (torch.max(result) - torch.min(result))
    return result


def get_features_dim(image_features_type):
    if image_features_type=="CLIPMiddle_layer3":
        return (512,28)
    elif image_features_type=="CLIPMiddle_layer4":
        return (1024,14)
    elif image_features_type=="CLIPMiddle_layer5":
        return (2048,7)
    elif image_features_type=="DINO2":
        return (1536,16)

def parse_svg_size(val: str):
    if val is None:
        return None
    return float(re.sub(r"[a-zA-Z%]+", "", val))  # remove "px", "%", etc.

def extract_control_points_from_svg(svg_content):
    # Use StringIO to simulate a file object from the SVG string content
    paths, attributes, svg_attributes = svg2paths2(StringIO(svg_content))
    control_points = []
    for path in paths:
        path_control_points = []
        for segment in path:
            if isinstance(segment, CubicBezier):
                # Collect the 4 control points for this segment
                path_control_points.append([segment.start.real, segment.start.imag])  # Start point
                path_control_points.append([segment.control1.real, segment.control1.imag])  # Control point 1
                path_control_points.append([segment.control2.real, segment.control2.imag])  # Control point 2
                path_control_points.append([segment.end.real, segment.end.imag])  # End point
    
        control_points.append(path_control_points)

    canvas_size = parse_svg_size(svg_attributes.get("width"))
    points= torch.tensor(control_points) #(num_paths, 4, 2)
    return points, canvas_size

def log_model_prediction(x0_sketch, xt_sketch, predict_x0_sketch, t, quartile, step):
    # Create a figure with 1 row and 3 columns
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Display the images with titles
    axs[0].imshow(x0_sketch)
    axs[0].set_title("x0_sketch")
    axs[0].axis('off')  # Remove the axes

    axs[1].imshow(xt_sketch)
    axs[1].set_title(f"x{t}_sketch")  # Replace 't' with the value of t
    axs[1].axis('off')

    axs[2].imshow(predict_x0_sketch)
    axs[2].set_title("predict_x0_sketch")
    axs[2].axis('off')

    # Tight layout to avoid overlapping
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)  # Manually adjust the top spacing

    # Log the entire grid as one entity to WandB with the correct naming and step
    wandb.log({f"model prediction quartile {quartile}": wandb.Image(fig)}, step=step)

    # Close the figure after logging to release memory
    plt.close(fig)