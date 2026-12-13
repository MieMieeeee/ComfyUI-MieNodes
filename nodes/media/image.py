import cv2
import numpy as np
import torch
import folder_paths
import os
import re
from decimal import Decimal
from math import isqrt
from pathlib import Path
try:
    from _mienodes_internal.core.utils import mie_log
except ImportError:
    from ...core.utils import mie_log

MY_CATEGORY = "🐑 MieNodes/🐑 Image Operator"


class ResizeImageByPixels:
    DESCRIPTION = "Resize an image batch to fit a per-image megapixel limit and align both dimensions."
    PIXELS_PER_MEGAPIXEL = 1_000_000
    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "width", "height")
    FUNCTION = "resize"
    CATEGORY = MY_CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "max_megapixels": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "step": 0.01,
                    "tooltip": "Maximum megapixels per image. 1 MP = 1,000,000 pixels. Use 0 to disable the limit.",
                }),
                "multiple": ("INT", {
                    "default": 64,
                    "min": 1,
                    "tooltip": "Align width and height down to this multiple, with a minimum of one multiple per side. Use 1 for no alignment.",
                }),
            },
            "optional": {
                "resize_mode": (["crop", "stretch", "pad"], {
                    "default": "crop",
                    "tooltip": "Crop from the center, stretch to fill, or fit the whole image and add black padding.",
                }),
            },
        }

    def resize(self, image, max_megapixels, multiple, resize_mode="crop"):
        _, height, width, _ = image.shape
        width_units = max(1, width // multiple)
        height_units = max(1, height // multiple)

        if max_megapixels:
            max_pixels = int(Decimal(str(max_megapixels)) * self.PIXELS_PER_MEGAPIXEL)
            unit_area = multiple * multiple
            area_limit = max_pixels // unit_area
            if area_limit < 1:
                minimum_megapixels = Decimal(unit_area) / self.PIXELS_PER_MEGAPIXEL
                raise ValueError(
                    f"max_megapixels must be at least {minimum_megapixels:f} when multiple is {multiple}."
                )

            if width_units * height_units > area_limit:
                # Fit the original aspect ratio to the budget and round down in grid units.
                width_units = max(1, isqrt(area_limit * width // height))
                height_units = max(1, isqrt(area_limit * height // width))
                # Clamping a thin side to one unit can put the long side over budget.
                if width_units >= height_units:
                    width_units = min(width_units, area_limit // height_units)
                else:
                    height_units = min(height_units, area_limit // width_units)

        target_width = width_units * multiple
        target_height = height_units * multiple
        if (target_width, target_height) == (width, height):
            return image, width, height

        pixels = image.movedim(-1, 1)
        content_width, content_height = target_width, target_height
        if resize_mode == "crop":
            crop_width = min(width, max(1, round(height * target_width / target_height)))
            crop_height = min(height, max(1, round(width * target_height / target_width)))
            left = (width - crop_width) // 2
            top = (height - crop_height) // 2
            pixels = pixels[..., top:top + crop_height, left:left + crop_width]
        elif resize_mode == "pad":
            content_width = min(target_width, max(1, round(width * target_height / height)))
            content_height = min(target_height, max(1, round(height * target_width / width)))

        if pixels.shape[-2:] != (content_height, content_width):
            # Antialiased interpolation needs float32 for half-precision inputs on CPU.
            if pixels.dtype in (torch.float16, torch.bfloat16):
                pixels = pixels.float()
            pixels = torch.nn.functional.interpolate(
                pixels,
                size=(content_height, content_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        pad_width = target_width - content_width
        pad_height = target_height - content_height
        if pad_width or pad_height:
            left, top = pad_width // 2, pad_height // 2
            pixels = torch.nn.functional.pad(pixels, (left, pad_width - left, top, pad_height - top))

        return pixels.movedim(1, -1).to(dtype=image.dtype), target_width, target_height


class SingleImageToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "video"}),
                "save_output": ("BOOLEAN", {"default": True}),
                "fps": ("INT", {"default": 25, "min": 1, "max": 60}),
                "duration": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 10000.0}),
                "translation_x": ("FLOAT", {"default": 0, "min": -100, "max": 100}),
                "translation_y": ("FLOAT", {"default": 0, "min": -100, "max": 100}),
                "scale": ("FLOAT", {"default": 1.1, "min": 0.1, "max": 10.0}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "create_video_from_images"
    CATEGORY = MY_CATEGORY
    OUTPUT_NODE = True

    def tensor_to_cv2(self, img_tensor):
        # Convert tensor from [H, W, C] and RGB to [H, W, C] and BGR for OpenCV
        img_np = img_tensor.cpu().numpy() * 255.0
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    def _translate_image(self, img, translation):
        height, width = img.shape[:2]
        tx = int(width * translation[0] / 100)
        ty = int(height * translation[1] / 100)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv2.warpAffine(img, M, (width, height))
        return translated

    def _crop_black_borders(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        coords = cv2.findNonZero(thresh)
        if coords is None:
            return img
        x, y, w, h = cv2.boundingRect(coords)
        return img[y:y+h, x:x+w]

    def _scale_image(self, img, scale, target_size):
        if scale <= 1:
            return cv2.resize(img, target_size)

        height, width = img.shape[:2]
        scaled_width = int(width * scale)
        scaled_height = int(height * scale)
        scaled = cv2.resize(img, (scaled_width, scaled_height))

        start_x = (scaled_width - target_size[0]) // 2
        start_y = (scaled_height - target_size[1]) // 2
        cropped = scaled[start_y:start_y+target_size[1], start_x:start_x+target_size[0]]
        return cropped

    def _transform_image(self, img, translation, scale):
        original_size = (img.shape[1], img.shape[0])
        translated = self._translate_image(img, translation)
        cropped = self._crop_black_borders(translated)
        transformed = self._scale_image(cropped, scale, original_size)
        return transformed

    def _improve_video_quality(self, video_path):
        """Re-encode the mp4v preview to h.264 (crf 18) in-process via PyAV.

        ComfyUI core pins ``av>=17.0.0``, so no external ffmpeg binary is
        spawned; if the re-encode fails for any reason the original video
        is kept.
        """
        temp_path = video_path + '.temp.mp4'
        try:
            import av
            mie_log(f"Improving video quality for {video_path}")
            with av.open(video_path) as inp, av.open(temp_path, 'w') as out:
                in_stream = inp.streams.video[0]
                out_stream = out.add_stream('libx264', rate=in_stream.average_rate)
                out_stream.width = in_stream.codec_context.width
                out_stream.height = in_stream.codec_context.height
                out_stream.pix_fmt = 'yuv420p'
                out_stream.options = {'preset': 'slow', 'crf': '18'}
                for frame in inp.decode(in_stream):
                    for packet in out_stream.encode(frame):
                        out.mux(packet)
                for packet in out_stream.encode():
                    out.mux(packet)
            os.replace(temp_path, video_path)
            mie_log(f"Video quality improved for {video_path}")
        except Exception as e:
            mie_log(f"h264 re-encode failed: {e}. The original video is kept.")
            if os.path.exists(temp_path):
                os.remove(temp_path)


    def create_video_from_images(self, images, filename_prefix, save_output, fps, duration, translation_x, translation_y, scale):
        if not images.any():
            raise ValueError("No images provided to create video.")

        # get output information
        output_dir = (
            folder_paths.get_output_directory()
            if save_output
            else folder_paths.get_temp_directory()
        )
        (
            full_output_folder,
            filename,
            _,
            subfolder,
            _,
        ) = folder_paths.get_save_image_path(filename_prefix, output_dir)

        # comfy counter workaround
        max_counter = 0
        if os.path.exists(full_output_folder):
            matcher = re.compile(rf"{re.escape(filename)}_(\d+)\D*\.mp4", re.IGNORECASE)
            for f in os.listdir(full_output_folder):
                match = matcher.match(f)
                if match:
                    max_counter = max(max_counter, int(match.group(1)))

        counter = max_counter + 1
        output_filename = f"{filename}_{counter:05d}.mp4"
        output_path = os.path.join(full_output_folder, output_filename)

        mie_log(f"Start creating video with {len(images)} images.")
        mie_log(f"Parameters: output_path={output_path}, fps={fps}, duration={duration}, translation_x={translation_x}, translation_y={translation_y}, scale={scale}")

        # Ensure output directory exists
        if not os.path.exists(full_output_folder):
            os.makedirs(full_output_folder)

        first_image_cv2 = self.tensor_to_cv2(images[0])
        reference_size = (first_image_cv2.shape[1], first_image_cv2.shape[0])

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, reference_size)

        try:
            for i in range(images.shape[0]):
                img_cv2 = self.tensor_to_cv2(images[i])

                transformed = self._transform_image(
                    img_cv2,
                    [translation_x, translation_y],
                    scale
                )

                if transformed.shape[:2] != (reference_size[1], reference_size[0]):
                    transformed = cv2.resize(transformed, reference_size)

                n_frames = int(duration * fps)
                for _ in range(n_frames):
                    out.write(transformed)
        finally:
            out.release()

        self._improve_video_quality(output_path)

        mie_log(f"Video created successfully at {output_path}")
        return (output_path,)


class AddNumberWatermarkForImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "start_number": ("INT", {"default": 1, "min": -2147483648, "max": 2147483647}),
                "position_x": ("FLOAT", {"default": 95.0, "min": 0.0, "max": 100.0}),  # percent of width
                "position_y": ("FLOAT", {"default": 95.0, "min": 0.0, "max": 100.0}),  # percent of height
                "font_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0}),
                "color_r": ("INT", {"default": 255, "min": 0, "max": 255}),
                "color_g": ("INT", {"default": 255, "min": 0, "max": 255}),
                "color_b": ("INT", {"default": 255, "min": 0, "max": 255}),
                "thickness": ("INT", {"default": 2, "min": 1, "max": 20}),
                "outline": ("BOOLEAN", {"default": True}),
                "outline_thickness": ("INT", {"default": 2, "min": 1, "max": 10}),
            },
            "optional": {
                # Optional (not required) so pre-existing saved workflows
                # without this widget keep evaluating at full opacity.
                "opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply_watermark"
    CATEGORY = MY_CATEGORY

    def _tensor_to_cv2(self, img_tensor):
        # img_tensor: [H, W, C], RGB, [0,1] float
        img_np = img_tensor.detach().cpu().numpy()
        img_np = (np.clip(img_np, 0.0, 1.0) * 255.0).astype(np.uint8)
        return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    def _cv2_to_tensor(self, img_bgr, device, dtype=torch.float32):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(img_rgb).to(device=device, dtype=dtype)
        return t

    def _draw_text_with_optional_outline(self, img_bgr, text, org, font_scale, color, thickness, outline, outline_thickness):
        font = cv2.FONT_HERSHEY_SIMPLEX
        x, y = org

        if outline:
            # Draw black outline by drawing text around the target position
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    cv2.putText(img_bgr, text, (x + dx, y + dy), font, font_scale, (0, 0, 0), thickness + outline_thickness, cv2.LINE_AA)

        cv2.putText(img_bgr, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    def apply_watermark(self, images, start_number, position_x, position_y, font_scale, color_r, color_g, color_b, thickness, outline, outline_thickness, opacity=1.0):
        if images is None or images.shape[0] == 0:
            raise ValueError("No images provided to watermark.")

        # Stale-session / cache-old front-ends may reach us with `opacity=None`
        # (the schema default wasn't applied). Coerce to the documented default.
        if opacity is None:
            opacity = 1.0

        mie_log(f"Applying numeric watermark to {images.shape[0]} images. start_number={start_number}, pos=({position_x}%, {position_y}%), font_scale={font_scale}, color=({color_r},{color_g},{color_b}), thickness={thickness}, outline={outline}, opacity={opacity}")

        device = images.device
        dtype = images.dtype
        alpha = float(max(0.0, min(1.0, opacity)))

        batch = images.shape[0]
        out_list = []

        for i in range(batch):
            number_text = str(start_number + i)
            img_bgr = self._tensor_to_cv2(images[i])

            h, w = img_bgr.shape[:2]
            font = cv2.FONT_HERSHEY_SIMPLEX
            # Measure text size to keep it inside the image
            (text_w, text_h), baseline = cv2.getTextSize(number_text, font, font_scale, thickness)

            # Place top-left of text bounding box according to percentage, then convert to baseline org
            x = int(np.clip(position_x / 100.0 * (w - text_w), 0, max(0, w - text_w)))
            y_top = int(np.clip(position_y / 100.0 * (h - text_h), 0, max(0, h - text_h)))
            # cv2.putText uses baseline y (bottom of text)
            y = y_top + text_h

            # Render the watermark fully opaque on a copy first
            rendered = img_bgr.copy()
            self._draw_text_with_optional_outline(
                rendered,
                number_text,
                (x, y),
                font_scale,
                (int(color_b), int(color_g), int(color_r)),  # BGR for OpenCV; inputs are RGB
                int(thickness),
                bool(outline),
                int(outline_thickness),
            )

            if alpha >= 1.0:
                img_bgr = rendered
            elif alpha > 0.0:
                # The fully-opaque render already encodes per-pixel glyph
                # coverage (anti-aliasing), so blending base and render by the
                # global opacity directly yields a uniform fade everywhere —
                # no extra coverage mask needed (that would square it).
                blended = (
                    img_bgr.astype(np.float32) * (1.0 - alpha)
                    + rendered.astype(np.float32) * alpha
                )
                img_bgr = np.clip(blended, 0, 255).astype(np.uint8)

            out_tensor = self._cv2_to_tensor(img_bgr, device=device, dtype=dtype)
            out_list.append(out_tensor)

        result = torch.stack(out_list, dim=0)
        return (result,)


class AddTextWatermarkForImage:
    # Candidate fonts: first one that exists on the system wins
    _FONT_PATHS = [
        "C:/Windows/Fonts/msyh.ttc",       # Microsoft YaHei (Windows)
        "C:/Windows/Fonts/msyhbd.ttc",      # Microsoft YaHei Bold
        "C:/Windows/Fonts/simhei.ttf",      # SimHei
        "C:/Windows/Fonts/arial.ttf",       # Arial fallback
    ]
    _cached_font_path = None

    @classmethod
    def _find_font(cls):
        if cls._cached_font_path is not None:
            return cls._cached_font_path
        for p in cls._FONT_PATHS:
            if os.path.exists(p):
                cls._cached_font_path = p
                return p
        cls._cached_font_path = ""
        return ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "text": ("STRING", {"default": "水印文字", "multiline": True}),
                "font_size": ("INT", {"default": 48, "min": 8, "max": 512, "step": 1}),
                "position_x": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0}),
                "position_y": ("FLOAT", {"default": 95.0, "min": 0.0, "max": 100.0}),
                "color_r": ("INT", {"default": 255, "min": 0, "max": 255}),
                "color_g": ("INT", {"default": 255, "min": 0, "max": 255}),
                "color_b": ("INT", {"default": 255, "min": 0, "max": 255}),
                "outline": ("BOOLEAN", {"default": True}),
                "outline_width": ("INT", {"default": 3, "min": 0, "max": 20}),
                "align": (["left", "center", "right"], {"default": "center"}),
            },
            "optional": {
                # Optional (not required) so pre-existing saved workflows
                # without this widget keep evaluating at full opacity.
                "opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply_watermark"
    CATEGORY = MY_CATEGORY

    def apply_watermark(self, images, text, font_size, position_x, position_y, color_r, color_g, color_b, outline, outline_width, align, opacity=1.0):
        from PIL import Image, ImageDraw, ImageFont

        try:
            # khatt draws Arabic joined and right to left, from an Arabic font
            # when the chosen one has no Arabic letters. Other text is still
            # drawn by Pillow exactly as before.
            from khatt import pillow as text_engine
        except ImportError:
            text_engine = None

        if images is None or images.shape[0] == 0:
            raise ValueError("No images provided to watermark.")

        # Stale-session / cache-old front-ends may reach us with `opacity=None`
        # (the schema default wasn't applied). Coerce to the documented default.
        if opacity is None:
            opacity = 1.0

        mie_log(f"Applying text watermark to {images.shape[0]} images. text={text!r}, font_size={font_size}, pos=({position_x}%, {position_y}%), align={align}, opacity={opacity}")

        device = images.device
        dtype = images.dtype
        batch = images.shape[0]
        out_list = []

        # Load font once
        font_path = self._find_font()
        if font_path:
            try:
                pil_font = ImageFont.truetype(font_path, font_size)
            except Exception:
                pil_font = ImageFont.load_default()
        else:
            pil_font = ImageFont.load_default()

        text_color = (int(color_r), int(color_g), int(color_b))
        outline_color = (0, 0, 0)
        # Global alpha (0..255) derived from opacity (0..1)
        global_alpha = int(round(max(0.0, min(1.0, opacity)) * 255))

        for i in range(batch):
            # tensor -> PIL (RGB)
            img_np = images[i].detach().cpu().numpy()
            img_np = (np.clip(img_np, 0.0, 1.0) * 255.0).astype(np.uint8)
            base_img = Image.fromarray(img_np, "RGB")
            w, h = base_img.size

            # Render the watermark fully opaque onto a transparent RGBA overlay,
            # then scale the overlay's alpha by `opacity` before compositing so
            # the whole watermark (fill + outline) becomes semi-transparent.
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Measure text bounding box (supports multiline)
            lines = text.split("\n")
            if text_engine is not None:
                bbox = text_engine.textbbox(draw, (0, 0), text, font=pil_font, align=align)
            elif len(lines) > 1:
                bbox = draw.multiline_textbbox((0, 0), text, font=pil_font)
            else:
                bbox = draw.textbbox((0, 0), text, font=pil_font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            # Position
            if align == "center":
                x = int(position_x / 100.0 * w - text_w / 2)
            elif align == "right":
                x = int(position_x / 100.0 * w - text_w)
            else:
                x = int(position_x / 100.0 * w)
            y = int(position_y / 100.0 * h - text_h / 2)

            # Clamp to image bounds
            x = max(0, min(x, w - text_w)) if text_w <= w else 0
            y = max(0, min(y, h - text_h)) if text_h <= h else 0

            # Draw outline (stroke) by drawing text multiple times with offset
            multiline = len(lines) > 1

            if multiline:
                draw_kw = {"font": pil_font, "fill": outline_color, "align": align}
            else:
                draw_kw = {"font": pil_font, "fill": outline_color}

            if outline and outline_width > 0:
                for dx in range(-outline_width, outline_width + 1):
                    for dy in range(-outline_width, outline_width + 1):
                        if dx == 0 and dy == 0:
                            continue
                        if text_engine is not None:
                            text_engine.text(
                                draw, (x + dx, y + dy), text, font=pil_font, fill=outline_color, align=align
                            )
                        elif multiline:
                            draw.multiline_text((x + dx, y + dy), text, **draw_kw)
                        else:
                            draw.text((x + dx, y + dy), text, **draw_kw)

            # Draw main text
            if text_engine is not None:
                text_engine.text(draw, (x, y), text, font=pil_font, fill=text_color, align=align)
            elif multiline:
                draw.multiline_text((x, y), text, font=pil_font, fill=text_color, align=align)
            else:
                draw.text((x, y), text, font=pil_font, fill=text_color)

            # Apply global opacity to the overlay's alpha channel
            if global_alpha < 255:
                overlay.putalpha(overlay.getchannel("A").point(lambda v: (v * global_alpha) // 255))

            # Composite watermark over the base image
            out_img = Image.alpha_composite(base_img.convert("RGBA"), overlay).convert("RGB")

            # PIL -> tensor
            out_np = np.array(out_img).astype(np.float32) / 255.0
            out_tensor = torch.from_numpy(out_np).to(device=device, dtype=dtype)
            out_list.append(out_tensor)

        result = torch.stack(out_list, dim=0)
        return (result,)

