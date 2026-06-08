import asyncio
import aiohttp
import sys
import os
import math
import numpy as np
from PIL import Image
import io
import equilib
from streetlevel import streetside

# Suffix-to-yaw map
SUFFIX_YAW_MAP = {
    "0_180": (0.0, math.pi),
    "90_270": (math.pi / 2.0, 3.0 * math.pi / 2.0)
}

def extract_perspective_pair(equi_pil_img, suffix):
    try:
        if equi_pil_img.width > 2048:
            equi_pil_img = equi_pil_img.resize((2048, 1024), Image.Resampling.LANCZOS)
            
        equi_arr = np.transpose(np.array(equi_pil_img.convert("RGB")), (2, 0, 1))
        equi2pers = equilib.Equi2Pers(height=518, width=518, fov_x=90)
        
        yaw_a, yaw_b = SUFFIX_YAW_MAP.get(suffix, (0.0, math.pi))
        
        crop_a_arr = equi2pers(equi_arr, rots={'roll': 0, 'pitch': 0, 'yaw': yaw_a})
        crop_b_arr = equi2pers(equi_arr, rots={'roll': 0, 'pitch': 0, 'yaw': yaw_b})
        
        crop_a_pil = Image.fromarray(np.transpose(crop_a_arr, (1, 2, 0)).astype('uint8'))
        crop_b_pil = Image.fromarray(np.transpose(crop_b_arr, (1, 2, 0)).astype('uint8'))
        
        img1_bytes = io.BytesIO()
        crop_a_pil.save(img1_bytes, format='JPEG', quality=90)
        
        img2_bytes = io.BytesIO()
        crop_b_pil.save(img2_bytes, format='JPEG', quality=90)
        
        return img1_bytes.getvalue(), img2_bytes.getvalue()
    except Exception as e:
        print(f"Error in extract_perspective_pair: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def extract_perspective_pair_from_cube(cube_pil_img, suffix):
    try:
        print(f"Converting PIL to numpy array...")
        cube_arr = np.transpose(np.array(cube_pil_img.convert('RGB')), (2, 0, 1))
        print(f"cube_arr shape: {cube_arr.shape}")
        
        print(f"Running equilib.cube2equi...")
        # Convert 6:1 cubemap horizon to 2:1 equirectangular of size 2048x1024
        equi_arr = equilib.cube2equi(cube_arr, cube_format='horizon', height=1024, width=2048)
        print(f"equi_arr shape: {equi_arr.shape}")
        
        # Convert back to PIL image
        equi_arr_t = np.transpose(equi_arr, (1, 2, 0)).astype('uint8')
        equi_pil = Image.fromarray(equi_arr_t)
        
        # Use existing reproject function
        return extract_perspective_pair(equi_pil, suffix)
    except Exception as e:
        print(f"Error in extract_perspective_pair_from_cube: {e}")
        import traceback
        traceback.print_exc()
        return None, None

async def test_single():
    pano_id = 1277657433
    suffix = "0_180"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    async with aiohttp.ClientSession(headers=headers) as session:
        print(f"Testing find_panorama_by_id_async for {pano_id}...")
        try:
            pano = await streetside.find_panorama_by_id_async(pano_id, session)
            if pano:
                print(f"Fetching panorama image...")
                img_cube = await streetside.get_panorama_async(pano, session)
                print(f"Image fetched: size={img_cube.size if img_cube else None}")
                
                print("Running extract_perspective_pair_from_cube...")
                bytes_a, bytes_b = extract_perspective_pair_from_cube(img_cube, suffix)
                if bytes_a and bytes_b:
                    print(f"SUCCESS: extracted pair! sizes = {len(bytes_a)}, {len(bytes_b)}")
                else:
                    print("FAILED to extract perspective pair.")
            else:
                print("No panorama found by ID.")
        except Exception as e:
            print(f"Exception: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_single())
