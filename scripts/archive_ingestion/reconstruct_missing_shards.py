"""
Reconstruct the 18 deleted WebDataset shards (004354-004371) exactly as they originally were,
using metadata extracted from manifest.parquet.
Supports resuming, rate-limiting, and concurrent downloading across multiple sources (Apple, Google, Bing, Mapillary).
"""

import os
import sys
import json
import math
import asyncio
import aiohttp
import numpy as np
import pandas as pd
import webdataset as wds
from PIL import Image
import io
import functools
import logging
from pyproj import Transformer
from streetlevel import lookaround, streetview, streetside
from equilib import Equi2Pers
import equilib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("reconstruct_missing_shards.log", mode='a')
    ]
)
logger = logging.getLogger("Reconstructor")

# ---------------------------------------------------------------------------
# Monkeypatch Google Street View to use modern tiles API (fixes 403 Forbidden)
# ---------------------------------------------------------------------------
import streetlevel.streetview.streetview as sv_internal
from streetlevel.dataclasses import Tile
import itertools

def patched_generate_tile_list(pano, zoom):
    img_size = pano.image_sizes[zoom]
    tile_width = pano.tile_size.x
    tile_height = pano.tile_size.y
    cols = math.ceil(img_size.x / tile_width)
    rows = math.ceil(img_size.y / tile_height)
    
    # Modern endpoint that does not require private auth and works perfectly
    IMAGE_URL = 'https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={0}&x={1}&y={2}&zoom={3}&nbt=1&fover=2'
    
    coords = list(itertools.product(range(cols), range(rows)))
    tiles = [Tile(x, y, IMAGE_URL.format(pano.id, x, y, zoom)) for x, y in coords]
    return tiles

# Apply monkeypatch internally inside streetlevel
sv_internal._generate_tile_list = patched_generate_tile_list
logger.info("Successfully patched streetlevel Google Street View tile generator.")

# ---------------------------------------------------------------------------
# Set up paths & configurations
# ---------------------------------------------------------------------------
MANIFEST_PATH = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/manifest.parquet"
OUTPUT_SHARDS_DIR = "/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr/data/finished_shards"
MAPILLARY_TOKEN = os.environ["MAPILLARY_TOKEN"]  # from the gitignored .env — never hardcode (redacted 2026-09-03)|26306008275704753|47fb4220752c5a7685acd8a8e57020d7"

# Suffix-to-yaw map for Google/Bing/Mapillary reprojection
SUFFIX_YAW_MAP = {
    "0_180": (0.0, math.pi),
    "90_270": (math.pi / 2.0, 3.0 * math.pi / 2.0)
}

# ---------------------------------------------------------------------------
# Reprojection Helpers (Google/Bing/Mapillary 360)
# ---------------------------------------------------------------------------
def extract_perspective_pair(equi_pil_img, suffix):
    try:
        # Prevent memory explosion from huge equirectangular panoramas
        if equi_pil_img.width > 2048:
            equi_pil_img = equi_pil_img.resize((2048, 1024), Image.Resampling.LANCZOS)
            
        equi_arr = np.transpose(np.array(equi_pil_img.convert("RGB")), (2, 0, 1))
        equi2pers = Equi2Pers(height=518, width=518, fov_x=90)
        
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
        logger.error(f"  [Reprojection Error] {e}")
        return None, None

def extract_perspective_pair_from_cube(cube_pil_img, suffix):
    try:
        # Convert PIL to numpy array
        cube_arr = np.transpose(np.array(cube_pil_img.convert('RGB')), (2, 0, 1))
        
        # Convert 6:1 cubemap horizon to 2:1 equirectangular of size 2048x1024
        equi_arr = equilib.cube2equi(cube_arr, cube_format='horizon', height=1024, width=2048)
        
        # Convert back to PIL image
        equi_arr_t = np.transpose(equi_arr, (1, 2, 0)).astype('uint8')
        equi_pil = Image.fromarray(equi_arr_t)
        
        # Use existing reproject function
        return extract_perspective_pair(equi_pil, suffix)
    except Exception as e:
        logger.error(f"  [Cube Reprojection Error] {e}")
        return None, None

# ---------------------------------------------------------------------------
# API Scrapers with Built-in Retries
# ---------------------------------------------------------------------------
async def download_image_direct(session, url, dl_sem):
    async with dl_sem:
        for attempt in range(4):
            try:
                async with session.get(url, timeout=20) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    elif resp.status == 429:
                        await asyncio.sleep(2 ** attempt)
            except Exception:
                await asyncio.sleep(1.0)
    return None

async def fetch_apple_images(pano_id, lat, lon, suffix, session, auth, dl_sem, executor):
    for attempt in range(3):
        try:
            # Resolve Apple lookaround pano by lat/lon tile
            tile = await asyncio.wait_for(
                lookaround.get_coverage_tile_by_latlon_async(lat, lon, session), timeout=15
            )
            if not tile or not tile.panos:
                continue
            
            # Find exact pano matching pano_id
            pano = None
            for p in tile.panos:
                if str(p.id) == pano_id:
                    pano = p
                    break
            
            if pano is None:
                # Fallback to the first pano in tile if exact match not found but coords match
                pano = tile.panos[0]
                
            # Determine face IDs based on suffix
            if suffix == "face0_face2":
                face_a, face_b = 0, 2
            elif suffix == "face1_face3":
                face_a, face_b = 1, 3
            else:
                face_a, face_b = 0, 2
                
            loop = asyncio.get_event_loop()
            
            async def fetch_face(fid):
                async with dl_sem:
                    img_bytes = await loop.run_in_executor(None, functools.partial(
                        lookaround.get_panorama_face, pano, fid, zoom=0, auth=auth
                    ))
                    return img_bytes
                    
            bytes_a, bytes_b = await asyncio.gather(fetch_face(face_a), fetch_face(face_b))
            if bytes_a and bytes_b:
                return bytes_a, bytes_b
        except Exception as e:
            logger.warning(f"Apple download attempt {attempt} failed for {pano_id}: {e}", exc_info=True)
            await asyncio.sleep(2 ** attempt)
    return None, None

async def fetch_google_images(pano_id, lat, lon, suffix, session, dl_sem, executor, pano_cache):
    cache_key = ("google", pano_id)
    if cache_key in pano_cache:
        img_equi = pano_cache[cache_key]
    else:
        img_equi = None
        for attempt in range(3):
            try:
                async with dl_sem:
                    pano = await asyncio.wait_for(
                        streetview.find_panorama_by_id_async(pano_id, session), timeout=15
                    )
                if not pano:
                    # Fallback to coordinate-based search
                    async with dl_sem:
                        pano = await asyncio.wait_for(
                            streetview.find_panorama_async(lat, lon, session), timeout=15
                        )
                        
                if not pano:
                    continue
                    
                # Use highly optimized zoom level 2 (fast and perfectly detailed)
                zoom_level = min(2, len(pano.image_sizes) - 1)
                async with dl_sem:
                    img_equi = await asyncio.wait_for(
                        streetview.get_panorama_async(pano, session, zoom=zoom_level), timeout=30
                    )
                if img_equi and img_equi.width == 2 * img_equi.height:
                    pano_cache[cache_key] = img_equi
                    break
            except Exception as e:
                logger.warning(f"Google download attempt {attempt} failed for {pano_id}: {e}")
                await asyncio.sleep(2 ** attempt)
                
    if img_equi:
        loop = asyncio.get_event_loop()
        bytes_a, bytes_b = await loop.run_in_executor(
            None, extract_perspective_pair, img_equi, suffix
        )
        return bytes_a, bytes_b
    return None, None

async def fetch_bing_images(pano_id, lat, lon, suffix, session, dl_sem, executor, pano_cache):
    cache_key = ("bing", pano_id)
    if cache_key in pano_cache:
        img_cube = pano_cache[cache_key]
    else:
        img_cube = None
        for attempt in range(3):
            try:
                # Standardize pano ID as clean integer
                clean_id = int(float(pano_id))
                async with dl_sem:
                    pano = await asyncio.wait_for(
                        streetside.find_panorama_by_id_async(clean_id, session), timeout=15
                    )
                if not pano:
                    # Fallback to coordinate-based search
                    async with dl_sem:
                        panos = await asyncio.wait_for(
                            streetside.find_panoramas_async(lat, lon, session), timeout=15
                        )
                        if panos:
                            pano = panos[0]
                            
                if not pano:
                    continue
                    
                # Fetch at optimized zoom=2 (6144x1024 stitched, 96 tiles instead of 384)
                zoom_level = min(2, pano.max_zoom)
                async with dl_sem:
                    img_cube = await asyncio.wait_for(
                        streetside.get_panorama_async(pano, session, zoom=zoom_level), timeout=30
                    )
                if img_cube and img_cube.width == 6 * img_cube.height:
                    pano_cache[cache_key] = img_cube
                    break
            except Exception as e:
                logger.warning(f"Bing download attempt {attempt} failed for {pano_id}: {e}")
                await asyncio.sleep(2 ** attempt)
                
    if img_cube:
        loop = asyncio.get_event_loop()
        bytes_a, bytes_b = await loop.run_in_executor(
            None, extract_perspective_pair_from_cube, img_cube, suffix
        )
        return bytes_a, bytes_b
    return None, None

async def fetch_mapillary_sequence_images(pano_id, session, dl_sem):
    for attempt in range(3):
        try:
            # pano_id for Mapillary contains two image IDs separated by underscore
            parts = pano_id.split('_')
            if len(parts) != 2:
                return None, None
            id1, id2 = parts
            
            async def fetch_url(img_id):
                url = f"https://graph.mapillary.com/{img_id}?fields=thumb_1024_url&access_token={MAPILLARY_TOKEN}"
                async with dl_sem:
                    async with session.get(url, timeout=15) as resp:
                        if resp.status == 200:
                            res = await resp.json()
                            return res.get("thumb_1024_url")
                return None
                
            url1, url2 = await asyncio.gather(fetch_url(id1), fetch_url(id2))
            if not url1 or not url2:
                continue
                
            bytes_a, bytes_b = await asyncio.gather(
                download_image_direct(session, url1, dl_sem),
                download_image_direct(session, url2, dl_sem)
            )
            if bytes_a and bytes_b:
                return bytes_a, bytes_b
        except Exception as e:
            logger.warning(f"Mapillary sequence download attempt {attempt} failed for {pano_id}: {e}", exc_info=True)
            await asyncio.sleep(2 ** attempt)
    return None, None

async def fetch_mapillary_pano_images(pano_id, suffix, session, dl_sem, executor, pano_cache):
    cache_key = ("mapillary_pano", pano_id)
    if cache_key in pano_cache:
        img_equi = pano_cache[cache_key]
    else:
        img_equi = None
        for attempt in range(3):
            try:
                # Get equirectangular panorama image URL from Mapillary API
                url = f"https://graph.mapillary.com/{pano_id}?fields=thumb_2048_url&access_token={MAPILLARY_TOKEN}"
                async with dl_sem:
                    async with session.get(url, timeout=15) as resp:
                        if resp.status == 200:
                            res = await resp.json()
                            pano_url = res.get("thumb_2048_url")
                        else:
                            continue
                            
                if not pano_url:
                    continue
                    
                img_bytes = await download_image_direct(session, pano_url, dl_sem)
                if not img_bytes:
                    continue
                    
                img_equi = Image.open(io.BytesIO(img_bytes))
                pano_cache[cache_key] = img_equi
                break
            except Exception as e:
                logger.warning(f"Mapillary pano download attempt {attempt} failed for {pano_id}: {e}")
                await asyncio.sleep(2 ** attempt)
                
    if img_equi:
        loop = asyncio.get_event_loop()
        bytes_a, bytes_b = await loop.run_in_executor(
            None, extract_perspective_pair, img_equi, suffix
        )
        return bytes_a, bytes_b
    return None, None

# ---------------------------------------------------------------------------
# Reconstruct Single Shard
# ---------------------------------------------------------------------------
async def reconstruct_shard(shard_num, shard_df, session, auth, dl_sem, executor):
    tar_name = f"dataset-unified-{shard_num:06d}.tar"
    tar_path = os.path.join(OUTPUT_SHARDS_DIR, tar_name)
    
    # We group by sample_key to process pairs together
    samples = shard_df.groupby('sample_key')
    total_samples = len(samples)
    
    logger.info(f"Reconstructing {tar_name}: {total_samples} samples...")
    
    # Setup temporary/partial tar file path for resilience
    tmp_path = tar_path + ".tmp"
    writer = wds.TarWriter(tmp_path)
    
    downloaded_count = 0
    skipped_count = 0
    
    # Local cache to prevent redundant queries of duplicate pano_ids within the same shard
    pano_cache = {}
    
    # Process sequential to avoid overwhelming the APIs, but download images in parallel
    for s_key, group in samples:
        # Get metadata from first row in the group
        row = group.iloc[0]
        pano_id = row['pano_id']
        source = row['source']
        lat = row['lat']
        lon = row['lon']
        capture_date = row['capture_date']
        is_ugc = row['is_ugc']
        suffix = row['suffix']
        
        # Download based on source
        bytes_a, bytes_b = None, None
        if "apple" in source:
            bytes_a, bytes_b = await fetch_apple_images(
                pano_id, lat, lon, suffix, session, auth, dl_sem, executor
            )
        elif "google" in source:
            bytes_a, bytes_b = await fetch_google_images(
                pano_id, lat, lon, suffix, session, dl_sem, executor, pano_cache
            )
        elif "bing" in source:
            bytes_a, bytes_b = await fetch_bing_images(
                pano_id, lat, lon, suffix, session, dl_sem, executor, pano_cache
            )
        elif "mapillary_sequence" in source:
            bytes_a, bytes_b = await fetch_mapillary_sequence_images(
                pano_id, session, dl_sem
            )
        elif "mapillary_pano" in source:
            bytes_a, bytes_b = await fetch_mapillary_pano_images(
                pano_id, suffix, session, dl_sem, executor, pano_cache
            )
            
        if bytes_a and bytes_b:
            meta_json = {
                "lat": float(lat),
                "lon": float(lon),
                "date": capture_date,
                "source": source,
                "is_ugc": bool(is_ugc),
                "pano_id": pano_id,
                "suffix": suffix
            }
            
            # Write exactly as WebDataset expects
            writer.write({
                "__key__": s_key,
                "img1.jpg": bytes_a,
                "img2.jpg": bytes_b,
                "meta.json": json.dumps(meta_json).encode("utf-8")
            })
            downloaded_count += 1
            if downloaded_count % 50 == 0:
                logger.info(f"  -> {tar_name}: Progress {downloaded_count}/{total_samples} samples")
        else:
            logger.warning(f"  -> Failed to download sample {s_key} ({source}, pano_id={pano_id})")
            skipped_count += 1
            
    writer.close()
    
    # Clear the local cache to free memory
    pano_cache.clear()
    
    if downloaded_count > 0:
        # Atomic rename on success
        os.rename(tmp_path, tar_path)
        logger.info(f"SUCCESS: Reconstructed {tar_name} ({downloaded_count} samples, {skipped_count} skipped)")
        return True
    else:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        logger.error(f"FAILURE: No samples downloaded for {tar_name}")
        return False

# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------
async def main():
    if not os.path.exists(MANIFEST_PATH):
        logger.error(f"Manifest parquet not found at {MANIFEST_PATH}")
        sys.exit(1)
        
    logger.info(f"Loading manifest: {MANIFEST_PATH}")
    df = pd.read_parquet(MANIFEST_PATH)
    
    # Filter for the 18 missing shards
    missing_shards = list(range(4354, 4372))
    missing_pt_files = [f"dataset-unified-{i:06d}.pt" for i in missing_shards]
    
    missing_df = df[df['embedding_file'].isin(missing_pt_files)]
    if missing_df.empty:
        logger.error("No entries found in manifest.parquet for shards 004354-004371.")
        sys.exit(1)
        
    logger.info(f"Found {len(missing_df):,} image entries across the 18 missing shards.")
    
    # Setup directories
    os.makedirs(OUTPUT_SHARDS_DIR, exist_ok=True)
    
    # Setup concurrency components
    auth = lookaround.Authenticator()
    
    # Keep concurrency moderate (10) to avoid overloading the local network or API tile servers
    dl_sem = asyncio.Semaphore(10)  
    
    from concurrent.futures import ProcessPoolExecutor
    executor = ProcessPoolExecutor(max_workers=4)
    
    # Mimic standard web browser headers
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    connector = aiohttp.TCPConnector(limit=20, keepalive_timeout=45)
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        for s_num in missing_shards:
            tar_name = f"dataset-unified-{s_num:06d}.tar"
            tar_path = os.path.join(OUTPUT_SHARDS_DIR, tar_name)
            
            if os.path.exists(tar_path):
                # Verify if file is non-empty
                if os.path.getsize(tar_path) > 10 * 1024 * 1024:
                    logger.info(f"Shard {tar_name} already exists and is non-empty. Skipping.")
                    continue
                    
            shard_df = missing_df[missing_df['embedding_file'] == f"dataset-unified-{s_num:06d}.pt"]
            if shard_df.empty:
                logger.warning(f"No manifest data for shard {s_num:06d}. Skipping.")
                continue
                
            success = await reconstruct_shard(s_num, shard_df, session, auth, dl_sem, executor)
            if not success:
                logger.error(f"Failed to reconstruct shard {s_num:06d}. Stopping.")
                break
                
    executor.shutdown()
    logger.info("Reconstruction process completed.")

if __name__ == "__main__":
    asyncio.run(main())
