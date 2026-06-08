import asyncio
import aiohttp
from streetlevel import streetside

async def test_zooms():
    pano_id = 1277657433
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    async with aiohttp.ClientSession(headers=headers) as session:
        pano = await streetside.find_panorama_by_id_async(pano_id, session)
        if not pano:
            print("Pano not found.")
            return
            
        print(f"Pano found. Max zoom level: {pano.max_zoom}")
        
        # Test Zoom 2, 3, and 4
        for zoom in [2, 3, 4]:
            try:
                print(f"\nFetching image at zoom={zoom}...")
                img = await streetside.get_panorama_async(pano, session, zoom=zoom)
                if img:
                    print(f"  SUCCESS! Zoom {zoom} image size: {img.size}")
                else:
                    print(f"  FAILED to get image for Zoom {zoom}")
            except Exception as e:
                print(f"  Exception at zoom {zoom}: {e}")

if __name__ == "__main__":
    asyncio.run(test_zooms())
