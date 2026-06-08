import asyncio
import aiohttp
from streetlevel import streetside

async def test_exact_session():
    pano_id = 1277657433
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    connector = aiohttp.TCPConnector(limit=20, keepalive_timeout=45)
    
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        print("Testing streetside.find_panorama_by_id_async...")
        try:
            pano = await streetside.find_panorama_by_id_async(pano_id, session)
            print(f"  Result: {pano}")
            if pano:
                print("Testing streetside.get_panorama_async...")
                img = await streetside.get_panorama_async(pano, session)
                print(f"  Image returned: {img.size if img else None}")
        except Exception as e:
            print(f"  Exception: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_exact_session())
