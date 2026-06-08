import asyncio
import aiohttp
from streetlevel import streetside

async def test_float_id():
    # Bing pano ID with decimal point
    float_id = 1277657433.0
    str_float_id = "1277657433.0"
    
    async with aiohttp.ClientSession() as session:
        print("Testing with FLOAT ID (1277657433.0):")
        try:
            pano_float = await streetside.find_panorama_by_id_async(float_id, session)
            print(f"  Result: {pano_float}")
        except Exception as e:
            print(f"  Exception: {e}")
            
        print("\nTesting with STRING FLOAT ID ('1277657433.0'):")
        try:
            pano_str_float = await streetside.find_panorama_by_id_async(str_float_id, session)
            print(f"  Result: {pano_str_float}")
        except Exception as e:
            print(f"  Exception: {e}")

if __name__ == "__main__":
    asyncio.run(test_float_id())
