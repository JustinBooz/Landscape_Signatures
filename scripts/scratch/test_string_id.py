import asyncio
import aiohttp
from streetlevel import streetside

async def test_string_id():
    # Test integer ID
    int_id = 1277657433
    # Test string ID
    str_id = "1277657433"
    
    async with aiohttp.ClientSession() as session:
        print("Testing with INTEGER ID:")
        try:
            pano_int = await streetside.find_panorama_by_id_async(int_id, session)
            print(f"  Result with int ID: {pano_int}")
        except Exception as e:
            print(f"  Exception with int ID: {e}")
            
        print("\nTesting with STRING ID:")
        try:
            pano_str = await streetside.find_panorama_by_id_async(str_id, session)
            print(f"  Result with str ID: {pano_str}")
        except Exception as e:
            print(f"  Exception with str ID: {e}")

if __name__ == "__main__":
    asyncio.run(test_string_id())
