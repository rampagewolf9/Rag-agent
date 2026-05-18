import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GROQ_API_KEY")

if key:
    print(f"Key detected! Length: {len(key)}")
    print(f"Starts with: '{key[:4]}'")
    print(f"Ends with: '{key[-4:]}'")
    # Check for hidden spaces or newlines
    if key.strip() != key:
        print("⚠️ WARNING: Hidden whitespace detected at the start or end!")
    # Show hex codes of first 5 chars to find invisible characters
    print(f"Hex check (first 5): {' '.join(hex(ord(c)) for c in key[:5])}")
else:
    print("❌ GROQ_API_KEY not found in .env")